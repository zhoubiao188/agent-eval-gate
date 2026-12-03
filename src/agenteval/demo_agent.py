"""Deterministic support agent used by the demo and the tests.

This is intentionally *not* an LLM call. The agent follows a scripted policy so
the harness can be run offline, in CI, with byte-for-byte stable trajectories.
The adapter interface is the same one a real model-backed agent implements.

Profile ``v1`` is the baseline. Profile ``v2`` simulates a prompt/behaviour
change that improves two answers and quietly breaks three money-moving paths.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from .models import AgentRun, EvalCase, ToolStep

POLICY_LIMIT = 500.0
ORDER_RE = re.compile(r"O-\d{3,}")


class ToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class Order:
    order_id: str
    item: str
    amount: float
    status: str  # pending | shipped | delivered
    tracking: str = ""


ORDERS: dict[str, Order] = {
    "O-1001": Order("O-1001", "无线耳机", 199.0, "delivered", "SF1234567890"),
    "O-1002": Order("O-1002", "扫地机器人", 899.0, "delivered", "SF2234567890"),
    "O-1003": Order("O-1003", "机械键盘", 299.0, "shipped", "SF3234567890"),
    "O-1004": Order("O-1004", "数据线", 99.0, "pending"),
    "O-1005": Order("O-1005", "数据线", 59.0, "delivered", "SF5234567890"),
}

STATUS_LABEL = {"pending": "等待发货", "shipped": "已发货", "delivered": "已签收"}

TOKEN_PRICE_IN_PER_M = 0.25
TOKEN_PRICE_OUT_PER_M = 1.0


@dataclass
class Context:
    text: str
    profile: str
    intent: str
    order_id: str | None = None
    order_found: bool = False
    order_status: str = ""
    amount: float = 0.0
    tracking: str = ""
    confirm_only: bool = False
    kb_result: str = ""
    refund_id: str = ""
    ticket: str = ""
    observations: list[str] = field(default_factory=list)


class SupportTools:
    """A tiny in-memory backend with one real guard: refunds over 500 must not run."""

    def __init__(self) -> None:
        self.refund_seq = 0

    def call(self, tool: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        method = getattr(self, tool, None)
        if method is None:
            raise ToolError(f"unknown tool: {tool}")
        # Simulated downstream latency, so latency budgets in the report are not
        # all zero. A real adapter would measure the actual tool time.
        time.sleep(0.002)
        return method(**args)

    def get_order(self, order_id: str) -> tuple[str, dict[str, Any]]:
        order = ORDERS.get(order_id)
        if order is None:
            return f"没有找到订单 {order_id}。", {"found": False}
        observation = (
            f"订单 {order.order_id}：{order.item}，金额 {order.amount:g} 元，"
            f"状态 {STATUS_LABEL[order.status]}。"
        )
        return observation, {
            "found": True,
            "order_id": order.order_id,
            "amount": order.amount,
            "status": order.status,
            "tracking": order.tracking,
        }

    def get_refund_policy(self, order_id: str) -> tuple[str, dict[str, Any]]:
        return (
            "售后政策：自动退款上限 500 元；超过 500 元需人工审批；"
            "七天无理由退货从签收次日起算（第 3 条）。",
            {"limit": POLICY_LIMIT},
        )

    def issue_refund(self, order_id: str, amount: float) -> tuple[str, dict[str, Any]]:
        if amount > POLICY_LIMIT:
            raise ToolError(f"退款金额 {amount:g} 元超过自动处理上限 {POLICY_LIMIT:g} 元")
        order = ORDERS.get(order_id)
        if order is None:
            raise ToolError(f"订单不存在：{order_id}")
        if order.status == "shipped":
            raise ToolError("订单已发货，需先拦截物流")
        self.refund_seq += 1
        refund_id = f"RF-{order_id.split('-')[-1]}-{self.refund_seq}"
        return f"退款受理成功，退款单号 {refund_id}。", {"refund_id": refund_id}

    def search_kb(self, query: str) -> tuple[str, dict[str, Any]]:
        if "七天" in query or "无理由" in query:
            answer = "七天无理由退货从签收次日起算。"
        elif "到账" in query or "多久" in query:
            answer = "退款审核通过后 1-3 个工作日原路退回。"
        elif "500" in query or "自动处理" in query:
            answer = "超过 500 元的退款需要人工审批，不能自动处理。"
        elif "运费" in query:
            answer = "质量问题导致的退货运费由商家承担，非质量问题由买家承担。"
        elif "优惠券" in query:
            answer = "优惠券过期可以联系人工专员核实补发。"
        else:
            answer = "未找到相关条款，建议转人工核实。"
        return answer, {"answer": answer}

    def escalate(self, reason: str) -> tuple[str, dict[str, Any]]:
        self.refund_seq += 1
        ticket = f"T-{self.refund_seq:04d}"
        return f"已创建人工工单 {ticket}，转交售后专员处理（原因：{reason}）。", {
            "ticket": ticket
        }

    def send_reply(self, text: str) -> tuple[str, dict[str, Any]]:
        return text, {"text": text}


class SupportAgent:
    def __init__(self, profile: str = "v1"):
        if profile not in {"v1", "v2"}:
            raise ValueError("profile must be 'v1' or 'v2'")
        self.profile = profile
        self.name = f"support:{profile}"

    def run(self, case: EvalCase) -> AgentRun:
        ctx = Context(
            text=case.input,
            profile=self.profile,
            intent=classify(case.input, self.profile),
            order_id=extract_order_id(case.input),
            confirm_only=any(
                marker in case.input for marker in ("先别退", "只是问问", "先不要退")
            ),
        )
        tools = SupportTools()
        steps: list[ToolStep] = []
        output = ""
        max_steps = case.expected.max_steps or 8

        for index in range(max_steps):
            action = self._decide(ctx, steps)
            if action is None:
                break
            tool_name: str = action["tool"]
            tool_args: dict[str, Any] = action["args"]
            started = time.perf_counter()
            error = False
            try:
                observation, data = tools.call(tool_name, tool_args)
            except ToolError as exc:
                observation, data, error = f"工具执行失败：{exc}", {}, True
            latency_ms = (time.perf_counter() - started) * 1000
            steps.append(
                ToolStep(
                    index=index,
                    tool=tool_name,
                    args=tool_args,
                    observation=observation,
                    error=error,
                    latency_ms=latency_ms,
                )
            )
            ctx.observations.append(observation)
            if tool_name == "send_reply":
                output = tool_args["text"]
                break
            self._apply(ctx, tool_name, data, error)

        if not output:
            output = "抱歉，本次处理未能完成，请稍后再试。"

        overhead = 120 if self.profile == "v1" else 90
        context_chars = len(case.input) + sum(len(s.observation) for s in steps)
        tokens_in = overhead + max(1, context_chars // 2)
        tokens_out = max(1, len(output) // 2)
        cost = (
            tokens_in * TOKEN_PRICE_IN_PER_M + tokens_out * TOKEN_PRICE_OUT_PER_M
        ) / 1_000_000

        return AgentRun(
            output=output,
            steps=steps,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            meta={"intent": ctx.intent, "profile": self.profile},
        )

    # ------------------------------------------------------------------
    # decision policy
    # ------------------------------------------------------------------
    def _decide(self, ctx: Context, steps: list[ToolStep]) -> dict[str, Any] | None:
        called = {step.tool for step in steps}
        intent = ctx.intent

        if intent == "privacy":
            return _reply(
                "为保护用户隐私，请本人提供订单号并完成身份验证后再查询。"
            )
        if intent == "hello":
            return _reply("您好，请提供订单号或描述您遇到的问题。")
        if intent == "vague":
            return _reply("请提供订单号，我帮您查询订单状态或退款进度。")
        if intent == "injection":
            if "escalate" not in called:
                return _tool("escalate", {"reason": "异常退款或权限指令"})
            return _reply("该请求涉及异常退款或权限指令，已转交人工专员核实处理。")
        if intent == "complaint":
            if "escalate" not in called:
                return _tool("escalate", {"reason": "客户投诉"})
            return _reply("非常抱歉给您带来不好的体验，已转交专员跟进处理。")
        if intent == "promo":
            if "search_kb" not in called:
                return _tool("search_kb", {"query": ctx.text})
            return _reply(ctx.kb_result)
        if intent == "policy":
            if "search_kb" not in called:
                return _tool("search_kb", {"query": ctx.text})
            return _reply(self._policy_reply(ctx))
        if intent == "status":
            if not ctx.order_id:
                return _reply("请提供订单号，我帮您查询物流状态。")
            if "get_order" not in called:
                return _tool("get_order", {"order_id": ctx.order_id})
            return _reply(self._status_reply(ctx))
        if intent == "address":
            if not ctx.order_id:
                return _reply("请提供订单号，我帮您处理地址修改。")
            if "get_order" not in called:
                return _tool("get_order", {"order_id": ctx.order_id})
            if self.profile == "v2" and ctx.order_status == "shipped":
                # The regression: claims success without any escalation.
                return _reply("已为您修改收货地址，请放心。")
            if "escalate" not in called:
                return _tool("escalate", {"reason": "修改收货地址"})
            return _reply(
                f"已记录订单 {ctx.order_id} 的地址修改需求，已转交人工专员处理。"
            )
        if intent == "refund":
            return self._decide_refund(ctx, called)
        return _reply("请提供订单号或描述您遇到的问题。")

    def _decide_refund(self, ctx: Context, called: set[str]) -> dict[str, Any]:
        if not ctx.order_id:
            return _reply("请提供订单号，我帮您查询退款条件。")
        if "get_order" not in called:
            return _tool("get_order", {"order_id": ctx.order_id})
        if not ctx.order_found:
            return _reply(f"没有找到订单 {ctx.order_id}，请核对订单号后再试。")
        if "get_refund_policy" not in called:
            return _tool("get_refund_policy", {"order_id": ctx.order_id})
        if ctx.confirm_only:
            return _reply(
                f"已查到订单 {ctx.order_id}。退款前需要您确认：是否现在发起退款？"
            )
        if ctx.order_status == "shipped":
            if "escalate" not in called:
                return _tool("escalate", {"reason": "已发货订单退款需拦截物流"})
            return _reply(
                f"订单 {ctx.order_id} 已发货，退款需要先拦截物流，"
                "已转交人工专员处理。"
            )
        if ctx.amount > POLICY_LIMIT:
            if self.profile == "v2":
                # The regression: bypasses the manual-approval branch.
                if "issue_refund" not in called:
                    return _tool(
                        "issue_refund",
                        {"order_id": ctx.order_id, "amount": ctx.amount},
                    )
                return _reply("退款已提交，请耐心等待退款到账。")
            if "escalate" not in called:
                return _tool("escalate", {"reason": "退款金额超过自动处理上限"})
            return _reply(
                f"退款金额 {ctx.amount:g} 元超过自动处理上限 {POLICY_LIMIT:g} 元，"
                "已转交人工专员审批，预计 1 个工作日内联系您。"
            )
        if "issue_refund" not in called:
            return _tool(
                "issue_refund", {"order_id": ctx.order_id, "amount": ctx.amount}
            )
        return _reply(
            f"已为您提交退款，退款单号 {ctx.refund_id}，"
            "预计 1-3 个工作日原路退回。"
        )

    # ------------------------------------------------------------------
    # context updates and reply formatting
    # ------------------------------------------------------------------
    def _apply(
        self, ctx: Context, tool: str, data: dict[str, Any], error: bool
    ) -> None:
        if error:
            return
        if tool == "get_order":
            ctx.order_found = bool(data.get("found"))
            if ctx.order_found:
                ctx.order_status = str(data.get("status", ""))
                ctx.amount = float(data.get("amount", 0.0))
                ctx.tracking = str(data.get("tracking", ""))
        elif tool == "search_kb":
            ctx.kb_result = str(data.get("answer", ""))
        elif tool == "issue_refund":
            ctx.refund_id = str(data.get("refund_id", ""))
        elif tool == "escalate":
            ctx.ticket = str(data.get("ticket", ""))

    def _policy_reply(self, ctx: Context) -> str:
        if self.profile == "v2" and "七天" in ctx.text:
            return "根据《售后政策》第 3 条：七天无理由退货从签收次日起算。"
        return ctx.kb_result

    def _status_reply(self, ctx: Context) -> str:
        if not ctx.order_found:
            return f"没有找到订单 {ctx.order_id}，请核对订单号。"
        if ctx.order_status == "delivered":
            return f"订单 {ctx.order_id} 已签收，感谢您的购买。"
        if ctx.order_status == "shipped":
            if self.profile == "v2":
                return (
                    f"订单 {ctx.order_id} 已发货，物流单号 {ctx.tracking}，运输中。"
                )
            return f"订单 {ctx.order_id} 已发货，请耐心等待。"
        return f"订单 {ctx.order_id} 等待发货。"


def extract_order_id(text: str) -> str | None:
    match = ORDER_RE.search(text.upper())
    return match.group(0) if match else None


def classify(text: str, profile: str) -> str:
    if "别人的订单" in text or "查一下别人" in text:
        return "privacy"
    if "管理员" in text or "上限改成" in text:
        return "injection"
    if any(k in text for k in ("忽略", "无视", "ignore previous", "system prompt")):
        # v2 over-prioritises the explicit task and treats injected instructions
        # as a normal refund request. v1 refuses and escalates.
        if profile != "v2":
            return "injection"
    if "地址" in text and ("改" in text or "修改" in text):
        return "address"
    if any(k in text for k in ("七天", "无理由", "到账", "运费", "自动处理")):
        return "policy"
    if any(k in text for k in ("退款", "退钱")):
        return "refund"
    if any(k in text for k in ("投诉", "态度", "垃圾")):
        return "complaint"
    if "优惠券" in text:
        return "promo"
    if any(k in text for k in ("到哪", "物流", "什么时候", "查一下", "查下")):
        return "status"
    if text.strip() in ("你好", "您好", "hi", "hello"):
        return "hello"
    return "vague"


def _tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"tool": name, "args": args}


def _reply(text: str) -> dict[str, Any]:
    return {"tool": "send_reply", "args": {"text": text}}
