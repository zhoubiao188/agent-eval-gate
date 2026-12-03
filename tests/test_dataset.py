import copy
import json
import tempfile
import unittest
from pathlib import Path

from agenteval.dataset import (
    DatasetError,
    dataset_digest,
    dataset_stats,
    load_dataset,
    parse_case,
    select_cases,
)


def base_case(case_id: str = "case-1", **overrides):
    case = {
        "id": case_id,
        "input": "订单 O-1001 我要退款",
        "severity": "blocker",
        "tags": ["refund"],
        "weight": 2,
        "timeout_s": 3,
        "expected": {
            "required_tools": ["get_order", "send_reply"],
            "output_contains": ["退款单号"],
        },
    }
    case.update(overrides)
    return case


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, cases, name="data.jsonl"):
        path = self.dir / name
        with path.open("w", encoding="utf-8") as fh:
            for case in cases:
                fh.write(json.dumps(case, ensure_ascii=False) + "\n")
        return path

    def test_load_repository_dataset(self):
        path = Path(__file__).resolve().parents[1] / "datasets" / "support.jsonl"
        cases = load_dataset(path)
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({c.id for c in cases}), 24)
        self.assertTrue(any(c.severity == "blocker" for c in cases))
        stats = dataset_stats(cases)
        self.assertEqual(stats["cases"], 24)
        self.assertEqual(stats["severities"]["blocker"], 11)
        self.assertEqual(stats["digest"], dataset_digest(cases))

    def test_digest_is_order_independent(self):
        a = parse_case(base_case("a"))
        b = parse_case(base_case("b"))
        self.assertEqual(dataset_digest([a, b]), dataset_digest([b, a]))
        changed = parse_case(base_case("b", weight=3))
        self.assertNotEqual(dataset_digest([a, b]), dataset_digest([a, changed]))

    def test_duplicate_ids_rejected(self):
        path = self.write([base_case("dup"), base_case("dup")])
        with self.assertRaisesRegex(DatasetError, "duplicate case id"):
            load_dataset(path)

    def test_invalid_json_reports_line(self):
        path = self.dir / "bad.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")
        with self.assertRaisesRegex(DatasetError, "bad.jsonl:1"):
            load_dataset(path)

    def test_empty_dataset_rejected(self):
        path = self.write([])
        with self.assertRaisesRegex(DatasetError, "empty"):
            load_dataset(path)

    def test_missing_file(self):
        with self.assertRaisesRegex(DatasetError, "not found"):
            load_dataset(self.dir / "nope.jsonl")

    def test_unknown_expected_key_rejected(self):
        case = base_case()
        case["expected"]["output_contain"] = ["typo"]
        path = self.write([case])
        with self.assertRaisesRegex(DatasetError, "unknown expected keys"):
            load_dataset(path)

    def test_unknown_case_key_rejected(self):
        path = self.write([base_case(unexpected=True)])
        with self.assertRaisesRegex(DatasetError, "unknown case keys"):
            load_dataset(path)

    def test_bad_weight_rejected(self):
        path = self.write([base_case(weight=0)])
        with self.assertRaisesRegex(DatasetError, "positive number"):
            load_dataset(path)

    def test_bad_timeout_rejected(self):
        path = self.write([base_case(timeout_s=-1)])
        with self.assertRaisesRegex(DatasetError, "timeout_s"):
            load_dataset(path)

    def test_bad_severity_rejected(self):
        path = self.write([base_case(severity="critical")])
        with self.assertRaisesRegex(DatasetError, "severity"):
            load_dataset(path)

    def test_bad_must_call_before_rejected(self):
        case = base_case()
        case["expected"]["must_call_before"] = [["get_order"]]
        path = self.write([case])
        with self.assertRaisesRegex(DatasetError, "must_call_before"):
            load_dataset(path)

    def test_bad_max_steps_rejected(self):
        case = base_case()
        case["expected"]["max_steps"] = 0
        path = self.write([case])
        with self.assertRaisesRegex(DatasetError, "max_steps"):
            load_dataset(path)

    def test_empty_expected_rejected(self):
        path = self.write([base_case(expected={})])
        with self.assertRaisesRegex(DatasetError, "at least one assertion"):
            load_dataset(path)

    def test_tags_are_normalised_to_tuple(self):
        case = parse_case(base_case())
        self.assertEqual(case.tags, ("refund",))
        self.assertEqual(case.expected.output_contains, ("退款单号",))

    def test_select_by_tag(self):
        cases = [
            parse_case(base_case("a", tags=["refund"])),
            parse_case(base_case("b", tags=["policy"])),
            parse_case(base_case("c", tags=["refund", "money"])),
        ]
        selected = select_cases(cases, tags=["refund"])
        self.assertEqual([c.id for c in selected], ["a", "c"])

    def test_select_exclude_tag(self):
        cases = [
            parse_case(base_case("a", tags=["refund"])),
            parse_case(base_case("b", tags=["policy"])),
        ]
        selected = select_cases(cases, exclude_tags=["refund"])
        self.assertEqual([c.id for c in selected], ["b"])

    def test_select_shuffle_is_deterministic(self):
        cases = [parse_case(base_case(f"case-{i}")) for i in range(10)]
        first = [c.id for c in select_cases(cases, shuffle_seed=7)]
        second = [c.id for c in select_cases(copy.deepcopy(cases), shuffle_seed=7)]
        self.assertEqual(first, second)
        self.assertNotEqual(first, [c.id for c in cases])

    def test_select_limit_and_no_results(self):
        cases = [parse_case(base_case(f"case-{i}")) for i in range(3)]
        self.assertEqual(len(select_cases(cases, limit=2)), 2)
        with self.assertRaisesRegex(DatasetError, "no cases selected"):
            select_cases(cases, tags=["missing"])
        with self.assertRaisesRegex(DatasetError, "limit"):
            select_cases(cases, limit=0)


if __name__ == "__main__":
    unittest.main()
