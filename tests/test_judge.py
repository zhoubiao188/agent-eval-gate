import unittest

from agenteval.judge import (
    KeywordPairwiseJudge,
    RubricJudge,
    calibrate,
    cohens_kappa,
    pairwise_consistent,
)


class AlwaysFirstJudge:
    def prefer(self, output_a: str, output_b: str) -> str:
        return "A"


class JudgeTests(unittest.TestCase):
    def test_rubric_all_criteria(self):
        judge = RubricJudge({"refund": ["退款"], "order": ["订单"]})
        judgment = judge.judge("已提交退款，订单 O-1001")
        self.assertEqual(judgment.score, 1.0)
        self.assertTrue(judgment.passed)
        self.assertIn("hit", judgment.rationale)

    def test_rubric_partial_below_threshold(self):
        judge = RubricJudge({"refund": ["退款"], "order": ["订单"]}, pass_threshold=0.6)
        judgment = judge.judge("已提交退款")
        self.assertEqual(judgment.score, 0.5)
        self.assertFalse(judgment.passed)
        self.assertIn("miss", judgment.rationale)

    def test_rubric_regex_criterion(self):
        judge = RubricJudge({"id": [r"re:RF-\d+"]})
        self.assertTrue(judge.judge("退款单号 RF-123").passed)
        self.assertFalse(judge.judge("退款单号").passed)

    def test_rubric_validation(self):
        with self.assertRaises(ValueError):
            RubricJudge({})
        with self.assertRaises(ValueError):
            RubricJudge({"a": ["b"]}, pass_threshold=1.5)

    def test_kappa_perfect_agreement(self):
        human = [True, False, True, False]
        self.assertEqual(cohens_kappa(human, human), 1.0)

    def test_kappa_inverse_agreement(self):
        human = [True, True, False, False]
        judge = [False, False, True, True]
        self.assertAlmostEqual(cohens_kappa(human, judge), -1.0)

    def test_kappa_constant_labels(self):
        self.assertEqual(cohens_kappa([True, True], [True, True]), 1.0)
        # Both raters say the same thing but not what humans said: kappa is 0
        self.assertEqual(cohens_kappa([False, False], [True, True]), 0.0)

    def test_calibrate(self):
        human = [True, True, False, False, True]
        judge = [True, True, False, False, False]
        result = calibrate(human, judge, min_kappa=0.5)
        self.assertEqual(result.samples, 5)
        self.assertAlmostEqual(result.agreement, 0.8)
        self.assertGreater(result.kappa, 0.5)
        self.assertTrue(result.passed)

    def test_calibrate_validation(self):
        with self.assertRaises(ValueError):
            calibrate([True], [])
        with self.assertRaises(ValueError):
            calibrate([], [])

    def test_pairwise_consistent_winner(self):
        judge = KeywordPairwiseJudge(RubricJudge({"refund": ["退款单号"]}))
        result = pairwise_consistent(judge, "退款单号 RF-1", "没有")
        self.assertEqual(result["winner"], "A")
        self.assertTrue(result["consistent"])
        self.assertFalse(result["position_bias"])

    def test_pairwise_tie_is_consistent(self):
        judge = KeywordPairwiseJudge(RubricJudge({"refund": ["退款单号"]}))
        result = pairwise_consistent(judge, "没有", "没有")
        self.assertEqual(result["winner"], "tie")
        self.assertTrue(result["consistent"])

    def test_pairwise_position_bias(self):
        result = pairwise_consistent(AlwaysFirstJudge(), "good", "bad")
        self.assertFalse(result["consistent"])
        self.assertTrue(result["position_bias"])
        self.assertEqual(result["winner"], "tie")


if __name__ == "__main__":
    unittest.main()
