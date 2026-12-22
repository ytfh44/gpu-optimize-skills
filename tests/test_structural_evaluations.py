from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
ROUTING = ROOT / "evals/structural-routing.md"
DERIVATION = ROOT / "evals/structural-derivation.md"
NEW_SKILLS = ["gpu-operator-algebra", "gpu-execution-pipeline", "gpu-numeric-format"]


class StructuralEvaluationTests(unittest.TestCase):
    def routing_cases(self) -> list[str]:
        text = ROUTING.read_text(encoding="utf-8")
        return [block for block in re.split(r"\n## ", text) if "**Raw user prompt**" in block]

    def test_routing_cases_carry_the_full_contract(self) -> None:
        cases = self.routing_cases()
        self.assertGreaterEqual(len(cases), 6)
        for case in cases:
            with self.subTest(case=case.splitlines()[0]):
                self.assertIn("**Expected primary skill:**", case)
                self.assertIn("**Forbidden assumptions:**", case)
                self.assertIn("**Pass condition:**", case)
                raw_prompt = case.split("**Raw user prompt**", 1)[1].split("**Expected primary skill:**", 1)[0]
                self.assertNotIn("Expected primary skill", raw_prompt)
                self.assertNotIn("Forbidden assumptions", raw_prompt)

    def test_each_new_skill_appears_as_an_expected_primary(self) -> None:
        text = ROUTING.read_text(encoding="utf-8")
        for name in NEW_SKILLS:
            with self.subTest(skill=name):
                self.assertIn(f"**Expected primary skill:** `{name}`", text)

    def test_derivation_cases_require_artifacts_not_names(self) -> None:
        text = DERIVATION.read_text(encoding="utf-8")
        cases = [
            block
            for block in re.split(r"\n## ", text)
            if "**Raw user prompt**" in block and "**Pass condition:**" in block
        ]
        self.assertEqual(len(cases), 3)
        for case in cases:
            with self.subTest(case=case.splitlines()[0]):
                self.assertIn("**Pass condition:**", case)
                raw_prompt = case.split("**Raw user prompt**", 1)[1].split("**Pass condition:**", 1)[0]
                self.assertNotIn("Pass condition", raw_prompt)
        self.assertIn("Critical failures", text)
        self.assertIn("8/12", text)

    def test_derivation_rubric_requires_structural_artifacts(self) -> None:
        text = DERIVATION.read_text(encoding="utf-8")
        for snippet in ["diagram", "duty ledger", "calibration domain", "class derivation", "reopening"]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet.casefold(), text.casefold())


if __name__ == "__main__":
    unittest.main()
