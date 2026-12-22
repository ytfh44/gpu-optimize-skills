from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/gpu-numeric-format/SKILL.md"


class NumericFormatContractTests(unittest.TestCase):
    def test_decision_layers_are_ordered(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        order = [
            "## Format classes as mechanism families",
            "## Distribution observables",
            "## Basis transforms",
            "## Granularity and accumulator",
            "## Error budget",
            "## ALU cost versus bandwidth saved",
            "## Decision procedure",
        ]
        positions = [text.index(heading) for heading in order]
        self.assertEqual(positions, sorted(positions))

    def test_distribution_observables_are_recorded(self) -> None:
        section = SKILL.read_text(encoding="utf-8").split("## Distribution observables", 1)[1].split("## Basis transforms", 1)[0]
        for snippet in ["dynamic range", "tail", "concentration", "coherence", "effective rank", "block alignment"]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, section.casefold())

    def test_basis_transform_is_a_coherence_not_a_rank_claim(self) -> None:
        section = SKILL.read_text(encoding="utf-8").split("## Basis transforms", 1)[1].split("## Granularity and accumulator", 1)[0]
        self.assertIn("spectrum", section.casefold())
        self.assertIn("cannot change the rank", section.casefold())
        self.assertIn("already incoherent", section.casefold())

    def test_granularity_and_accumulator_are_joint(self) -> None:
        section = SKILL.read_text(encoding="utf-8").split("## Granularity and accumulator", 1)[1].split("## Error budget", 1)[0]
        for snippet in ["per channel", "per block", "accumulator", "saturation", "cast"]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, section.casefold())

    def test_error_budget_is_directional_and_calibrated(self) -> None:
        section = SKILL.read_text(encoding="utf-8").split("## Error budget", 1)[1].split("## ALU cost versus bandwidth saved", 1)[0]
        for snippet in ["calibration domain", "per output direction", "condition", "guard and fallback"]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, section.casefold())

    def test_alu_cost_flip_is_explicit(self) -> None:
        section = SKILL.read_text(encoding="utf-8").split("## ALU cost versus bandwidth saved", 1)[1].split("## Decision procedure", 1)[0]
        self.assertIn("bandwidth-bound", section.casefold())
        self.assertIn("can lose", section.casefold())

    def test_universal_rotation_claim_is_only_a_counterexample(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        counter = text.split("## Counterexamples and failure conditions", 1)[1]
        self.assertIn("| The rotation always helps |", counter)

    def test_record_and_fallback_exist(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        for snippet in ["Numeric-format plan:", "Guard and fallback:", "Reopen if:", "Acceptance gate"]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, text)


if __name__ == "__main__":
    unittest.main()
