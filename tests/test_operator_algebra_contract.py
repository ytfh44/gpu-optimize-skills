from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/gpu-operator-algebra/SKILL.md"
NUMERICAL = ROOT / "skills/gpu-numerical-safety/SKILL.md"


class OperatorAlgebraContractTests(unittest.TestCase):
    def test_profile_precedes_placement_derivation_and_index_space(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        order = [
            "## Algebraic profile",
            "## Breaking boundaries and placement",
            "## Class derivation",
            "## Index-space contract",
            "## Low-rank re-expression",
        ]
        positions = [text.index(heading) for heading in order]
        self.assertEqual(positions, sorted(positions))

    def test_placement_predicates_are_derived_from_boundaries(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        section = text.split("## Breaking boundaries and placement", 1)[1].split("## Worked checks", 1)[0]
        for snippet in [
            "bilinear",
            "weighted sum",
            "low-rank projection",
            "per-position",
            "global",
            "reparameterization",
            "different operator family",
        ]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet.casefold(), section.casefold())

    def test_index_space_covers_axis_keepdim_view_stride_and_shard(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        section = text.split("## Index-space contract", 1)[1].split("## Low-rank re-expression", 1)[0]
        for snippet in [
            "axis roles",
            "keepdim",
            "view",
            "stride",
            "broadcast",
            "flatten",
            "shard axis",
            "per-rank shape",
        ]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet.casefold(), section.casefold())

    def test_class_derivation_hands_policy_to_numerical_safety(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        section = text.split("## Class derivation", 1)[1].split("## Index-space contract", 1)[0]
        self.assertIn("gpu-numerical-safety", section)
        for symbol in ["C1", "C2", "C3", "C4", "N/A"]:
            self.assertIn(symbol, section)

    def test_record_and_acceptance_fields_exist(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        for snippet in [
            "Algebraic profile:",
            "Index space:",
            "Class derivation:",
            "Reopen if:",
            "falsifier",
            "Acceptance gate",
        ]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, text)

    def test_quantization_is_not_absorbed_into_c3(self) -> None:
        numerical = NUMERICAL.read_text(encoding="utf-8")
        c3_lines = [line for line in numerical.splitlines() if "**C3**" in line]
        self.assertTrue(c3_lines)
        for line in c3_lines:
            self.assertNotIn("quantization", line.casefold())
        self.assertIn("gpu-numeric-format", numerical)


if __name__ == "__main__":
    unittest.main()
