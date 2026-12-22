from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/gpu-execution-pipeline/SKILL.md"


class ExecutionPipelineContractTests(unittest.TestCase):
    def test_ledger_precedes_fill_and_shrink(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        order = [
            "## Stream concurrency is not unit pipelining",
            "## Resource ledger",
            "## Roles and decoupling",
            "## Depth versus occupancy",
            "## Fill, drain, and steady state",
            "## Cross-operator and micro-batch pipelines",
            "## Fill or shrink",
        ]
        positions = [text.index(heading) for heading in order]
        self.assertEqual(positions, sorted(positions))

    def test_ledger_has_duty_and_depth_inequality(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        section = text.split("## Resource ledger", 1)[1].split("## Roles and decoupling", 1)[0]
        for snippet in [
            "duty(u)",
            "interval_lower_bound = max over all modeled units of service_time",
            "iteration_interval >= max(interval_lower_bound, dependency_cycle_bound)",
            "in_flight >= ceil(copy_latency / iteration_interval)",
            "buffers * stage_bytes <= shared_memory_budget",
            "fill + drain",
            "units consistent",
        ]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, section)

    def test_occupancy_inversion_is_explicit(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        section = text.split("## Depth versus occupancy", 1)[1].split("## Fill, drain, and steady state", 1)[0]
        self.assertIn("lower occupancy", section.casefold())
        self.assertIn("never justify a pipeline with an occupancy percentage", section.casefold())

    def test_fill_or_shrink_requires_the_infeasible_alternative(self) -> None:
        section = SKILL.read_text(encoding="utf-8").split("## Fill or shrink", 1)[1].split("## Measurement and evidence", 1)[0]
        for snippet in ["duty <= 1", "reduce", "infeasible"]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, section.casefold())

    def test_stream_concurrency_is_not_equated_with_unit_pipelining(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        section = text.split("## Stream concurrency is not unit pipelining", 1)[1].split("## Resource ledger", 1)[0]
        self.assertIn("cannot do", section.casefold())
        self.assertIn("unit-level software pipeline", section.casefold())

    def test_record_is_a_steady_state_plan(self) -> None:
        text = SKILL.read_text(encoding="utf-8")
        for snippet in ["Steady-state plan:", "Fill or shrink:", "Occupancy choice:", "Reopen if:"]:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, text)


if __name__ == "__main__":
    unittest.main()
