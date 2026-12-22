from __future__ import annotations

from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"


def skill_dirs() -> list[Path]:
    return sorted(p for p in SKILLS.iterdir() if p.is_dir())


def read_frontmatter(skill_file: Path) -> dict[str, str]:
    text = skill_file.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    block = text[3:end]
    fields: dict[str, str] = {}
    for line in block.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
    return fields


class SkillRegistryTests(unittest.TestCase):
    def test_every_skill_directory_has_a_matching_frontmatter_name(self) -> None:
        for directory in skill_dirs():
            with self.subTest(skill=directory.name):
                skill_file = directory / "SKILL.md"
                self.assertTrue(skill_file.is_file(), f"{directory.name} lacks SKILL.md")
                fields = read_frontmatter(skill_file)
                self.assertEqual(fields.get("name"), directory.name)

    def test_descriptions_use_the_loading_contract(self) -> None:
        for directory in skill_dirs():
            with self.subTest(skill=directory.name):
                description = read_frontmatter(directory / "SKILL.md").get("description", "")
                self.assertTrue(description.startswith("Load this skill and follow it when"), description)

    def test_router_declares_every_skill_name(self) -> None:
        text = (SKILLS / "gpu-code-optimizer" / "SKILL.md").read_text(encoding="utf-8")
        section = text.split("## Scope of skill names", 1)[1].split("## Scope of role terms", 1)[0]
        for directory in skill_dirs():
            with self.subTest(skill=directory.name):
                self.assertIn(f"`{directory.name}`", section)

    def test_readme_lists_every_skill(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for directory in skill_dirs():
            with self.subTest(skill=directory.name):
                self.assertIn(f"`{directory.name}`", readme)

    def test_relative_links_in_skills_resolve(self) -> None:
        link = re.compile(r"\]\(([^)]+)\)")
        for directory in skill_dirs():
            skill_file = directory / "SKILL.md"
            text = skill_file.read_text(encoding="utf-8")
            for target in link.findall(text):
                if target.startswith(("http://", "https://", "mailto:")) or target.startswith("#"):
                    continue
                path_part, _, fragment = target.partition("#")
                if path_part:
                    resolved = skill_file.parent / path_part
                    with self.subTest(skill=directory.name, target=target):
                        self.assertTrue(resolved.exists(), target)
                else:
                    resolved = skill_file
                if fragment:
                    headings = {
                        line.lstrip("#").strip().casefold().replace("`", "")
                        for line in resolved.read_text(encoding="utf-8").splitlines()
                        if line.startswith("#")
                    }
                    slug = fragment.replace("-", " ").casefold()
                    with self.subTest(skill=directory.name, target=target):
                        self.assertIn(slug, headings)

    def test_skill_bodies_stay_within_loading_budget(self) -> None:
        for directory in skill_dirs():
            with self.subTest(skill=directory.name):
                lines = (directory / "SKILL.md").read_text(encoding="utf-8").splitlines()
                self.assertLessEqual(len(lines), 500)


if __name__ == "__main__":
    unittest.main()
