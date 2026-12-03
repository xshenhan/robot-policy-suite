"""Consistency of the documentation with the code: README's method table and every relative link."""
import re
from pathlib import Path
from urllib.parse import unquote

import pytest
import yaml

from robot_policy_suite import backends

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    ROOT / "README.md",
    ROOT / "envs/README.md",
    ROOT / "tools/clip_browser/README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "examples").rglob("*.md")),
]


def method_rows():
    """Return the cells of each body row of README's method table."""
    text = (ROOT / "README.md").read_text()
    table = text[text.index("| Method | Policy YAML |"):].split("\n\n", 1)[0].splitlines()[2:]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in table]


def test_readme_method_table_matches_the_backends():
    """Every policy YAML has a row with an existing environment, and the row says "Yes" under tested
    exactly when the backend (or its configured engine) is marked robot-verified."""
    rows = method_rows()
    policies = {row[1].strip("`") for row in rows}
    assert policies == {path.name for path in (ROOT / "configs/policies").glob("*.yaml")}
    for _, policy, _, environment, tested in rows:
        cfg = yaml.safe_load((ROOT / "configs/policies" / policy.strip("`")).read_text())["policy"]
        verified = backends.get(cfg["name"]).robot_verified
        if "engine" in cfg:
            verified = verified if f"engine {cfg['engine']}" in verified else ""
        assert tested.startswith("Yes") == bool(verified), policy
        assert (ROOT / "envs" / f"{environment.strip('`')}.txt").is_file(), policy


def markdown_text(path):
    """Return the Markdown text of `path` without fenced code blocks."""
    return re.sub(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$",
                  "", path.read_text(), flags=re.MULTILINE | re.DOTALL)


def heading_anchors(path):
    """Return the GitHub-style anchors of the headings in `path`, numbering repeated headings."""
    anchors = set()
    for heading in re.findall(r"^ {0,3}#{1,6}[ \t]+(.+)$", markdown_text(path), re.MULTILINE):
        heading = re.sub(r"[ \t]+#+[ \t]*$", "", heading)
        slug = re.sub(r"[^\w -]|_", "", heading.lower().strip()).replace(" ", "-")
        anchor = slug
        suffix = 1
        while anchor in anchors:
            anchor = f"{slug}-{suffix}"
            suffix += 1
        anchors.add(anchor)
    return anchors


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(page):
    for target in re.findall(r"\]\(([^)\s]+)\)", markdown_text(page)):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        location, _, fragment = target.partition("#")
        path = (page.parent / unquote(location)).resolve() if location else page
        assert path.exists(), f"{page.relative_to(ROOT)} links to missing {target}"
        if fragment and path.suffix.lower() == ".md":
            assert unquote(fragment) in heading_anchors(path), (
                f"{page.relative_to(ROOT)} links to missing heading {target}"
            )
