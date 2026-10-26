"""Template structure.

In a Jinja2 template that extends another, anything outside a block is
silently discarded. The report page's chat script once sat after
{% endblock %}, so the chat panel rendered but never worked: the form fell
back to a plain GET submit and reloaded the page.

Checked by parsing, not rendering, so no app or database is needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from jinja2 import Environment, nodes

TEMPLATES = Path(__file__).resolve().parents[1] / "automl" / "web" / "templates"


def _dropped(source: str) -> list[str]:
    """Top-level content an extending template would discard."""
    tree = Environment().parse(source)
    if not any(isinstance(n, nodes.Extends) for n in tree.body):
        return []
    out = []
    for n in tree.body:
        if isinstance(n, (nodes.Extends, nodes.Block)):
            continue
        if isinstance(n, nodes.Output) and all(
            isinstance(c, nodes.TemplateData) and not c.data.strip() for c in n.nodes
        ):
            continue
        out.append(f"line {n.lineno}: {type(n).__name__}")
    return out


@pytest.mark.parametrize("path", sorted(TEMPLATES.glob("*.html")), ids=lambda p: p.name)
def test_nothing_sits_outside_a_block(path):
    dropped = _dropped(path.read_text())
    assert not dropped, f"{path.name} has content outside any block, which Jinja drops: {dropped}"


def test_the_check_catches_the_original_bug():
    src = "{% extends 'base.html' %}{% block body %}<p>x</p>{% endblock %}\n<script>1</script>"
    assert _dropped(src)
