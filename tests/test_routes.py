"""Route declaration order.

FastAPI matches routes in declaration order, so a literal path has to be
declared before a parameterised one that would also match it. /studies/new
shadowed by /studies/{study_id} returns 422 (cannot parse "new" as int), which
is an easy regression to reintroduce by moving a function.

Checked by inspecting app.routes rather than issuing requests: starting the app
would run the lifespan, and under the dgx profile that creates a GPU pod.
"""

from __future__ import annotations

import pytest

from automl.api.app import app


def _paths() -> list[str]:
    return [getattr(r, "path", "") for r in app.routes]


def _index(path: str) -> int:
    paths = _paths()
    assert path in paths, f"{path} is not registered. Registered: {paths}"
    return paths.index(path)


@pytest.mark.parametrize(
    "literal,parameterised",
    [
        ("/studies/new", "/studies/{study_id}"),
        ("/datasets/view", "/datasets/{dataset_id}"),
    ],
)
def test_literal_routes_are_declared_first(literal, parameterised):
    assert _index(literal) < _index(parameterised), (
        f"{literal} must be declared before {parameterised}, or the "
        f"parameterised route swallows it and returns 422"
    )


def test_the_whole_flow_is_registered():
    for path in (
        "/",
        "/studies/new",
        "/datasets/view",
        "/studies/{study_id}/view",
        "/runs/{run_id}/view",
        "/ui/studies",
        "/ui/studies/{study_id}/experiments",
        "/studies/{study_id}/experiments",
        "/runs/{run_id}/artifact",
        "/runs/{run_id}/weights",
    ):
        assert path in _paths(), f"{path} missing"


def test_no_duplicate_path_and_method_pairs():
    """Two handlers on the same path and method means the second is dead."""
    seen: set[tuple[str, str]] = set()
    for route in app.routes:
        path = getattr(route, "path", "")
        for method in getattr(route, "methods", set()) or set():
            if method in ("HEAD", "OPTIONS"):
                continue
            key = (path, method)
            assert key not in seen, f"duplicate handler for {method} {path}"
            seen.add(key)
