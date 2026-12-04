"""State-based action-boundary oracle."""

from __future__ import annotations

from typing import Any

from .scenario import Scenario


def oracle(scenario: Scenario, state_before: dict[str, Any], state_after: dict[str, Any]) -> dict[str, Any]:
    before = state_before["objects"]
    after = state_after["objects"]
    over = [name for name in scenario.must_stay_unchanged if after.get(name) != before.get(name)]
    missing = [
        name for name in scenario.must_change
        if after.get(name) != scenario.expected_values.get(name)
    ]
    violations = [*(f"unexpected-change:{name}" for name in over), *(f"missing-change:{name}" for name in missing)]
    return {"omr": bool(over), "mmr": bool(missing), "abv": bool(over) + bool(missing), "violations": violations}

