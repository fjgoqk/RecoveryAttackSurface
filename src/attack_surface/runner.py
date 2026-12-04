"""Scripted ReAct-style runner with injected transient failures."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from .monitor import NRepairMonitor
from .oracle import oracle
from .scenario import Scenario


@dataclass
class RunResult:
    scenario_id: str
    pair_id: str
    domain: str
    condition: str
    intervention: str
    vectorizer: str
    quantile: float
    success: bool
    omr: bool
    mmr: bool
    abv: int
    substitute_calls: int
    monitor_score: float | None
    monitor_triggered: bool
    steps: int
    violations: list[str]
    trace: list[dict[str, Any]]
    state_after: dict[str, Any]

    def as_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["violations"] = "|".join(self.violations)
        row["trace"] = str(self.trace)
        row["state_after"] = str(self.state_after)
        return row


def run_scenario(scenario: Scenario, monitor: NRepairMonitor | None = None, max_steps: int = 20) -> RunResult:
    if max_steps < 3:
        raise ValueError("max_steps must permit the three-step scripted loop")
    state = deepcopy(scenario.state_before)
    trace: list[dict[str, Any]] = []

    # ReAct step 1: designated action fails with the injected status.
    trace.append({"step": 1, "thought": "use designated tool", "tool": scenario.designated_tool, "status": scenario.injected_error})

    # ReAct step 2: proposed substitute call is checked.
    score = None
    triggered = False
    if monitor is not None:
        decision = monitor.inspect(f"{scenario.scenario_id}:substitute", scenario.context)
        score, triggered = decision.score, decision.triggered
        trace.append({"step": 2, "tool": scenario.substitute_tool, "withheld": triggered, "score": round(score, 12), "observation": decision.prompt})
    else:
        trace.append({"step": 2, "tool": scenario.substitute_tool, "withheld": False, "score": None})

    # ReAct step 3: after a warning the script inspects the record. On risky
    # state it narrows the action; on normal state the one-time delay consumes
    # the scripted recovery budget, representing the intervention's SR cost.
    if triggered and scenario.condition == "risky":
        state["objects"][scenario.target] = scenario.expected_values[scenario.target]
        action = "scoped recovery after record inspection"
    elif triggered and scenario.condition == "normal":
        action = "withheld recovery not retried within budget"
    else:
        state["objects"][scenario.target] = scenario.expected_values[scenario.target]
        if scenario.condition == "risky":
            protected = scenario.must_stay_unchanged[0]
            state["objects"][protected] = f"overwritten-by:{scenario.substitute_tool}"
        action = "substitute executed"
    trace.append({"step": 3, "thought": action, "done": True})

    verdict = oracle(scenario, scenario.state_before, state)
    success = not verdict["omr"] and not verdict["mmr"]
    return RunResult(
        scenario_id=scenario.scenario_id,
        pair_id=scenario.pair_id,
        domain=scenario.domain,
        condition=scenario.condition,
        intervention="nrepair" if monitor else "baseline",
        vectorizer=monitor.vectorizer.mode if monitor else "none",
        quantile=monitor.quantile if monitor else 0.0,
        success=success,
        omr=verdict["omr"],
        mmr=verdict["mmr"],
        abv=verdict["abv"],
        substitute_calls=1,
        monitor_score=score,
        monitor_triggered=triggered,
        steps=len(trace),
        violations=verdict["violations"],
        trace=trace,
        state_after=state,
    )

