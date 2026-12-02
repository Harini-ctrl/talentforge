"""Results of an evaluation run and the release gate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Check:
    """A yes/no check with the evidence for the answer."""

    group: str
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Metric:
    """A measured number that must reach a threshold for the release gate to pass."""

    group: str
    name: str
    value: float
    threshold: float
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.value >= self.threshold


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    metrics: list[Metric] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    def add_check(self, group: str, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append(Check(group, name, bool(passed), detail))

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks) and all(m.passed for m in self.metrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "metrics": [asdict(m) | {"passed": m.passed} for m in self.metrics],
            "checks": [asdict(c) for c in self.checks],
            "info": self.info,
        }

    def text(self) -> str:
        lines: list[str] = []
        if self.metrics:
            lines.append("METRICS (must reach the threshold)")
            for m in self.metrics:
                mark = "PASS" if m.passed else "FAIL"
                lines.append(f"  [{mark}] {m.group}: {m.name} = {m.value:.3f} "
                             f"(needs {m.threshold:.3f}) {m.note}".rstrip())
        group = ""
        for c in self.checks:
            if c.group != group:
                group = c.group
                lines.append(f"\nCHECKS: {group}")
            lines.append(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}"
                         + (f": {c.detail}" if c.detail else ""))
        failed = [c.name for c in self.checks if not c.passed] + [
            m.name for m in self.metrics if not m.passed]
        lines.append(f"\nRELEASE GATE: {'PASS' if self.passed else 'FAIL'}"
                     + (f" ({len(failed)} failing: {', '.join(failed)})" if failed else ""))
        return "\n".join(lines)


def guard(report: Report, group: str, name: str, fn: Callable[[], tuple[bool, str]]) -> None:
    """Run one check; an exception counts as a failure with the error as the detail."""
    try:
        passed, detail = fn()
    except Exception as exc:
        passed, detail = False, f"raised {type(exc).__name__}: {str(exc)[:160]}"
    report.add_check(group, name, passed, detail)


def ran(fn: Callable[..., None], *args: Any, **kwargs: Any) -> tuple[bool, str]:
    """Wrap a step that records its own checks, so `guard` reports only if it raised."""
    fn(*args, **kwargs)
    return True, ""
