"""Evaluation and release gate.

    uv run python -m talentforge.evaluate              # everything (about $0.015 of Jev calls)
    uv run python -m talentforge.evaluate --no-jev     # free: no model calls
    uv run python -m talentforge.evaluate --offline    # no network: guardrails, security, policy,
                                                       # and the outreach agent path

Exit code 0 when every check and metric passes, 1 otherwise, so it can gate a release. The report
is also written to data/eval/report.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from talentforge.config import LOG_FORMAT, REPO_ROOT, get_settings
from talentforge.evaluation import agents as agents_eval
from talentforge.evaluation import demo_pool, guardrails
from talentforge.evaluation import retrieval as retrieval_eval
from talentforge.evaluation import security as security_eval
from talentforge.evaluation.report import Report, guard
from talentforge.evaluation.report import ran as _ran
from talentforge.observability import get_tracing
from talentforge.tls import use_system_trust_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation and the release gate.")
    parser.add_argument("--no-jev", action="store_true",
                        help="skip the ranking test (it calls Jev)")
    parser.add_argument("--offline", action="store_true",
                        help="no network: guardrails and security")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT)
    use_system_trust_store()
    settings = get_settings()
    report = Report()

    guardrails.run(report)
    agents_eval.run_offline(report)
    security_eval.run(report, settings, network=not args.offline)
    if not args.offline:
        guard(report, "search quality", "index is reachable",
              lambda: _ran(retrieval_eval.run, report, settings, jev=not args.no_jev))
        guard(report, "search quality", "AI Engineer job (hand-labelled part of the golden set)",
              lambda: _ran(demo_pool.run, report, settings, jev=not args.no_jev))
        if not args.no_jev:
            agents_eval.run_with_jev(report, settings)
        tracing = get_tracing()
        if tracing.enabled:
            guard(report, "observability", "Langfuse accepts our keys",
                  lambda: (tracing.check(), ""))
        else:
            report.info["tracing"] = "off (no Langfuse keys)"
        if settings.email_mode == "smtp":
            from talentforge.outreach.gateway import SmtpSender

            guard(report, "integration", "SMTP server accepts our login",
                  lambda: (SmtpSender(settings).check(), settings.smtp_host or ""))
        else:
            report.info["email"] = "dry run (EMAIL_MODE is not smtp)"

    out = REPO_ROOT / "data" / "eval" / "report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(report.text())
    print(f"\nreport: {out}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
