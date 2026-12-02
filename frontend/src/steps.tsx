import type { ReactNode } from "react";

export type StepKey = "job" | "scorecard" | "candidates" | "screening" | "interviews" | "outreach";

export const STEPS: { key: StepKey; label: string; hint: string }[] = [
  { key: "job", label: "Job", hint: "The job description" },
  { key: "scorecard", label: "Scorecard", hint: "What the role needs" },
  { key: "candidates", label: "Candidates", hint: "Find and save people" },
  { key: "screening", label: "Screening", hint: "Proof for each requirement" },
  { key: "interviews", label: "Interviews", hint: "Questions to ask" },
  { key: "outreach", label: "Outreach", hint: "Invite by email" },
];

export const isStep = (s: string): s is StepKey => STEPS.some((x) => x.key === s);

export function errorText(e: unknown) {
  return e instanceof Error ? e.message : "Something went wrong";
}

export const money = (usd: number) => `$${usd.toFixed(4)}`;
export const pct = (x: number | null) => (x === null ? "-" : `${Math.round(x * 100)}%`);

/** The progress bar at the top of a job. `done` steps get a tick; any step can be opened. */
export function Stepper({
  step,
  done,
  onGo,
}: {
  step: StepKey;
  done: Record<StepKey, boolean>;
  onGo: (s: StepKey) => void;
}) {
  return (
    <nav className="stepper" aria-label="Hiring steps">
      {STEPS.map((s, i) => (
        <button
          key={s.key}
          className={`step ${s.key === step ? "current" : ""} ${done[s.key] ? "done" : ""}`}
          onClick={() => onGo(s.key)}
          aria-current={s.key === step ? "step" : undefined}
        >
          <span className="dot">{done[s.key] && s.key !== step ? "\u2713" : i + 1}</span>
          <span className="step-text">
            <strong>{s.label}</strong>
            <span>{s.hint}</span>
          </span>
        </button>
      ))}
    </nav>
  );
}

/** Back and next arrow bar at the bottom of every page. Next can be disabled with a reason. */
export function StepNav({
  step,
  canNext,
  nextReason,
  onGo,
  extra,
}: {
  step: StepKey;
  canNext: boolean;
  nextReason: string;
  onGo: (s: StepKey) => void;
  extra?: ReactNode;
}) {
  const i = STEPS.findIndex((s) => s.key === step);
  const prev = i > 0 ? STEPS[i - 1] : null;
  const next = i < STEPS.length - 1 ? STEPS[i + 1] : null;
  return (
    <div className="stepnav">
      {prev ? (
        <button className="arrow back" onClick={() => onGo(prev.key)}>
          <span className="arrow-icon">{"\u2190"}</span>
          <span className="arrow-text">
            <small>Back</small>
            {prev.label}
          </span>
        </button>
      ) : (
        <span />
      )}
      <div className="stepnav-mid">{extra}</div>
      {next ? (
        <div className="next-wrap">
          {!canNext && <span className="muted small next-reason">{nextReason}</span>}
          <button className="arrow next" disabled={!canNext} onClick={() => onGo(next.key)}>
            <span className="arrow-text">
              <small>Next</small>
              {next.label}
            </span>
            <span className="arrow-icon">{"\u2192"}</span>
          </button>
        </div>
      ) : (
        <span />
      )}
    </div>
  );
}

export function PageHead({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        <h2>{title}</h2>
        {children && <p className="muted">{children}</p>}
      </div>
    </header>
  );
}
