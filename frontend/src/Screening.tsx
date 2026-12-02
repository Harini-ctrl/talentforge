import { useEffect, useState } from "react";
import {
  decideScreening,
  getScreening,
  listScreenings,
  resumeScreening,
  startScreening,
  type BoardRow,
  type JobDetail,
  type RequirementResult,
  type ScreeningRun,
} from "./api";
import { LiveActivity } from "./Activity";
import { errorText } from "./steps";

const DEFAULT_SHORTLIST = 5;
const MAX_SHORTLIST = 10;
const STATUS_LABEL: Record<RequirementResult["status"], string> = {
  scored: "scored",
  needs_review: "needs review",
  no_evidence: "not enough evidence",
};
const RUN_LABEL: Record<ScreeningRun["status"], string> = {
  running: "Running",
  awaiting_approval: "Waiting for your approval",
  approved: "Approved",
  failed: "Stopped before it finished",
};

/** The newest screening run of a job, shared by the Screening, Interviews and Outreach pages. */
export function useLatestRun(jobId: string) {
  const [run, setRun] = useState<ScreeningRun | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    listScreenings(jobId)
      .then((runs) => (runs.length ? getScreening(runs[0].id).then(setRun) : undefined))
      .catch((e) => setError(errorText(e)))
      .finally(() => setLoaded(true));
  }, [jobId]);
  return { run, setRun, loaded, error };
}

function RequirementRow({ r }: { r: RequirementResult }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <tr>
        <td>
          {r.must_have ? <span className="tag">must</span> : <span className="tag job">nice</span>} {r.name}
        </td>
        <td>
          <span className={`status ${r.status}`}>{STATUS_LABEL[r.status]}</span>
          {r.review && (
            <span
              className={`reviewed ${r.review}`}
              title={`The reviewer agent sent this back to a worker: search for "${r.review_query ?? ""}". ${r.review_why ?? ""}`}
            >
              {r.review === "improved" ? "\u21BB found on recheck" : "\u21BB rechecked"}
            </span>
          )}
        </td>
        <td className="center">{r.score === null ? "-" : `${r.score.toFixed(1)} / 4`}</td>
        <td className="muted small">{r.reason}</td>
        <td>
          {r.passages.length > 0 && (
            <button className="link" onClick={() => setOpen(!open)}>
              {open ? "Hide proof" : `Proof (${r.passages.length})`}
            </button>
          )}
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={5}>
            <ul className="evidence">
              {r.passages.map((p) => (
                <li key={p.chunk_id}>
                  <span className="tag">{p.section}</span>
                  <span className="muted small">{p.chunk_id}</span>
                  <pre>{p.text}</pre>
                </li>
              ))}
            </ul>
          </td>
        </tr>
      )}
    </>
  );
}

function BoardCard({
  row,
  choice,
  onChoice,
  editable,
}: {
  row: BoardRow;
  choice: "approve" | "reject" | null;
  onChoice: (c: "approve" | "reject") => void;
  editable: boolean;
}) {
  const [open, setOpen] = useState(row.rank === 1);
  return (
    <li className={`card ${choice === "reject" ? "dimmed" : ""}`}>
      <div className="card-head">
        <span className="rank">{row.rank}</span>
        <div className="who">
          <strong>{row.full_name || row.candidate_id}</strong>
          <span className="muted">
            {row.title} {"\u00B7"} {row.candidate_id}
          </span>
        </div>
        <div className="score" title="0.75 x requirement score + 0.25 x experience match">
          {row.final.toFixed(2)}
        </div>
      </div>
      <div className="facts">
        <span className={`badge ${row.experience_note.includes("in the") ? "ok" : "warn"}`}>{row.experience_note}</span>
        <span className="muted">requirements {Math.round(row.requirement_score * 100)}%</span>
        {row.strengths.length > 0 && <span className="muted">strong: {row.strengths.join(", ")}</span>}
      </div>
      {row.missing_must_haves.length > 0 && (
        <div className="chips">
          {row.missing_must_haves.map((m) => (
            <span key={m} className="must missing">
              {"\u2715"} {m}
            </span>
          ))}
        </div>
      )}
      {row.needs_review.length > 0 && (
        <div className="chips">
          {row.needs_review.map((m) => (
            <span key={m} className="must unknown">
              ? {m}
            </span>
          ))}
        </div>
      )}
      <div className="actions">
        <button className="link" onClick={() => setOpen(!open)}>
          {open ? "Hide" : "Show"} all {row.requirements.length} requirements
        </button>
        {editable ? (
          <div className="toggle">
            <button className={choice === "approve" ? "on approve" : ""} onClick={() => onChoice("approve")}>
              {"\u2713"} Approve
            </button>
            <button className={choice === "reject" ? "on reject" : ""} onClick={() => onChoice("reject")}>
              {"\u2715"} Reject
            </button>
          </div>
        ) : (
          choice && <span className={`decision ${choice}`}>{choice === "approve" ? "Approved" : "Rejected"}</span>
        )}
      </div>
      {open && (
        <table className="reqs">
          <thead>
            <tr>
              <th>Requirement</th>
              <th>Result</th>
              <th>Score</th>
              <th>Why</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {row.requirements.map((r) => (
              <RequirementRow key={r.name} r={r} />
            ))}
          </tbody>
        </table>
      )}
    </li>
  );
}

export function ScreeningPage({
  job,
  unsaved,
  run,
  setRun,
  onStagesChanged,
}: {
  job: JobDetail;
  unsaved: boolean;
  run: ScreeningRun | null;
  setRun: (r: ScreeningRun) => void;
  onStagesChanged: () => void;
}) {
  const [selected, setSelected] = useState<string[]>(() =>
    job.candidates.slice(0, DEFAULT_SHORTLIST).map((c) => c.candidate_id),
  );
  const [picking, setPicking] = useState(run === null);
  const [choices, setChoices] = useState<Record<string, "approve" | "reject">>({});
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<"start" | "decide" | "resume" | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!run) return;
    const c: Record<string, "approve" | "reject"> = {};
    if (run.decision) {
      run.decision.approved.forEach((id) => (c[id] = "approve"));
      run.decision.rejected.forEach((id) => (c[id] = "reject"));
    } else {
      run.board.forEach((row) => (c[row.candidate_id] = row.missing_must_haves.length <= 2 ? "approve" : "reject"));
    }
    setChoices(c);
  }, [run]);

  const toggle = (id: string) =>
    setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : s.length < MAX_SHORTLIST ? [...s, id] : s));

  async function act(kind: "start" | "decide" | "resume") {
    setBusy(kind);
    setError(null);
    try {
      if (kind === "start") {
        setRun(await startScreening(job.id, selected));
        setPicking(false);
      }
      if (kind === "resume" && run) setRun(await resumeScreening(run.id));
      if (kind === "decide" && run) {
        const approved = Object.keys(choices).filter((id) => choices[id] === "approve");
        const rejected = Object.keys(choices).filter((id) => choices[id] === "reject");
        setRun(await decideScreening(run.id, approved, rejected, note));
        onStagesChanged();
      }
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  if (job.candidates.length === 0) {
    return <div className="empty">Find and save candidates first (step 3).</div>;
  }
  const approvedCount = Object.values(choices).filter((c) => c === "approve").length;
  const rejectedCount = Object.values(choices).filter((c) => c === "reject").length;
  const waiting = run?.status === "awaiting_approval";

  return (
    <>
      {picking ? (
        <div className="panel">
          <p className="muted">
            Pick saved candidates to screen. For every requirement, the screener finds the passages in their resume and
            scores them, or says there is not enough evidence. Then it waits for your approval.
          </p>
          <div className="pick">
            {job.candidates.map((c) => (
              <label key={c.candidate_id} className="pick-item">
                <input type="checkbox" checked={selected.includes(c.candidate_id)} onChange={() => toggle(c.candidate_id)} />
                <span>
                  {c.rank}. {c.full_name}
                </span>
                <span className="muted small">{c.experience_note}</span>
                {c.stage !== "discovered" && <span className={`stage ${c.stage}`}>{c.stage}</span>}
              </label>
            ))}
          </div>
          <div className="actions">
            <span className="muted small">
              {unsaved
                ? "Save your changes first: screening uses the saved scorecard and candidates."
                : `${selected.length} selected (up to ${MAX_SHORTLIST})`}
            </span>
            <div className="actions">
              {run && (
                <button className="link" onClick={() => setPicking(false)}>
                  Cancel
                </button>
              )}
              <button className="primary" disabled={busy !== null || unsaved || selected.length === 0} onClick={() => act("start")}>
                {busy === "start" ? "Screening\u2026 (about 10 seconds)" : `Screen ${selected.length} candidates`}
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="actions spaced">
          <span className="muted">Latest screening run</span>
          <button className="link" disabled={busy !== null || waiting} title={waiting ? "Decide on this run first" : ""} onClick={() => setPicking(true)}>
            Screen different candidates
          </button>
        </div>
      )}

      {error && <div className="error">{error}</div>}

      <LiveActivity jobId={job.id} active={busy !== null} stage="screening" title="Screening graph: live progress" />

      {run && !picking && (
        <>
          <div className={`runbar ${run.status}`}>
            <div>
              <strong>{RUN_LABEL[run.status]}</strong>
              <span className="muted small">
                {" "}
                {"\u00B7"} started {new Date(run.created_at).toLocaleString()} {"\u00B7"} {run.candidate_ids.length} candidates
              </span>
              {run.problems.length > 0 && <div className="muted small">Checks: {run.problems.join("; ")}</div>}
              {run.error && <div className="muted small">{run.error}</div>}
            </div>
            {(run.status === "running" || run.status === "failed") && (
              <button className="primary" disabled={busy !== null} onClick={() => act("resume")}>
                {busy === "resume" ? "Resuming\u2026" : "Resume from the last saved step"}
              </button>
            )}
          </div>

          <ol className="results">
            {run.board.map((row) => (
              <BoardCard
                key={row.candidate_id}
                row={row}
                choice={choices[row.candidate_id] ?? null}
                onChoice={(c) => setChoices({ ...choices, [row.candidate_id]: c })}
                editable={waiting}
              />
            ))}
          </ol>

          {waiting && (
            <div className="panel approvebar">
              <label className="grow">
                Note (optional)
                <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="Why these people" />
              </label>
              <button className="primary" disabled={busy !== null || approvedCount + rejectedCount === 0} onClick={() => act("decide")}>
                {busy === "decide" ? "Saving decision\u2026" : `Approve shortlist (${approvedCount} approved, ${rejectedCount} rejected)`}
              </button>
            </div>
          )}
          {run.status === "approved" && run.decision?.note && <p className="muted">Note: {run.decision.note}</p>}
        </>
      )}
    </>
  );
}
