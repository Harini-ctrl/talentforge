import { useEffect, useState } from "react";
import { listInterviews, type InterviewPlanOut, type ScreeningRun } from "./api";
import { InterviewPanel } from "./Interview";
import { errorText } from "./steps";

export function InterviewsPage({
  run,
  onPlans,
}: {
  run: ScreeningRun | null;
  onPlans: (count: number) => void;
}) {
  const [plans, setPlans] = useState<Record<string, InterviewPlanOut>>({});
  const [error, setError] = useState<string | null>(null);
  const approved = run?.status === "approved" ? run.board.filter((r) => run.decision?.approved.includes(r.candidate_id)) : [];

  useEffect(() => {
    if (!run || run.status !== "approved") return;
    listInterviews(run.id)
      .then((list) => {
        setPlans(Object.fromEntries(list.map((p) => [p.candidate_id, p])));
        onPlans(list.length);
      })
      .catch((e) => setError(errorText(e)));
    // onPlans is a state setter in the parent
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run]);

  if (!run || run.status !== "approved") {
    return <div className="empty">Approve a shortlist in the Screening step first. Interview plans are written for approved candidates only.</div>;
  }
  if (approved.length === 0) {
    return <div className="empty">No candidate was approved in the latest screening run.</div>;
  }
  return (
    <>
      {error && <div className="error">{error}</div>}
      <ol className="results">
        {approved.map((row) => (
          <li key={row.candidate_id} className="card">
            <div className="card-head">
              <span className="rank">{row.rank}</span>
              <div className="who">
                <strong>{row.full_name || row.candidate_id}</strong>
                <span className="muted">
                  {row.title} {"\u00B7"} {row.candidate_id}
                </span>
              </div>
              <div className="score">{row.final.toFixed(2)}</div>
            </div>
            <InterviewPanel
              jobId={run.job_id}
              runId={run.id}
              candidateId={row.candidate_id}
              existing={plans[row.candidate_id] ?? null}
              onChange={(p) => {
                setPlans((all) => {
                  const next = { ...all, [p.candidate_id]: p };
                  onPlans(Object.keys(next).length);
                  return next;
                });
              }}
            />
          </li>
        ))}
      </ol>
    </>
  );
}
