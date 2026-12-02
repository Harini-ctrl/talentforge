import { useEffect, useState } from "react";
import { LiveActivity } from "./Activity";
import { createInterview, saveInterview, type InterviewPlan, type InterviewPlanOut, type QuestionKind } from "./api";

const KIND_LABEL: Record<QuestionKind, string> = {
  gap: "gap",
  verify: "verify",
  strength: "strength",
  experience: "experience",
};

function errorText(e: unknown) {
  return e instanceof Error ? e.message : "Something went wrong";
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

export function InterviewPanel({
  jobId,
  runId,
  candidateId,
  existing,
  onChange,
}: {
  jobId: string;
  runId: string;
  candidateId: string;
  existing: InterviewPlanOut | null;
  onChange: (plan: InterviewPlanOut) => void;
}) {
  const [plan, setPlan] = useState<InterviewPlanOut | null>(existing);
  const [draft, setDraft] = useState<InterviewPlan | null>(existing?.plan ?? null);
  const [busy, setBusy] = useState<"create" | "save" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showTrace, setShowTrace] = useState(false);

  useEffect(() => {
    setPlan(existing);
    setDraft(existing?.plan ?? null);
  }, [existing]);

  async function create() {
    if (plan && draft && !same(draft, plan.plan) && !window.confirm("Discard your unsaved edits and write a new plan?")) return;
    setBusy("create");
    setError(null);
    try {
      const p = await createInterview(runId, candidateId);
      setPlan(p);
      setDraft(p.plan);
      onChange(p);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    if (!plan || !draft) return;
    setBusy("save");
    setError(null);
    try {
      const p = await saveInterview(plan.id, draft);
      setPlan(p);
      setDraft(p.plan);
      onChange(p);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  const dirty = !!plan && !!draft && !same(draft, plan.plan);
  const updateQ = (i: number, patch: Partial<InterviewPlan["questions"][number]>) =>
    draft && setDraft({ ...draft, questions: draft.questions.map((q, j) => (j === i ? { ...q, ...patch } : q)) });
  const removeQ = (i: number) => draft && setDraft({ ...draft, questions: draft.questions.filter((_, j) => j !== i) });

  return (
    <div className="interview">
      <div className="actions">
        <strong>Interview plan</strong>
        <button className={plan ? "link" : "primary"} disabled={busy !== null} onClick={create}>
          {busy === "create" ? "Writing questions\u2026 (about 30 seconds)" : plan ? "Write a new plan" : "Plan interview"}
        </button>
      </div>
      {error && <div className="error">{error}</div>}
      <LiveActivity jobId={jobId} active={busy === "create"} stage="interview" title="Interview agent (MCP tools): live progress" />
      {plan && draft && (
        <>
          <p className="muted small">
            {plan.model} {"\u00B7"} {new Date(plan.updated_at).toLocaleString()}
            {plan.edited ? " \u00B7 edited by you" : ""}
          </p>
          {draft.summary && <p>{draft.summary}</p>}
          {plan.problems.length > 0 && (
            <div className="muted small">Checks: {plan.problems.join("; ")}</div>
          )}
          <ol className="questions">
            {draft.questions.map((q, i) => (
              <li key={i} className="question">
                <div className="qhead">
                  <span className={`qkind ${q.kind}`}>{KIND_LABEL[q.kind]}</span>
                  <span className="muted small">{q.requirement}</span>
                  <button className="link danger" title="Remove this question" onClick={() => removeQ(i)}>
                    {"\u2715"}
                  </button>
                </div>
                <textarea rows={2} value={q.question} onChange={(e) => updateQ(i, { question: e.target.value })} />
                <label className="muted small">
                  Listen for
                  <input value={q.listen_for} onChange={(e) => updateQ(i, { listen_for: e.target.value })} />
                </label>
                {q.why && <div className="muted small">Why: {q.why}</div>}
                {q.cited_chunk_ids.length > 0 && (
                  <div className="muted small">Based on: {q.cited_chunk_ids.join(", ")}</div>
                )}
              </li>
            ))}
          </ol>
          <div className="actions">
            <button className="link" onClick={() => setShowTrace(!showTrace)}>
              {showTrace ? "Hide" : "Show"} how the agent worked
            </button>
            <div>
              {dirty && (
                <button className="link" disabled={busy !== null} onClick={() => setDraft(plan.plan)}>
                  Undo edits
                </button>
              )}{" "}
              <button className="primary" disabled={!dirty || busy !== null || draft.questions.length === 0} onClick={save}>
                {busy === "save" ? "Saving\u2026" : dirty ? "Save questions" : "Saved"}
              </button>
            </div>
          </div>
          {showTrace && (
            <div className="trace muted small">
              <div>
                Tool calls (through the TalentForge MCP server):{" "}
                {plan.tool_calls.map((t) => (t.topic ? `${t.tool}(${t.topic})` : t.tool)).join(", ") || "none"}
              </div>
              {plan.dropped.length > 0 && (
                <div>
                  Removed by the checks:
                  <ul>
                    {plan.dropped.map((d, i) => (
                      <li key={i}>
                        {d.reason}: {d.question}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
