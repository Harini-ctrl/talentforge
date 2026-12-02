import { useEffect, useState } from "react";
import {
  decideOutreach,
  listOutreach,
  resumeOutreach,
  startOutreach,
  type InviteDraft,
  type OutreachRun,
  type ScreeningRun,
  type SendResult,
} from "./api";
import { LiveActivity } from "./Activity";
import { errorText } from "./steps";

const MINUTES = [30, 45, 60];
const RESULT_LABEL: Record<SendResult["status"], string> = {
  dry_run: "Saved to the outbox (dry run)",
  sent: "Sent",
  skipped: "Skipped",
  unconfirmed: "Not retried: unknown earlier attempt",
  failed: "Failed",
  denied: "Not sent",
};

export function slotLabel(iso: string) {
  return new Date(iso).toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    weekday: "short",
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

interface Edit {
  include: boolean;
  subject: string;
  message: string;
  slot: string;
}

function DraftCard({
  d,
  edit,
  slots,
  clash,
  onChange,
}: {
  d: InviteDraft;
  edit: Edit;
  slots: string[];
  clash: boolean;
  onChange: (patch: Partial<Edit>) => void;
}) {
  return (
    <li className={`card ${edit.include ? "" : "dimmed"}`}>
      <div className="card-head">
        <input type="checkbox" className="check" checked={edit.include} onChange={(e) => onChange({ include: e.target.checked })} />
        <div className="who">
          <strong>{d.full_name || d.candidate_id}</strong>
          <span className="muted">{d.email ?? "no email on file"}</span>
        </div>
        <span className="muted small" title="How warm and clear Jev rates the email, out of 4">
          tone {d.tone === null ? "-" : d.tone.toFixed(1)} / 4
        </span>
      </div>
      {d.flags.length > 0 && (
        <div className="warning tight">
          {d.flags.map((f) => (
            <div key={f}>{f}</div>
          ))}
        </div>
      )}
      <div className="field">
        <label htmlFor={`t-${d.candidate_id}`}>Interview time (IST)</label>
        <select id={`t-${d.candidate_id}`} value={edit.slot} onChange={(e) => onChange({ slot: e.target.value })} disabled={!edit.include}>
          {slots.map((s) => (
            <option key={s} value={s}>
              {slotLabel(s)}
            </option>
          ))}
        </select>
        {clash && edit.include && <span className="error-inline">Another invite uses this time.</span>}
      </div>
      <div className="field">
        <label htmlFor={`s-${d.candidate_id}`}>Subject</label>
        <input id={`s-${d.candidate_id}`} value={edit.subject} disabled={!edit.include} onChange={(e) => onChange({ subject: e.target.value })} />
      </div>
      <div className="field">
        <label htmlFor={`m-${d.candidate_id}`}>Message</label>
        <textarea id={`m-${d.candidate_id}`} rows={7} value={edit.message} disabled={!edit.include} onChange={(e) => onChange({ message: e.target.value })} />
      </div>
      <p className="muted small">
        Added automatically after your text: the proposed time ({slotLabel(edit.slot)}), the video link, the calendar invite
        (.ics) and the sign-off.
        {d.fixed.length > 0 && " The first draft failed a check and was written again."}
      </p>
    </li>
  );
}

function Results({ run }: { run: OutreachRun }) {
  const names = new Map(run.drafts.map((d) => [d.candidate_id, d.full_name || d.candidate_id]));
  const blocked = run.decision?.blocked ?? [];
  const skipped = run.decision?.skipped ?? [];
  return (
    <div className="panel">
      <h3>{run.dry_run ? "Dry run finished: nothing was emailed" : "Invites sent"}</h3>
      <ul className="resultlist">
        {run.results.map((r) => (
          <li key={r.candidate_id}>
            <strong>{names.get(r.candidate_id)}</strong>
            <span className={`status ${r.status === "sent" || r.status === "dry_run" ? "scored" : "no_evidence"}`}>
              {RESULT_LABEL[r.status]}
            </span>
            <span className="muted small">{r.reference || r.reason}</span>
          </li>
        ))}
        {blocked.map((b) => (
          <li key={b.candidate_id}>
            <strong>{names.get(b.candidate_id)}</strong>
            <span className="status no_evidence">Blocked by the checks</span>
            <span className="muted small">{b.reasons.join(" ")}</span>
          </li>
        ))}
        {skipped.map((c) => (
          <li key={c}>
            <strong>{names.get(c)}</strong>
            <span className="status needs_review">Left out by you</span>
          </li>
        ))}
      </ul>
      {run.dry_run && (
        <p className="muted small">
          Each message, with its calendar invite attached, was written as an .eml file in data/outbox. Open one in a mail
          app to see exactly what would be sent.
        </p>
      )}
    </div>
  );
}

export function OutreachPage({ run }: { run: ScreeningRun | null }) {
  const [runs, setRuns] = useState<OutreachRun[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [minutes, setMinutes] = useState(45);
  const [edits, setEdits] = useState<Record<string, Edit>>({});
  const [busy, setBusy] = useState<"start" | "send" | "resume" | null>(null);
  const [error, setError] = useState<string | null>(null);

  const approvedRows = run?.status === "approved" ? run.board.filter((r) => run.decision?.approved.includes(r.candidate_id)) : [];
  const latest = runs[0] ?? null;
  const invited = new Set(
    runs.flatMap((r) => r.results.filter((x) => x.status === "dry_run" || x.status === "sent").map((x) => x.candidate_id)),
  );
  const open = approvedRows.filter((r) => !invited.has(r.candidate_id));

  useEffect(() => {
    if (!run || run.status !== "approved") return;
    listOutreach(run.id)
      .then(setRuns)
      .catch((e) => setError(errorText(e)))
      .finally(() => setLoaded(true));
  }, [run]);

  useEffect(() => {
    setSelected(open.map((r) => r.candidate_id).slice(0, 5));
    // reselect only when the set of people left to invite changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loaded, runs.length]);

  useEffect(() => {
    if (latest?.status !== "awaiting_approval") return;
    setEdits(Object.fromEntries(latest.drafts.map((d) => [d.candidate_id, { include: true, subject: d.subject, message: d.message, slot: d.slot }])));
    // fill the editor once per run
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [latest?.id, latest?.status]);

  if (!run || run.status !== "approved") {
    return <div className="empty">Approve a shortlist in the Screening step first. Only approved candidates can be invited.</div>;
  }
  if (approvedRows.length === 0) {
    return <div className="empty">No candidate was approved in the latest screening run.</div>;
  }

  const upsert = (r: OutreachRun) => setRuns((all) => [r, ...all.filter((x) => x.id !== r.id)]);

  async function act(kind: "start" | "send" | "resume") {
    setBusy(kind);
    setError(null);
    try {
      if (kind === "start" && run) upsert(await startOutreach(run.id, selected, minutes));
      if (kind === "resume" && latest) upsert(await resumeOutreach(latest.id));
      if (kind === "send" && latest) {
        const send = latest.drafts
          .filter((d) => edits[d.candidate_id]?.include)
          .map((d) => ({ candidate_id: d.candidate_id, subject: edits[d.candidate_id].subject, message: edits[d.candidate_id].message, slot: edits[d.candidate_id].slot }));
        upsert(await decideOutreach(latest.id, send, ""));
      }
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  const toggle = (id: string) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));
  const dry = latest ? latest.dry_run : true;
  const waiting = latest?.status === "awaiting_approval";
  const chosen = latest ? latest.drafts.filter((d) => edits[d.candidate_id]?.include) : [];
  const slotCount = new Map<string, number>();
  chosen.forEach((d) => slotCount.set(edits[d.candidate_id].slot, (slotCount.get(edits[d.candidate_id].slot) ?? 0) + 1));
  const hasClash = [...slotCount.values()].some((n) => n > 1);

  return (
    <>
      <div className={`banner ${dry ? "dry" : "live"}`}>
        {dry ? (
          <>
            <strong>Dry run.</strong> Nothing is emailed. Each invite is written to <code>data/outbox</code> as an .eml file, with its calendar invite.
          </>
        ) : (
          <>
            <strong>Live.</strong> Approved invites are emailed to the candidates.
          </>
        )}
      </div>
      {error && <div className="error">{error}</div>}

      <LiveActivity jobId={run.job_id} active={busy !== null} stage="outreach" title="Outreach graph: live progress" />

      {waiting && latest ? (
        <>
          <p className="muted">
            Read each email and change anything you like. This is the second approval: nothing is sent until you click the button at the end.
          </p>
          <ol className="results">
            {latest.drafts.map((d) =>
              edits[d.candidate_id] ? (
                <DraftCard
                  key={d.candidate_id}
                  d={d}
                  edit={edits[d.candidate_id]}
                  slots={latest.free_slots}
                  clash={(slotCount.get(edits[d.candidate_id].slot) ?? 0) > 1}
                  onChange={(patch) => setEdits((all) => ({ ...all, [d.candidate_id]: { ...all[d.candidate_id], ...patch } }))}
                />
              ) : null,
            )}
          </ol>
          <div className="panel approvebar">
            <span className="muted grow">{chosen.length} of {latest.drafts.length} invites selected</span>
            <button className="primary" disabled={busy !== null || chosen.length === 0 || hasClash} onClick={() => act("send")}>
              {busy === "send" ? "Sending\u2026" : dry ? `Approve and run dry send (${chosen.length})` : `Approve and send ${chosen.length} invites`}
            </button>
          </div>
        </>
      ) : (
        <>
          {latest && latest.status === "done" && <Results run={latest} />}
          {latest && (latest.status === "running" || latest.status === "failed") && (
            <div className={`runbar ${latest.status}`}>
              <div>
                <strong>Stopped before it finished</strong>
                {latest.error && <div className="muted small">{latest.error}</div>}
              </div>
              <button className="primary" disabled={busy !== null} onClick={() => act("resume")}>
                {busy === "resume" ? "Resuming\u2026" : "Resume from the last saved step"}
              </button>
            </div>
          )}
          {open.length > 0 ? (
            <div className="panel">
              <h3>{invited.size > 0 ? "Invite more candidates" : "Who to invite"}</h3>
              <div className="pick">
                {open.map((r) => (
                  <label key={r.candidate_id} className="pick-item">
                    <input type="checkbox" checked={selected.includes(r.candidate_id)} onChange={() => toggle(r.candidate_id)} />
                    <span>{r.full_name || r.candidate_id}</span>
                    <span className="muted small">{r.title}</span>
                  </label>
                ))}
              </div>
              <div className="actions">
                <label className="inline">
                  Interview length{" "}
                  <select value={minutes} onChange={(e) => setMinutes(Number(e.target.value))}>
                    {MINUTES.map((m) => (
                      <option key={m} value={m}>
                        {m} minutes
                      </option>
                    ))}
                  </select>
                </label>
                <button className="primary" disabled={busy !== null || selected.length === 0 || selected.length > 10} onClick={() => act("start")}>
                  {busy === "start" ? "Writing invites\u2026 (about 10 seconds)" : `Write ${selected.length} invites`}
                </button>
              </div>
              <p className="muted small">
                The writer sees only the role and up to two strengths. It never sees names, scores, gaps or interview questions. Times are chosen in code: weekdays 10:00 to 17:00 IST, never over lunch, at least 24 hours ahead.
              </p>
            </div>
          ) : (
            loaded && <div className="empty">Every approved candidate has been invited for this job.</div>
          )}
        </>
      )}
    </>
  );
}
