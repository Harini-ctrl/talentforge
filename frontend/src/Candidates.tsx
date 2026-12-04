import { useState } from "react";
import { LiveActivity } from "./Activity";
import type { Evidence, JobDetail, MustCheck, Scorecard } from "./api";
import { previewQuery } from "./Scorecard";
import { money, pct } from "./steps";
import type { Workspace } from "./workspace";

const MAX_FIT = 4;

/** What a result card shows; built from a fresh search or from the stored pipeline. */
interface CardData {
  candidate_id: string;
  name: string;
  title: string;
  city: string | null;
  rank: number;
  dense_rank: number | null;
  score: number | null;
  must_coverage: number | null;
  checks: MustCheck[];
  missing: string[];
  jev_fit: number | null;
  experience_note: string;
  evidence: Evidence[];
}

function Movement({ rank, denseRank }: { rank: number; denseRank: number | null }) {
  if (denseRank === null) return null;
  if (rank === denseRank) return <span className="move same">same as the first search</span>;
  const up = denseRank > rank;
  return (
    <span className={`move ${up ? "up" : "down"}`}>
      {up ? "\u25B2" : "\u25BC"} was #{denseRank} in the first search
    </span>
  );
}

function ExperienceBadge({ note }: { note: string }) {
  const kind = note.includes("in the") ? "ok" : note.includes("above") || note.includes("below") ? "warn" : "plain";
  return <span className={`badge ${kind}`}>{note}</span>;
}

function MustChips({ checks, missing }: { checks: MustCheck[]; missing: string[] }) {
  if (checks.length > 0) {
    return (
      <div className="chips">
        {checks.map((c) => (
          <span
            key={c.name}
            className={`must ${c.met === null ? "unknown" : c.met ? "met" : "missing"}`}
            title={c.probability === null ? "No answer from Jev" : `Jev: ${Math.round(c.probability * 100)}% likely shown`}
          >
            {c.met === null ? "?" : c.met ? "\u2713" : "\u2715"} {c.name}
          </span>
        ))}
      </div>
    );
  }
  if (missing.length === 0) return null;
  return (
    <div className="chips">
      {missing.map((m) => (
        <span key={m} className="must missing">
          {"\u2715"} {m}
        </span>
      ))}
    </div>
  );
}

function ResultCard({ c }: { c: CardData }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="card">
      <div className="card-head">
        <span className="rank">{c.rank}</span>
        <div className="who">
          <strong>{c.name}</strong>
          <span className="muted">
            {c.title}
            {c.city ? ` \u00B7 ${c.city}` : ""} {"\u00B7"} {c.candidate_id}
          </span>
        </div>
        <div className="score" title="Final score from 0 to 1">
          {c.score === null ? "-" : c.score.toFixed(2)}
        </div>
      </div>
      <div className="facts">
        <ExperienceBadge note={c.experience_note} />
        <span className="muted">must-haves shown {pct(c.must_coverage)}</span>
        <span className="muted">
          Jev skill fit {c.jev_fit === null ? "-" : `${c.jev_fit.toFixed(2)} / ${MAX_FIT}`}
        </span>
        <Movement rank={c.rank} denseRank={c.dense_rank} />
      </div>
      <MustChips checks={c.checks} missing={c.missing} />
      {c.evidence.length > 0 && (
        <>
          <button className="link" onClick={() => setOpen(!open)}>
            {open ? "Hide" : "Show"} the {c.evidence.length} best-matching passages
          </button>
          {open && (
            <ul className="evidence">
              {c.evidence.map((e) => (
                <li key={e.chunk_id}>
                  <span className="tag">{e.section}</span>
                  <pre>{e.text}</pre>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </li>
  );
}

/** Save button and its explanation; shown on the Scorecard and Candidates pages. */
export function SaveBar({ ws }: { ws: Workspace }) {
  const { search, unsaved, cardChanged, searchUnsaved, searchMatchesDraft, busy, job } = ws;
  let saveLabel = "Saved";
  let saveWithResults = false;
  let saveNote: string | null = null;
  if (searchUnsaved && searchMatchesDraft && search) {
    saveLabel = `Save scorecard and these ${search.ranking.candidates.length} candidates`;
    saveWithResults = true;
  } else if (searchUnsaved && cardChanged) {
    saveLabel = "Save scorecard only";
    saveNote = "You changed the scorecard after the last search. Search again to save new results with it.";
  } else if (cardChanged) {
    saveLabel = "Save scorecard";
  }
  return (
    <section className={`panel savebar ${unsaved ? "unsaved" : ""}`}>
      <div>
        {unsaved ? <strong>Not saved yet.</strong> : <span className="muted">Everything is saved.</span>}
        {saveNote && <div className="muted small">{saveNote}</div>}
        {!unsaved && job && job.candidates.length > 0 && (
          <div className="muted small">{job.candidates.length} candidates saved for this job.</div>
        )}
      </div>
      <div className="actions">
        {cardChanged && job && (
          <button className="link" disabled={busy !== null} onClick={() => ws.setDraft(job.scorecard)}>
            Undo scorecard changes
          </button>
        )}
        <button
          className="primary"
          disabled={!unsaved || busy !== null || (searchUnsaved && !searchMatchesDraft && !cardChanged)}
          onClick={() => ws.save(saveWithResults)}
        >
          {busy === "save" ? "Saving\u2026" : saveLabel}
        </button>
      </div>
    </section>
  );
}

function cardsFor(ws: Workspace, job: JobDetail): CardData[] {
  const people = new Map(job.candidates.map((c) => [c.candidate_id, c]));
  if (ws.search) {
    return ws.search.ranking.candidates.map((c) => ({
      candidate_id: c.candidate_id,
      name: c.full_name || people.get(c.candidate_id)?.full_name || c.title,
      title: c.title,
      city: c.city ?? people.get(c.candidate_id)?.city ?? null,
      rank: c.rank,
      dense_rank: c.dense_rank,
      score: c.score,
      must_coverage: c.must_coverage,
      checks: c.must_checks,
      missing: [],
      jev_fit: c.jev_fit,
      experience_note: c.experience_note,
      evidence: c.evidence,
    }));
  }
  return job.candidates.map((c) => ({
    candidate_id: c.candidate_id,
    name: c.full_name,
    title: c.title,
    city: c.city,
    rank: c.rank ?? 0,
    dense_rank: c.dense_rank,
    score: c.score,
    must_coverage: c.must_coverage,
    checks: [],
    missing: c.missing,
    jev_fit: c.jev_fit,
    experience_note: c.experience_note,
    evidence: [],
  }));
}

export function CandidatesPage({ ws }: { ws: Workspace }) {
  const { job, draft, search, busy, searchUnsaved } = ws;
  if (!job || !draft) return null;
  const cards = cardsFor(ws, job);
  const noStrongMatch = search ? search.ranking.no_strong_match : job.no_strong_match;
  return (
    <>
      <section className="panel find">
        <div>
          <div className="muted">The search will use</div>
          <code>{previewQuery(draft as Scorecard)}</code>
        </div>
        <div className="actions">
          <label>
            Show top{" "}
            <select value={ws.limit} onChange={(e) => ws.setLimit(Number(e.target.value))}>
              {[5, 10, 20].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          <button className="primary" disabled={busy !== null} onClick={ws.runSearch}>
            {busy === "search" ? "Searching and checking resumes\u2026" : search ? "Search again" : "Find candidates"}
          </button>
        </div>
      </section>

      <SaveBar ws={ws} />

      <LiveActivity jobId={job.id} active={busy === "search"} stage="search" title="Search and ranking: live progress" />

      {noStrongMatch && cards.length > 0 && (
        <div className="warning">
          No strong match: even the best candidate scores below 0.50. The people below are the closest, but consider
          widening the scorecard or the experience range.
        </div>
      )}
      {search ? (
        <p className="stats">
          {searchUnsaved ? "Unsaved search: " : "Saved search: "}
          {search.ranking.candidates.length} candidates in {(search.ranking.elapsed_ms / 1000).toFixed(1)} s {"\u00B7"} Jev
          checked {search.ranking.jev_calls - search.ranking.jev_failures} of {search.ranking.jev_calls} resumes {"\u00B7"}{" "}
          {search.ranking.jev_input_tokens.toLocaleString()} input tokens {"\u00B7"} {money(search.ranking.jev_cost_usd)}
        </p>
      ) : (
        cards.length > 0 && (
          <p className="stats">{cards.length} saved candidates. Search again to see each must-have check and the passages.</p>
        )
      )}
      {cards.length > 0 ? (
        <ol className="results">
          {cards.map((c) => (
            <ResultCard key={c.candidate_id} c={c} />
          ))}
        </ol>
      ) : (
        <div className="empty">No candidates yet. Click Find candidates, then Save to keep the results.</div>
      )}
    </>
  );
}
