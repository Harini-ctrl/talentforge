import { useEffect, useRef, useState } from "react";
import { getActivity, type ActivityEvent } from "./api";

const POLL_MS = 700;
const ICON: Record<ActivityEvent["kind"], string> = { step: "\u2713", wait: "\u23F8", done: "\u2605", error: "!" };

/**
 * A live timeline of what the agents are doing for this job. It polls while `active` is true and
 * keeps the last run's steps on screen afterwards, so the recruiter can see how the result was made.
 */
export function LiveActivity({ jobId, active, stage, title }: { jobId: string; active: boolean; stage: string; title: string }) {
  const [events, setEvents] = useState<ActivityEvent[]>([]);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const since = useRef(0);

  useEffect(() => {
    if (!active) return;
    const start = Date.now();
    setStartedAt(start);
    setEvents([]);
    since.current = 0;
    let stopped = false;

    async function poll() {
      try {
        const r = await getActivity(jobId, since.current);
        if (stopped) return;
        since.current = r.latest;
        const mine = r.events.filter((e) => e.stage === stage && e.at * 1000 >= start - 1500);
        if (mine.length) setEvents((prev) => [...prev, ...mine]);
      } catch {
        // progress is a nice-to-have; a failed poll is ignored
      }
    }
    poll();
    const timer = window.setInterval(poll, POLL_MS);
    const clock = window.setInterval(() => setElapsed(Math.round((Date.now() - start) / 1000)), 1000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
      window.clearInterval(clock);
      // one last fetch, so the final steps (written just before the request returned) show up
      getActivity(jobId, since.current)
        .then((r) => setEvents((prev) => [...prev, ...r.events.filter((e) => e.stage === stage && e.at * 1000 >= start - 1500)]))
        .catch(() => undefined);
    };
  }, [active, jobId, stage]);

  if (!active && events.length === 0) return null;
  const unique = events.filter((e, i) => events.findIndex((x) => x.seq === e.seq) === i);

  return (
    <div className={`activity ${active ? "live" : ""}`}>
      <div className="activity-head">
        <strong>
          {active && <span className="pulse" />}
          {title}
        </strong>
        <span className="muted small">{active ? `working\u2026 ${elapsed}s` : startedAt ? "finished" : ""}</span>
      </div>
      <ol className="timeline">
        {unique.map((e) => (
          <li key={e.seq} className={e.kind}>
            <span className="tl-icon">{ICON[e.kind]}</span>
            <span className="tl-node">{e.node.replace(/_/g, " ")}</span>
            <span className="tl-text">{e.text}</span>
            <span className="tl-time muted small">{new Date(e.at * 1000).toLocaleTimeString()}</span>
          </li>
        ))}
        {active && (
          <li className="pending">
            <span className="tl-icon spinner" />
            <span className="tl-text muted">{unique.length ? "next step\u2026" : "starting\u2026"}</span>
          </li>
        )}
      </ol>
    </div>
  );
}
