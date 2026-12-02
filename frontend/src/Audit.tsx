import { useCallback, useEffect, useState } from "react";
import { getAuditSummary, type AuditSummary } from "./api";
import { PageHead, errorText } from "./steps";

const PERIODS = [
  { hours: 1, label: "Last hour" },
  { hours: 24, label: "Last 24 hours" },
  { hours: 24 * 7, label: "Last 7 days" },
  { hours: 24 * 30, label: "Last 30 days" },
];

const percent = (rate: number) => `${Math.round(rate * 100)}%`;

function Stat({ label, value, note, tone }: { label: string; value: string | number; note?: string; tone?: "good" | "bad" }) {
  return (
    <div className={`stat-card ${tone ?? ""}`}>
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
      {note && <span className="muted small">{note}</span>}
    </div>
  );
}

function Bars({ title, counts }: { title: string; counts: Record<string, number> }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const top = entries[0]?.[1] ?? 1;
  return (
    <section className="panel">
      <h3>{title}</h3>
      {entries.length === 0 && <p className="muted">Nothing yet.</p>}
      <ul className="bars">
        {entries.map(([name, count]) => (
          <li key={name}>
            <span className="bar-name">{name || "(none)"}</span>
            <span className="bar-track">
              <span className="bar-fill" style={{ width: `${(count / top) * 100}%` }} />
            </span>
            <span className="bar-count">{count}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function AuditPage() {
  const [hours, setHours] = useState(24);
  const [data, setData] = useState<AuditSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    setBusy(true);
    setError(null);
    getAuditSummary(hours)
      .then(setData)
      .catch((e) => setError(errorText(e)))
      .finally(() => setBusy(false));
  }, [hours]);

  useEffect(load, [load]);

  return (
    <div className="page">
      <PageHead title="Audit log">
        Every sign-in and every action, who did it, and whether the policy allowed it. Only admins can see this page.
      </PageHead>
      <div className="page-body">
        <div className="audit-tools">
          <select value={hours} onChange={(e) => setHours(Number(e.target.value))} aria-label="Period">
            {PERIODS.map((p) => (
              <option key={p.hours} value={p.hours}>
                {p.label}
              </option>
            ))}
          </select>
          <button className="link" disabled={busy} onClick={load}>
            {busy ? "Loading\u2026" : "Refresh"}
          </button>
        </div>
        {error && <div className="error">{error}</div>}
        {data && (
          <>
            <div className="stat-grid">
              <Stat label="Events" value={data.events} note={`${data.by_user ? Object.keys(data.by_user).length : 0} people`} />
              <Stat label="Denied" value={data.denied} note={`${percent(data.denial_rate)} of events`} tone={data.denied ? "bad" : undefined} />
              <Stat label="Sign-ins" value={data.sign_ins} note={`${data.failed_sign_ins} failed`} tone={data.failed_sign_ins ? "bad" : "good"} />
              <Stat
                label="Shortlist decisions"
                value={`${data.screening_candidates_approved} / ${data.screening_candidates_rejected}`}
                note="approved / rejected"
              />
            </div>
            <div className="audit-split">
              <Bars title="Who did what" counts={data.by_user} />
              <Bars title="Why actions were denied" counts={data.denied_by_reason} />
            </div>
            <section className="panel">
              <h3>Latest events</h3>
              {data.recent.length === 0 ? (
                <p className="muted">No events in this period.</p>
              ) : (
                <div className="table-wrap">
                  <table className="reqs audit-table">
                    <thead>
                      <tr>
                        <th>When</th>
                        <th>Who</th>
                        <th>Action</th>
                        <th>Outcome</th>
                        <th>Reason</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.recent.map((r, i) => (
                        <tr key={`${r.at}-${i}`}>
                          <td className="nowrap">{new Date(r.at).toLocaleString()}</td>
                          <td className="nowrap">
                            {r.user} {r.role && r.role !== "-" && <span className={`role-badge ${r.role}`}>{r.role}</span>}
                          </td>
                          <td>
                            <code>{r.action}</code>
                          </td>
                          <td>
                            <span className={`outcome ${r.outcome}`}>{r.outcome === "allow" ? "Allowed" : "Denied"}</span>
                          </td>
                          <td className="muted">{r.reason ?? ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}
      </div>
    </div>
  );
}
