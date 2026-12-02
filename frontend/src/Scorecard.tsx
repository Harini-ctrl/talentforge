import type { Kind, Requirement, Scorecard, Seniority } from "./api";

const MAX_REQUIREMENTS = 10;
const KINDS: Kind[] = ["skill", "experience", "education", "domain", "other"];
const LEVELS: Seniority[] = ["junior", "mid", "senior", "lead", "unspecified"];

function YearsInput({ label, value, onChange }: { label: string; value: number | null; onChange: (v: number | null) => void }) {
  return (
    <label>
      {label}
      <input
        type="number"
        min={0}
        max={40}
        className="narrow"
        value={value ?? ""}
        onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}
      />
    </label>
  );
}

/** The query the backend will build; shown so the recruiter sees what a search will use. */
export function previewQuery(card: Scorecard): string {
  const level = card.seniority;
  const prefix = level === "unspecified" || card.role_title.toLowerCase().includes(level) ? "" : `${level} `;
  const musts = card.requirements.filter((r) => r.must_have && r.search_query.trim()).map((r) => r.search_query);
  const phrases = musts.length ? musts : card.requirements.slice(0, 3).map((r) => r.search_query);
  return `${prefix}${card.role_title}: ${phrases.join("; ")}`;
}

export function ScorecardEditor({ card, onChange }: { card: Scorecard; onChange: (card: Scorecard) => void }) {
  const update = (patch: Partial<Scorecard>) => onChange({ ...card, ...patch });
  const updateReq = (i: number, patch: Partial<Requirement>) =>
    update({ requirements: card.requirements.map((r, j) => (j === i ? { ...r, ...patch } : r)) });
  const removeReq = (i: number) => update({ requirements: card.requirements.filter((_, j) => j !== i) });
  const addReq = () =>
    update({
      requirements: [
        ...card.requirements,
        { name: "", description: "", kind: "skill", weight: 3, must_have: false, search_query: "" },
      ],
    });

  return (
    <section className="panel">
      <div className="row">
        <label className="grow">
          Role title
          <input value={card.role_title} onChange={(e) => update({ role_title: e.target.value })} />
        </label>
        <label>
          Seniority
          <select value={card.seniority} onChange={(e) => update({ seniority: e.target.value as Seniority })}>
            {LEVELS.map((l) => (
              <option key={l}>{l}</option>
            ))}
          </select>
        </label>
        <YearsInput label="Min years" value={card.min_years} onChange={(v) => update({ min_years: v })} />
        <YearsInput label="Max years" value={card.max_years} onChange={(v) => update({ max_years: v })} />
      </div>
      {card.summary && <p className="muted">{card.summary}</p>}

      <table className="reqs">
        <thead>
          <tr>
            <th>Requirement</th>
            <th>Type</th>
            <th title="5 = critical, 1 = nice to have">Weight</th>
            <th title="Must-haves are checked one by one on every resume">Must</th>
            <th>Search phrase</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {card.requirements.map((r, i) => (
            <tr key={i}>
              <td>
                <input value={r.name} onChange={(e) => updateReq(i, { name: e.target.value })} />
              </td>
              <td>
                <select value={r.kind} onChange={(e) => updateReq(i, { kind: e.target.value as Kind })}>
                  {KINDS.map((k) => (
                    <option key={k}>{k}</option>
                  ))}
                </select>
              </td>
              <td>
                <select value={r.weight} onChange={(e) => updateReq(i, { weight: Number(e.target.value) })}>
                  {[5, 4, 3, 2, 1].map((w) => (
                    <option key={w}>{w}</option>
                  ))}
                </select>
              </td>
              <td className="center">
                <input type="checkbox" checked={r.must_have} onChange={(e) => updateReq(i, { must_have: e.target.checked })} />
              </td>
              <td>
                <input value={r.search_query} onChange={(e) => updateReq(i, { search_query: e.target.value })} />
              </td>
              <td>
                <button className="link danger" title="Remove" onClick={() => removeReq(i)}>
                  {"\u2715"}
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="actions">
        <button className="link" disabled={card.requirements.length >= MAX_REQUIREMENTS} onClick={addReq}>
          + Add requirement
        </button>
        <span className="muted small">Edits are not saved until you click Save.</span>
      </div>
    </section>
  );
}
