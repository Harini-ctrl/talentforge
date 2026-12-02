import { useEffect, useState } from "react";
import { getJob, saveJob, searchJob, type JobDetail, type Ranking, type Scorecard } from "./api";
import { errorText } from "./steps";

export const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

export interface UnsavedSearch {
  id: string;
  card: Scorecard;
  ranking: Ranking;
}

/** Everything about one job that more than one page needs: the job, the edited scorecard, the
 *  latest search and what is saved. Lives as long as the job is open, so moving between pages
 *  keeps unsaved edits and results. */
export function useWorkspace(
  jobId: string,
  onChanged: () => void,
  onUnsavedChange: (unsaved: boolean) => void,
) {
  const [job, setJob] = useState<JobDetail | null>(null);
  const [draft, setDraft] = useState<Scorecard | null>(null);
  const [search, setSearch] = useState<UnsavedSearch | null>(null);
  const [savedSearchId, setSavedSearchId] = useState<string | null>(null);
  const [limit, setLimit] = useState(10);
  const [busy, setBusy] = useState<"search" | "save" | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getJob(jobId)
      .then((j) => {
        setJob(j);
        setDraft(j.scorecard);
      })
      .catch((e) => setError(errorText(e)));
  }, [jobId]);

  const cardChanged = !!job && !!draft && !same(draft, job.scorecard);
  const searchUnsaved = !!search && search.id !== savedSearchId;
  const searchMatchesDraft = !!search && !!draft && same(search.card, draft);
  const unsaved = cardChanged || searchUnsaved;

  useEffect(() => {
    onUnsavedChange(unsaved);
  }, [unsaved, onUnsavedChange]);

  async function runSearch() {
    if (!draft) return;
    setBusy("search");
    setError(null);
    try {
      const r = await searchJob(jobId, draft, limit);
      setSearch({ id: r.search_id, card: draft, ranking: r.search });
      onChanged();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  async function save(withResults: boolean) {
    if (!draft) return;
    setBusy("save");
    setError(null);
    try {
      const saved = await saveJob(jobId, draft, withResults && search ? search.id : null);
      setJob(saved);
      setDraft(saved.scorecard);
      if (withResults && search) {
        setSavedSearchId(search.id);
        setSearch({ ...search, card: saved.scorecard ?? search.card });
      }
      onChanged();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  async function reload() {
    try {
      setJob(await getJob(jobId));
      onChanged();
    } catch (e) {
      setError(errorText(e));
    }
  }

  return {
    job, draft, setDraft, search, savedSearchId, limit, setLimit, busy, error, setError,
    cardChanged, searchUnsaved, searchMatchesDraft, unsaved, runSearch, save, reload,
  };
}

export type Workspace = ReturnType<typeof useWorkspace>;
