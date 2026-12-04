export interface Evidence {
  chunk_id: string;
  section: string;
  job: string;
  text: string;
}

export interface Health {
  status: string;
  collection: string;
  chunks: number;
  candidates: number | null;
  jev_model: string;
  rescore_top: number;
}

export type Kind = "skill" | "experience" | "education" | "domain" | "other";
export type Seniority = "junior" | "mid" | "senior" | "lead" | "unspecified";

export interface Requirement {
  name: string;
  description: string;
  kind: Kind;
  weight: number;
  must_have: boolean;
  search_query: string;
}

export interface Scorecard {
  role_title: string;
  seniority: Seniority;
  min_years: number | null;
  max_years: number | null;
  summary: string;
  requirements: Requirement[];
}

export interface MustCheck {
  name: string;
  weight: number;
  probability: number | null;
  met: boolean | null;
}

export interface ScoredCandidate {
  candidate_id: string;
  full_name: string;
  city: string | null;
  title: string;
  rank: number;
  dense_rank: number;
  score: number;
  must_coverage: number | null;
  must_checks: MustCheck[];
  jev_fit: number | null;
  years: number | null;
  years_source: string;
  experience_match: number;
  experience_note: string;
  evidence: Evidence[];
}

export interface Ranking {
  query: string;
  candidates: ScoredCandidate[];
  no_strong_match: boolean;
  jev_calls: number;
  jev_failures: number;
  jev_input_tokens: number;
  jev_cost_usd: number;
  elapsed_ms: number;
}

export interface JobCandidate {
  candidate_id: string;
  full_name: string;
  title: string;
  city: string | null;
  stage: string;
  rank: number | null;
  dense_rank: number | null;
  score: number | null;
  jev_fit: number | null;
  must_coverage: number | null;
  years: number | null;
  experience_note: string;
  missing: string[];
}

export interface JobSummary {
  id: string;
  title: string;
  status: string;
  created_at: string;
  candidates: number;
  cost_usd: number;
}

export interface JobDetail {
  id: string;
  title: string;
  status: string;
  description: string;
  scorecard: Scorecard | null;
  search_query: string | null;
  cost_usd: number;
  created_at: string;
  no_strong_match: boolean;
  warnings: string[];
  candidates: JobCandidate[];
}

export interface SearchResponse {
  search_id: string;
  search: Ranking;
}

export type RequirementStatus = "scored" | "needs_review" | "no_evidence";
export type RunStatus = "running" | "awaiting_approval" | "approved" | "failed";

export interface Passage {
  chunk_id: string;
  section: string;
  text: string;
}

export interface RequirementResult {
  name: string;
  weight: number;
  must_have: boolean;
  status: RequirementStatus;
  reason: string;
  score: number | null;
  sufficient: number | null;
  confidence: number | null;
  cited_chunk_ids: string[];
  passages: Passage[];
  review?: "improved" | "unchanged";
  review_query?: string;
  review_why?: string;
}

export interface BoardRow {
  candidate_id: string;
  full_name: string;
  title: string;
  rank: number;
  years: number | null;
  experience_note: string;
  requirement_score: number;
  experience_match: number;
  final: number;
  missing_must_haves: string[];
  needs_review: string[];
  strengths: string[];
  requirements: RequirementResult[];
}

export interface ScreeningRun {
  id: string;
  job_id: string;
  status: RunStatus;
  candidate_ids: string[];
  created_at: string;
  updated_at: string;
  problems: string[];
  decision: { approved: string[]; rejected: string[]; note: string } | null;
  error: string | null;
  board: BoardRow[];
}

export interface ScreeningSummary {
  id: string;
  status: RunStatus;
  created_at: string;
  candidates: number;
}

function describe(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg ?? ""}`)
      .join("; ");
  }
  return null;
}

const TOKEN_KEY = "talentforge.token";
export const AUTH_EVENT = "talentforge:auth";
export const getToken = () => sessionStorage.getItem(TOKEN_KEY);
export const setToken = (token: string | null) =>
  token ? sessionStorage.setItem(TOKEN_KEY, token) : sessionStorage.removeItem(TOKEN_KEY);

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getToken();
  const headers = new Headers(init?.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(path, { ...init, headers });
  if (response.status === 401 && token) {
    // the token we sent is no longer accepted (expired, signed out, or the password changed)
    setToken(null);
    window.dispatchEvent(new Event(AUTH_EVENT));
  }
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      message = describe(body.detail) ?? message;
    } catch {
      // the body was not JSON; keep the status line
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const getHealth = () => request<Health>("/api/health");

export interface ActivityEvent {
  seq: number;
  at: number;
  stage: string;
  node: string;
  text: string;
  kind: "step" | "wait" | "done" | "error";
}
export const getActivity = (jobId: string, since = 0) =>
  request<{ events: ActivityEvent[]; latest: number }>(`/api/jobs/${jobId}/activity?since=${since}`);
export type Role = "viewer" | "recruiter" | "admin";
export interface Me {
  user: string;
  role: Role;
}
export const checkAuth = () => request<Me & { ok: boolean }>("/api/auth/check");
export const login = (username: string, password: string) =>
  request<Me & { token: string; expires_at: number }>("/api/auth/login", json("POST", { username, password }));
export const logout = () => request<{ ok: boolean }>("/api/auth/logout", json("POST", {}));

export interface AuditRow {
  at: string;
  user: string;
  role: string;
  action: string;
  outcome: "allow" | "deny";
  reason: string | null;
  job_id: string | null;
  target: string | null;
}
export interface AuditSummary {
  hours: number;
  events: number;
  denied: number;
  denial_rate: number;
  sign_ins: number;
  failed_sign_ins: number;
  denied_by_reason: Record<string, number>;
  by_action: Record<string, number>;
  by_user: Record<string, number>;
  screening_candidates_approved: number;
  screening_candidates_rejected: number;
  approval_rejection_rate: number;
  recent: AuditRow[];
}
export const getAuditSummary = (hours: number) => request<AuditSummary>(`/api/audit/summary?hours=${hours}`);
export const listJobs = () => request<JobSummary[]>("/api/jobs");
export const getJob = (id: string) => request<JobDetail>(`/api/jobs/${id}`);
export const createJob = (description: string, title?: string) =>
  request<JobDetail>("/api/jobs", json("POST", { description, title: title || null }));
export const searchJob = (id: string, scorecard: Scorecard, limit: number) =>
  request<SearchResponse>(`/api/jobs/${id}/search`, json("POST", { scorecard, limit }));
export const saveJob = (id: string, scorecard: Scorecard, searchId: string | null) =>
  request<JobDetail>(`/api/jobs/${id}/save`, json("POST", { scorecard, search_id: searchId }));
export type QuestionKind = "gap" | "verify" | "strength" | "experience";

export interface InterviewQuestion {
  requirement: string;
  kind: QuestionKind;
  question: string;
  why: string;
  listen_for: string;
  cited_chunk_ids: string[];
}

export interface InterviewPlan {
  summary: string;
  questions: InterviewQuestion[];
}

export interface InterviewPlanOut {
  id: string;
  run_id: string;
  candidate_id: string;
  full_name: string;
  model: string;
  edited: boolean;
  created_at: string;
  updated_at: string;
  plan: InterviewPlan;
  problems: string[];
  dropped: { question: string; reason: string }[];
  tool_calls: { tool: string; topic: string }[];
}

export const listInterviews = (runId: string) => request<InterviewPlanOut[]>(`/api/screenings/${runId}/interviews`);
export const createInterview = (runId: string, candidateId: string) =>
  request<InterviewPlanOut>(`/api/screenings/${runId}/interviews`, json("POST", { candidate_id: candidateId }));
export const saveInterview = (planId: string, plan: InterviewPlan) =>
  request<InterviewPlanOut>(`/api/interviews/${planId}`, json("PUT", plan));

export const listScreenings = (jobId: string) => request<ScreeningSummary[]>(`/api/jobs/${jobId}/screenings`);
export const getScreening = (runId: string) => request<ScreeningRun>(`/api/screenings/${runId}`);
export const startScreening = (jobId: string, candidateIds: string[]) =>
  request<ScreeningRun>(`/api/jobs/${jobId}/screenings`, json("POST", { candidate_ids: candidateIds }));
export const decideScreening = (runId: string, approved: string[], rejected: string[], note: string) =>
  request<ScreeningRun>(`/api/screenings/${runId}/decision`, json("POST", { approved, rejected, note }));
export const resumeScreening = (runId: string) =>
  request<ScreeningRun>(`/api/screenings/${runId}/resume`, json("POST", {}));

export type OutreachStatus = "running" | "awaiting_approval" | "done" | "failed";

export interface InviteDraft {
  candidate_id: string;
  full_name: string;
  email: string | null;
  subject: string;
  message: string;
  footer: string;
  slot: string;
  source: string;
  flags: string[];
  fixed: string[];
  tone: number | null;
}

export interface SendResult {
  candidate_id: string;
  status: "sent" | "dry_run" | "skipped" | "unconfirmed" | "failed" | "denied";
  reference?: string;
  reason?: string;
}

export interface OutreachRun {
  id: string;
  job_id: string;
  screening_run_id: string;
  status: OutreachStatus;
  minutes: number;
  candidate_ids: string[];
  created_at: string;
  updated_at: string;
  error: string | null;
  free_slots: string[];
  drafts: InviteDraft[];
  decision: {
    send: { candidate_id: string }[];
    blocked: { candidate_id: string; reasons: string[] }[];
    skipped: string[];
    note: string;
  } | null;
  results: SendResult[];
  dry_run: boolean;
}

export interface InviteEdit {
  candidate_id: string;
  subject: string;
  message: string;
  slot: string;
}

export const listOutreach = (screeningId: string) => request<OutreachRun[]>(`/api/screenings/${screeningId}/outreach`);
export const startOutreach = (screeningId: string, candidateIds: string[], minutes: number) =>
  request<OutreachRun>(`/api/screenings/${screeningId}/outreach`, json("POST", { candidate_ids: candidateIds, minutes }));
export const decideOutreach = (runId: string, send: InviteEdit[], note: string) =>
  request<OutreachRun>(`/api/outreach/${runId}/decision`, json("POST", { send, note }));
export const resumeOutreach = (runId: string) => request<OutreachRun>(`/api/outreach/${runId}/resume`, json("POST", {}));
