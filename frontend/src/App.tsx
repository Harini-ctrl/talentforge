import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import {
  AUTH_EVENT,
  checkAuth,
  createJob,
  getHealth,
  getToken,
  listJobs,
  login,
  logout,
  setToken,
  type Health,
  type JobSummary,
  type Me,
} from "./api";
import { AuditPage } from "./Audit";
import { CandidatesPage, SaveBar } from "./Candidates";
import { InterviewsPage } from "./InterviewsPage";
import { OutreachPage } from "./Outreach";
import { ScorecardEditor } from "./Scorecard";
import { ScreeningPage, useLatestRun } from "./Screening";
import { PageHead, StepNav, Stepper, errorText, isStep, money, type StepKey } from "./steps";
import { useWorkspace } from "./workspace";

const SAMPLE_JD = `Senior Backend Engineer - Payments Platform (Bengaluru)
We are looking for a Senior Backend Engineer with 7+ years of experience to design and scale the APIs
behind our payments platform.
Requirements:
- Strong Python (FastAPI or Django) or Java (Spring Boot)
- Deep experience with PostgreSQL, query tuning and data modelling
- Built and operated REST APIs and microservices in production
- Experience with Redis caching and Kafka or another message queue
Nice to have: Docker, Kubernetes, mentoring junior engineers.`;
const LEAVE_WARNING = "This job has unsaved changes. Leave without saving?";
const SESSION_ENDED = "Your session ended. Please sign in again.";
const ROLE_TEXT: Record<Me["role"], string> = {
  viewer: "Can look at everything, but not create, run or approve",
  recruiter: "Runs searches, screenings and outreach, and approves them",
  admin: "Everything a recruiter can do, plus the audit log",
};

type Route = { kind: "new" } | { kind: "audit" } | { kind: "job"; id: string; step: StepKey };

function parseRoute(hash: string): Route {
  const [, kind, id, step] = hash.replace(/^#/, "").split("/");
  if (kind === "job" && id) return { kind: "job", id, step: step && isStep(step) ? step : "job" };
  if (kind === "audit") return { kind: "audit" };
  return { kind: "new" };
}

const jobHash = (id: string, step: StepKey) => `#/job/${id}/${step}`;

function NewJob({ onCreated }: { onCreated: (id: string) => void }) {
  const [description, setDescription] = useState(SAMPLE_JD);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      onCreated((await createJob(description.trim())).id);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page">
      <PageHead title="New job">Paste a job description. The JD Analyst turns it into a scorecard you can edit.</PageHead>
      <section className="panel">
        <label htmlFor="jd">Job description</label>
        <textarea id="jd" rows={14} value={description} onChange={(e) => setDescription(e.target.value)} />
        <div className="actions spaced">
          <span className="muted">{description.trim().length} characters</span>
          <button className="primary" disabled={busy || description.trim().length < 30} onClick={submit}>
            {busy ? "Reading the job description\u2026" : "Create job"}
          </button>
        </div>
      </section>
      {error && <div className="error">{error}</div>}
    </div>
  );
}

function SignIn({ onDone, notice, health }: { onDone: (me: Me) => void; notice: string | null; health: Health | null }) {
  const [useToken, setUseToken] = useState(false);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [token, setTokenText] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ready = useToken ? token.trim() !== "" : username.trim() !== "" && password !== "";

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!ready || busy) return;
    setBusy(true);
    setError(null);
    try {
      if (useToken) {
        setToken(token.trim());
        const r = await checkAuth();
        onDone({ user: r.user, role: r.role });
      } else {
        const r = await login(username.trim(), password);
        setToken(r.token);
        onDone({ user: r.user, role: r.role });
      }
    } catch (err) {
      setToken(null);
      setPassword("");
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login">
      <section className="login-brand">
        <h1>TalentForge</h1>
        <p className="login-tagline">Your AI hiring co-pilot, from job description to interview invite.</p>
        <ul className="login-points">
          <li>
            <strong>Scorecard in seconds</strong>
            <span>The JD Analyst turns a job description into must-haves and nice-to-haves.</span>
          </li>
          <li>
            <strong>Evidence, not guesses</strong>
            <span>Every screening score points to the lines in the resume that prove it.</span>
          </li>
          <li>
            <strong>You stay in charge</strong>
            <span>Nothing is shortlisted or emailed until a recruiter approves it.</span>
          </li>
          <li>
            <strong>Safe by design</strong>
            <span>Roles, an audit log of every action, and a spend cap per job.</span>
          </li>
        </ul>
        <p className="login-status">
          <span className={`dot ${health ? "on" : ""}`} />
          {health ? `Connected \u00B7 ${health.candidates ?? "?"} candidates indexed` : "Connecting to the server\u2026"}
        </p>
      </section>
      <section className="login-form-side">
        <form className="login-card" onSubmit={submit}>
          <h2>Welcome back</h2>
          <p className="muted">{useToken ? "Sign in with an API token." : "Sign in with your username and password."}</p>
          {notice && <div className="banner dry">{notice}</div>}
          {useToken ? (
            <div className="field">
              <label htmlFor="token">API token</label>
              <input
                id="token"
                type="password"
                autoComplete="off"
                value={token}
                onChange={(e) => setTokenText(e.target.value)}
              />
            </div>
          ) : (
            <>
              <div className="field">
                <label htmlFor="username">Username</label>
                <input
                  id="username"
                  autoComplete="username"
                  autoCapitalize="none"
                  spellCheck={false}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="password">Password</label>
                <div className="password">
                  <input
                    id="password"
                    type={show ? "text" : "password"}
                    autoComplete="current-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                  <button type="button" className="link" onClick={() => setShow(!show)} aria-label={show ? "Hide password" : "Show password"}>
                    {show ? "Hide" : "Show"}
                  </button>
                </div>
              </div>
            </>
          )}
          {error && <div className="error">{error}</div>}
          <button className="primary" type="submit" disabled={busy || !ready}>
            {busy ? "Signing in\u2026" : "Sign in"}
          </button>
          <button
            type="button"
            className="link"
            onClick={() => {
              setUseToken(!useToken);
              setError(null);
            }}
          >
            {useToken ? "Use username and password" : "Use an API token instead"}
          </button>
        </form>
      </section>
    </div>
  );
}

function JobWorkspace({
  jobId,
  step,
  go,
  onChanged,
  onUnsavedChange,
}: {
  jobId: string;
  step: StepKey;
  go: (s: StepKey) => void;
  onChanged: () => void;
  onUnsavedChange: (u: boolean) => void;
}) {
  const ws = useWorkspace(jobId, onChanged, onUnsavedChange);
  const { run, setRun, error: runError } = useLatestRun(jobId);
  const [plans, setPlans] = useState(0);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [step]);

  const { job, draft } = ws;
  if (!job || !draft) {
    return ws.error ? <div className="error">{ws.error}</div> : <p className="muted">{"Loading\u2026"}</p>;
  }

  const approved = run?.status === "approved" && (run.decision?.approved.length ?? 0) > 0;
  const done: Record<StepKey, boolean> = {
    job: true,
    scorecard: true,
    candidates: job.candidates.length > 0,
    screening: !!approved,
    interviews: plans > 0,
    outreach: false,
  };
  let canNext = true;
  let nextReason = "";
  if (step === "candidates") {
    canNext = job.candidates.length > 0 && !ws.unsaved;
    nextReason = ws.unsaved ? "Save first" : "Find and save candidates first";
  } else if (step === "screening" || step === "interviews") {
    canNext = !!approved;
    nextReason = "Approve a shortlist first";
  }

  return (
    <div className="page">
      <Stepper step={step} done={done} onGo={go} />
      <div className="page-body">
        {step === "job" && (
          <>
            <PageHead title={job.title}>
              Created {new Date(job.created_at).toLocaleString()} {"\u00B7"} model cost so far {money(job.cost_usd)}
            </PageHead>
            {job.warnings.length > 0 && (
              <div className="warning">
                <strong>Check before searching</strong>
                <ul>
                  {job.warnings.map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              </div>
            )}
            <pre className="panel jd">{job.description}</pre>
          </>
        )}
        {step === "scorecard" && (
          <>
            <PageHead title="Scorecard">What the role needs. Edit anything, then save. Must-haves are checked on every resume.</PageHead>
            <ScorecardEditor card={draft} onChange={ws.setDraft} />
            <SaveBar ws={ws} />
          </>
        )}
        {step === "candidates" && (
          <>
            <PageHead title="Candidates">Searches are not saved until you click Save, so you can search as often as you like.</PageHead>
            <CandidatesPage ws={ws} />
          </>
        )}
        {step === "screening" && (
          <>
            <PageHead title="Screening">The screener finds proof in each resume for every requirement, then waits for your approval.</PageHead>
            {runError && <div className="error">{runError}</div>}
            <ScreeningPage job={job} unsaved={ws.unsaved} run={run} setRun={setRun} onStagesChanged={ws.reload} />
          </>
        )}
        {step === "interviews" && (
          <>
            <PageHead title="Interviews">Questions aimed at each approved candidate's gaps. You can edit them.</PageHead>
            <InterviewsPage run={run} onPlans={setPlans} />
          </>
        )}
        {step === "outreach" && (
          <>
            <PageHead title="Outreach">Invite approved candidates by email, with a calendar invite. You approve every send.</PageHead>
            <OutreachPage run={run} />
          </>
        )}
        {ws.error && step !== "job" && <div className="error">{ws.error}</div>}
      </div>
      <StepNav step={step} canNext={canNext} nextReason={nextReason} onGo={go} />
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));
  const [me, setMe] = useState<Me | null>(null);
  const [checking, setChecking] = useState(() => getToken() !== null);
  const [notice, setNotice] = useState<string | null>(null);
  const meRef = useRef<Me | null>(null);
  const unsavedRef = useRef(false);
  const routeRef = useRef(route);
  const hashRef = useRef(window.location.hash);

  const refreshJobs = useCallback(() => {
    listJobs()
      .then(setJobs)
      .catch(() => setJobs([]));
  }, []);
  const setUnsaved = useCallback((u: boolean) => {
    unsavedRef.current = u;
  }, []);

  useEffect(() => {
    meRef.current = me;
  }, [me]);

  useEffect(() => {
    getHealth().then(setHealth).catch((e) => setHealthError(errorText(e)));
    if (getToken()) {
      checkAuth()
        .then((r) => setMe({ user: r.user, role: r.role }))
        .catch(() => {
          if (!getToken()) setNotice(SESSION_ENDED); // the saved session was refused
        })
        .finally(() => setChecking(false));
    }
    const signedOut = () => {
      if (meRef.current) setNotice(SESSION_ENDED);
      setMe(null);
    };
    window.addEventListener(AUTH_EVENT, signedOut);
    return () => window.removeEventListener(AUTH_EVENT, signedOut);
  }, []);

  useEffect(() => {
    if (me) refreshJobs();
    else setJobs([]);
  }, [me, refreshJobs]);

  // The address bar is the source of truth, so the browser's back and forward buttons work.
  useEffect(() => {
    const onHash = () => {
      const next = parseRoute(window.location.hash);
      const prev = routeRef.current;
      const leavingJob = prev.kind === "job" && (next.kind !== "job" || next.id !== prev.id);
      if (leavingJob && unsavedRef.current && !window.confirm(LEAVE_WARNING)) {
        window.location.hash = hashRef.current; // stay where we were
        return;
      }
      if (leavingJob) unsavedRef.current = false;
      routeRef.current = next;
      hashRef.current = window.location.hash;
      setRoute(next);
    };
    window.addEventListener("hashchange", onHash);
    const warn = (e: BeforeUnloadEvent) => {
      if (!unsavedRef.current) return;
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("beforeunload", warn);
    };
  }, []);

  const goTo = (hash: string) => {
    window.location.hash = hash;
  };
  const selectedId = route.kind === "job" ? route.id : null;
  const signOut = () => {
    logout()
      .catch(() => undefined) // signed out here either way
      .finally(() => {
        setToken(null);
        setNotice(null);
        setMe(null);
      });
  };

  if (checking) return <p className="loading-screen muted">{"Checking sign-in\u2026"}</p>;
  if (!me) {
    return (
      <SignIn
        health={health}
        notice={notice}
        onDone={(m) => {
          setNotice(null);
          setMe(m);
        }}
      />
    );
  }

  return (
    <div className="layout">
      <aside>
        <h1>TalentForge</h1>
        <p className="muted small">
          {health
            ? `${health.candidates ?? "?"} candidates \u00B7 ${health.chunks} passages`
            : healthError
              ? `Backend not reachable: ${healthError}`
              : "Connecting\u2026"}
        </p>
        <button className={`job-item ${route.kind === "new" ? "active" : ""}`} onClick={() => goTo("#/new")}>
          + New job
        </button>
        {jobs.map((j) => (
          <button key={j.id} className={`job-item ${selectedId === j.id ? "active" : ""}`} onClick={() => goTo(jobHash(j.id, "job"))}>
            <strong>{j.title}</strong>
            <span className="muted small">
              {j.candidates} saved candidates {"\u00B7"} {money(j.cost_usd)}
            </span>
          </button>
        ))}
        <div className="aside-foot">
          {me.role === "admin" && (
            <button className={`nav-item ${route.kind === "audit" ? "active" : ""}`} onClick={() => goTo("#/audit")}>
              Audit log
              <span className="muted small">Who did what, and what was denied</span>
            </button>
          )}
          <div className="me" title={ROLE_TEXT[me.role]}>
            <span className="avatar">{me.user.charAt(0).toUpperCase()}</span>
            <span className="me-text">
              <strong>{me.user}</strong>
              <span className={`role-badge ${me.role}`}>{me.role}</span>
            </span>
            <button className="link" onClick={signOut}>
              Sign out
            </button>
          </div>
        </div>
      </aside>
      <main>
        {me.role === "viewer" && (
          <div className="readonly">
            <strong>Read-only access.</strong> You are signed in as a viewer: you can look at every job, but creating, running and
            approving are for recruiters.
          </div>
        )}
        {route.kind === "audit" ? (
          <AuditPage />
        ) : route.kind === "new" ? (
          <NewJob
            onCreated={(id) => {
              refreshJobs();
              goTo(jobHash(id, "scorecard"));
            }}
          />
        ) : (
          <JobWorkspace
            key={route.id}
            jobId={route.id}
            step={route.step}
            go={(s) => goTo(jobHash(route.id, s))}
            onChanged={refreshJobs}
            onUnsavedChange={setUnsaved}
          />
        )}
      </main>
    </div>
  );
}
