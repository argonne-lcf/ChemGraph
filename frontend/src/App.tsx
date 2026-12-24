import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  apiEmpty,
  message,
  send,
  terminal,
  type Capabilities,
  type ConnectionList,
  type JobList,
  type ModelGroup,
  type Session,
  type SessionDetail,
} from "./api";
import Connections from "./Connections";
import Conversation from "./Conversation";
import Jobs from "./Jobs";
import Results, { type Selection } from "./Results";
import Sidebar, { type Screen } from "./Sidebar";

const address = () => new URLSearchParams(window.location.search);
const screenOf = (value: string | null): Screen =>
  value === "jobs" || value === "connections" ? value : "chat";

export default function App() {
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [models, setModels] = useState<{
    groups: ModelGroup[];
    default: string;
  }>({ groups: [], default: "" });
  const [sessions, setSessions] = useState<Session[]>([]);
  const [selected, setSelected] = useState<string | null>(() =>
    address().get("session"),
  );
  const [screen, setScreen] = useState<Screen>(() =>
    screenOf(address().get("view")),
  );
  const [detail, setDetail] = useState<SessionDetail | null>(null);
  const [jobs, setJobs] = useState<JobList | null>(null);
  const [connections, setConnections] = useState<ConnectionList | null>(null);
  const [revision, setRevision] = useState(0);
  const [locked, setLocked] = useState(false);
  const [error, setError] = useState("");
  const [sidebar, setSidebar] = useState(false);
  const [wide, setWide] = useState(false);
  const [results, setResults] = useState(() => window.innerWidth > 1100);
  const [selection, setSelection] = useState<Selection>({
    run: null,
    view: null,
  });
  const local = !!capabilities?.local;
  const changed = useCallback(() => setRevision((value) => value + 1), []);

  // Capabilities, history and models. Refreshed on focus and every 30 s.
  const [round, setRound] = useState(0);
  useEffect(() => {
    const next = () => setRound((value) => value + 1);
    const timer = window.setInterval(next, 30000);
    window.addEventListener("focus", next);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", next);
    };
  }, []);
  useEffect(() => {
    let current = true;
    api<Capabilities>("/capabilities")
      .then((caps) => {
        if (!current) return;
        setCapabilities(caps);
        if (!caps.local) return;
        const show = (problem: unknown) =>
          current && setError(message(problem));
        api<typeof models>("/models").then(setModels).catch(show);
        api<ConnectionList>("/connections").then(setConnections).catch(show);
      })
      .catch((problem) => current && setError(message(problem)));
    return () => {
      current = false;
    };
  }, [round]);
  useEffect(() => {
    let current = true;
    api<Session[]>("/sessions")
      .then((list) => current && setSessions(list))
      .catch((problem) => current && setError(message(problem)));
    return () => {
      current = false;
    };
  }, [round, revision]);

  // Jobs refresh faster while they are on screen.
  useEffect(() => {
    if (!local) return;
    let current = true;
    const load = () =>
      api<JobList>("/jobs")
        .then((list) => current && setJobs(list))
        .catch(() => {});
    void load();
    const timer = window.setInterval(load, screen === "jobs" ? 5000 : 30000);
    return () => {
      current = false;
      window.clearInterval(timer);
    };
  }, [local, screen]);

  useEffect(() => {
    const url = new URL(window.location.href);
    if (selected) url.searchParams.set("session", selected);
    else url.searchParams.delete("session");
    if (screen !== "chat") url.searchParams.set("view", screen);
    else url.searchParams.delete("view");
    window.history.replaceState(null, "", url);
  }, [selected, screen]);

  useEffect(() => {
    if (!selected) {
      setDetail(null);
      return;
    }
    const controller = new AbortController();
    api<SessionDetail>(`/sessions/${selected}`, { signal: controller.signal })
      .then(setDetail)
      .catch((problem) => {
        if (!controller.signal.aborted) setError(message(problem));
      });
    return () => controller.abort();
  }, [selected, revision, round]);

  // Show the newest results when a run finishes.
  const finished = detail?.runs.filter(
    (run) => terminal(run.status) && run.artifacts.length,
  );
  const newest = finished?.[finished.length - 1]?.id || null;
  const seen = useRef<string | null>(null);
  useEffect(() => {
    if (!newest || seen.current === newest) return;
    seen.current = newest;
    setSelection({ run: null, view: null });
  }, [newest]);

  const choose = (id: string | null) => {
    if (locked) return;
    setScreen("chat");
    setSidebar(false);
    if (id === selected) return;
    setSelected(id);
    setDetail(null);
    setError("");
    setWide(false);
    setSelection({ run: null, view: null });
  };
  const show = (next: Selection) => {
    setSelection(next);
    setResults(true);
  };
  const go = (next: Screen) => {
    setScreen(next);
    setSidebar(false);
  };
  const manage = (work: Promise<unknown>) =>
    work.catch((problem) => setError(message(problem))).then(changed);

  const running = jobs?.jobs.filter((job) => job.state === "running").length;
  const attention = connections?.items.filter(
    (item) => item.state === "action",
  ).length;
  const hasResults = !!detail?.runs.some((run) => run.artifacts.length);
  return (
    <div
      className={[
        "app",
        screen === "chat" && results && "with-results",
        wide && "wide",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <Sidebar
        sessions={sessions}
        selected={selected}
        screen={screen}
        local={local}
        disabled={locked}
        notes={{
          jobs: running ? `${running} running` : "",
          connections: attention ? `${attention} to fix` : "",
        }}
        user={capabilities?.user || ""}
        open={sidebar}
        onClose={() => setSidebar(false)}
        onScreen={go}
        onSelect={choose}
        onRename={(session, title) =>
          manage(api(`/sessions/${session.id}`, send("PATCH", { title })))
        }
        onDelete={(session) =>
          manage(
            apiEmpty(`/sessions/${session.id}`, { method: "DELETE" }).then(
              () => {
                if (session.id === selected) choose(null);
              },
            ),
          )
        }
      />
      <div className="narrow-bar">
        <button
          type="button"
          aria-label="Open conversations"
          onClick={() => setSidebar(true)}
        >
          Menu
        </button>
        <strong>ChemGraph</strong>
        {screen === "chat" ? (
          <button type="button" onClick={() => setResults(true)}>
            Results
          </button>
        ) : (
          <span />
        )}
      </div>
      {screen === "jobs" && (
        <Jobs
          list={jobs}
          onList={setJobs}
          onOpen={choose}
          onConnections={() => go("connections")}
        />
      )}
      {screen === "connections" && (
        <Connections
          list={connections}
          onList={(list) => {
            setConnections(list);
            setRound((value) => value + 1);
          }}
        />
      )}
      {/* Kept mounted so a draft survives a visit to another screen. */}
      <div className="workspace" hidden={screen !== "chat"}>
        <Conversation
          capabilities={capabilities}
          groups={models.groups}
          defaultModel={models.default}
          recent={[...new Set(sessions.map((session) => session.model))]
            .filter(Boolean)
            .slice(0, 8)}
          selected={selected}
          detail={detail}
          onCreated={(session) => {
            setSelected(session.id);
            setDetail(session);
          }}
          onChanged={changed}
          onLocked={setLocked}
          onShow={show}
          onConnections={() => go("connections")}
          error={error}
          setError={setError}
        />
        {results ? (
          <Results
            runs={detail?.runs || []}
            local={local}
            selection={selection}
            onSelect={setSelection}
            wide={wide}
            onWide={setWide}
            onClose={() => {
              setResults(false);
              setWide(false);
            }}
          />
        ) : (
          hasResults && (
            <button
              type="button"
              className="show-results"
              onClick={() => setResults(true)}
            >
              Show results
            </button>
          )
        )}
      </div>
    </div>
  );
}
