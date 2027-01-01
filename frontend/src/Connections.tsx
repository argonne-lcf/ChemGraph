import { useEffect, useState } from "react";
import {
  api,
  message,
  post,
  send,
  type Connection,
  type ConnectionList,
} from "./api";

interface Flow {
  url: string;
  code: string | null;
}
const FIELD: Record<string, string> = {
  api_key: "API key",
  argo: "Argonne username",
  endpoint: "Server address",
  none: "Server address",
};

function Item({
  item,
  onList,
}: {
  item: Connection;
  onList: (list: ConnectionList) => void;
}) {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState("");
  const [flow, setFlow] = useState<Flow | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const base = `/connections/${encodeURIComponent(item.id)}`;
  const signIn = item.kind === "globus" || item.kind === "codex";
  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try {
      await work();
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy(false);
    }
  };
  const refresh = async () => onList(await api<ConnectionList>("/connections"));
  const save = (text: string) =>
    run(async () => {
      onList(await api<ConnectionList>(base, send("PUT", { value: text })));
      setValue("");
      setOpen(false);
    });
  const start = () =>
    run(async () => {
      setOpen(true);
      setFlow(await api<Flow>(`${base}/sign-in`, { method: "POST" }));
    });
  const finish = (code: string) =>
    api<{ done: boolean }>(`${base}/sign-in/finish`, post({ code }));

  // A device code is approved on the provider's page, so watch for it.
  useEffect(() => {
    if (!flow?.code) return;
    let stopped = false;
    const timer = window.setInterval(() => {
      finish("")
        .then(async ({ done }) => {
          if (!done || stopped) return;
          setFlow(null);
          setOpen(false);
          await refresh();
        })
        .catch((problem) => {
          if (stopped) return;
          setError(message(problem));
          setFlow(null);
        });
    }, 2500);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [flow]);

  const needsName = item.id === "alcf-jobs";
  const action =
    item.kind === "terminal"
      ? null
      : signIn
        ? item.state === "ready"
          ? needsName
            ? "Change"
            : null
          : "Sign in"
        : item.kind === "ssh"
          ? null
          : item.state === "ready" && (item.removable || item.value)
            ? "Change"
            : item.kind === "api_key"
              ? "Add key"
              : "Set up";
  const signedOut = signIn && item.state !== "ready";
  const nameOnly = needsName && /username/i.test(item.detail);
  return (
    <li className={open ? "connection open" : "connection"}>
      <div className="connection-row">
        <div>
          <strong>{item.name}</strong>
          <div className={`detail ${item.state}`}>
            {item.kind === "ssh"
              ? `${item.value}. ${item.detail}`
              : item.detail}
          </div>
        </div>
        <div className="buttons">
          {action && !open && (
            <button
              type="button"
              disabled={busy}
              className={item.state === "action" ? "primary" : ""}
              aria-label={`${action}, ${item.name}`}
              onClick={() => (signedOut && !nameOnly ? start() : setOpen(true))}
            >
              {action === "Sign in" && nameOnly ? "Finish" : action}
            </button>
          )}
          {open && (
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                setFlow(null);
                setError("");
              }}
            >
              Close
            </button>
          )}
          {item.removable && !open && (
            <button
              type="button"
              disabled={busy}
              aria-label={`${signIn ? "Sign out" : "Remove"}, ${item.name}`}
              onClick={() =>
                run(async () =>
                  onList(await api<ConnectionList>(base, { method: "DELETE" })),
                )
              }
            >
              {signIn ? "Sign out" : "Remove"}
            </button>
          )}
        </div>
      </div>
      {open && flow && (
        <ol className="flow">
          <li>
            {flow.code ? (
              <>
                Enter this code on the sign-in page:{" "}
                <strong className="code">{flow.code}</strong>
              </>
            ) : (
              "Sign in on the Globus page."
            )}
            <a
              className="button"
              href={flow.url}
              target="_blank"
              rel="noreferrer noopener"
            >
              Open the sign-in page
            </a>
          </li>
          {flow.code ? (
            <li role="status">Waiting for you to finish there…</li>
          ) : (
            <li>
              <form
                onSubmit={(event) => {
                  event.preventDefault();
                  run(async () => {
                    await finish(value.trim());
                    setValue("");
                    setFlow(null);
                    setOpen(false);
                    await refresh();
                  });
                }}
              >
                <label>
                  Paste the code it gives you
                  <input
                    value={value}
                    autoComplete="off"
                    spellCheck={false}
                    onChange={(event) => setValue(event.target.value)}
                  />
                </label>
                <button
                  type="submit"
                  className="primary"
                  disabled={busy || !value.trim()}
                >
                  Finish sign-in
                </button>
              </form>
            </li>
          )}
        </ol>
      )}
      {open && !flow && (!signIn || needsName) && (
        <form
          className="flow"
          onSubmit={(event) => {
            event.preventDefault();
            save(value.trim());
          }}
        >
          <label>
            {needsName ? "ALCF username" : FIELD[item.kind] || "Value"}
            <input
              type={item.kind === "api_key" ? "password" : "text"}
              value={value}
              autoFocus
              autoComplete="off"
              spellCheck={false}
              placeholder={item.value || ""}
              onChange={(event) => setValue(event.target.value)}
            />
          </label>
          <button
            type="submit"
            className="primary"
            disabled={busy || !value.trim()}
          >
            Save
          </button>
          {item.help && <p className="quiet">{item.help}</p>}
        </form>
      )}
      {error && (
        <p className="problem" role="alert">
          {error}
        </p>
      )}
    </li>
  );
}

function AddMachine({ onList }: { onList: (list: ConnectionList) => void }) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!open)
    return (
      <button type="button" onClick={() => setOpen(true)}>
        Add a cluster over SSH
      </button>
    );
  return (
    <form
      className="flow card"
      onSubmit={async (event) => {
        event.preventDefault();
        const data = Object.fromEntries(new FormData(event.currentTarget));
        setBusy(true);
        setError("");
        try {
          onList(await api<ConnectionList>("/machines", post(data)));
          setOpen(false);
        } catch (problem) {
          setError(message(problem));
        } finally {
          setBusy(false);
        }
      }}
    >
      <label>
        Name
        <input name="name" required maxLength={60} placeholder="Improv" />
      </label>
      <label>
        SSH host
        <input
          name="host"
          required
          placeholder="you@improv.lcrc.anl.gov"
          autoComplete="off"
          spellCheck={false}
        />
      </label>
      <label>
        Scheduler
        <select name="scheduler">
          <option value="pbs">PBS</option>
          <option value="slurm">Slurm</option>
        </select>
      </label>
      <p className="quiet">
        ChemGraph uses the keys and settings your terminal already uses. A login
        that asks for a password or one-time code needs an open shared
        connection first.
      </p>
      {error && (
        <p className="problem" role="alert">
          {error}
        </p>
      )}
      <div className="buttons">
        <button type="submit" className="primary" disabled={busy}>
          {busy ? "Connecting…" : "Add cluster"}
        </button>
        <button type="button" onClick={() => setOpen(false)}>
          Close
        </button>
      </div>
    </form>
  );
}

export default function Connections({
  list,
  onList,
}: {
  list: ConnectionList | null;
  onList: (list: ConnectionList) => void;
}) {
  if (!list)
    return (
      <main className="screen">
        <p className="quiet">Loading your connections…</p>
      </main>
    );
  const items = (group: Connection["group"]) =>
    list.items
      .filter((item) => item.group === group)
      .map((item) => <Item key={item.id} item={item} onList={onList} />);
  return (
    <main className="screen">
      <header className="intro">
        <h1>Connections</h1>
        <p>
          Sign in once and every conversation can use it. API keys are kept in{" "}
          {list.stored_in}.
        </p>
      </header>
      <div className="columns">
        <section aria-labelledby="models">
          <h2 id="models">Models</h2>
          <ul className="connections">{items("models")}</ul>
        </section>
        <section aria-labelledby="computing">
          <h2 id="computing">Computing</h2>
          <ul className="connections">{items("computing")}</ul>
          <AddMachine onList={onList} />
        </section>
      </div>
    </main>
  );
}
