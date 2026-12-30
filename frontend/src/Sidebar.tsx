import { useEffect, useRef, useState } from "react";
import type { Session } from "./api";
import icon from "./assets/icon.png";

export type Screen = "chat" | "jobs" | "connections";

const DAY = 86400000;
export function group(session: Session, now = new Date()) {
  const date = new Date(session.updated || session.created || now);
  const midnight = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const age = midnight.getTime() - date.getTime();
  if (age <= 0) return "Today";
  if (age <= DAY) return "Yesterday";
  if (age <= 7 * DAY) return "Last 7 days";
  if (age <= 30 * DAY) return "Last 30 days";
  return date.toLocaleDateString(undefined, { month: "long", year: "numeric" });
}
const ACTIVITY: Record<string, string> = {
  queued: "Queued",
  running: "Working",
  cancelling: "Stopping",
  waiting_for_input: "Needs your answer",
};

export default function Sidebar({
  sessions,
  selected,
  screen,
  local,
  disabled,
  notes,
  user,
  open,
  onClose,
  onScreen,
  onSelect,
  onRename,
  onDelete,
}: {
  sessions: Session[];
  selected: string | null;
  screen: Screen;
  local: boolean;
  disabled: boolean;
  notes: { jobs: string; connections: string };
  user: string;
  open: boolean;
  onClose: () => void;
  onScreen: (screen: Screen) => void;
  onSelect: (id: string | null) => void;
  onRename: (session: Session, title: string) => void;
  onDelete: (session: Session) => void;
}) {
  const [find, setFind] = useState("");
  const [menu, setMenu] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!menu) return;
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent && event.key !== "Escape") return;
      if (
        event instanceof PointerEvent &&
        (event.target as Element).closest?.(".session-menu, .more")
      )
        return;
      setMenu(null);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [menu]);
  const words = find.toLowerCase().split(/\s+/).filter(Boolean);
  const found = sessions.filter((session) => {
    const date = new Date(session.updated || session.created || 0);
    const text =
      `${session.title} ${session.model} ${date.toLocaleDateString(undefined, { dateStyle: "long" })}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
  let heading = "";
  return (
    <nav
      ref={nav}
      aria-label="Main"
      className={`sidebar ${open ? "open" : ""}`}
    >
      <div className="brand">
        <img src={icon} alt="" />
        <span>ChemGraph</span>
        <button
          type="button"
          className="narrow-only"
          aria-label="Close conversations"
          onClick={onClose}
        >
          Close
        </button>
      </div>
      <button
        type="button"
        className="primary"
        disabled={disabled}
        onClick={() => onSelect(null)}
      >
        New conversation
      </button>
      {local && (
        <div className="screens">
          {(
            [
              ["chat", "Conversations", ""],
              ["jobs", "Jobs", notes.jobs],
              ["connections", "Connections", notes.connections],
            ] as [Screen, string, string][]
          ).map(([id, label, note]) => (
            <button
              key={id}
              type="button"
              aria-current={screen === id ? "page" : undefined}
              onClick={() => onScreen(id)}
            >
              <span>{label}</span>
              {note && (
                <span className={id === "connections" ? "warn" : "count"}>
                  {note}
                </span>
              )}
            </button>
          ))}
        </div>
      )}
      <label className="find">
        Find a conversation
        <input
          type="search"
          placeholder="Title, model or date"
          value={find}
          onChange={(event) => setFind(event.target.value)}
        />
      </label>
      <div className="sessions">
        {found.map((session) => {
          const label = group(session);
          const first = label !== heading;
          heading = label;
          const note =
            ACTIVITY[session.status || ""] ||
            (session.shared ? "From the command line" : "");
          return (
            <div key={session.id}>
              {first && <h2>{label}</h2>}
              {renaming === session.id ? (
                <form
                  onSubmit={(event) => {
                    event.preventDefault();
                    const title = String(
                      new FormData(event.currentTarget).get("title"),
                    ).trim();
                    if (title && title !== session.title)
                      onRename(session, title);
                    setRenaming(null);
                  }}
                >
                  <input
                    name="title"
                    aria-label="Conversation title"
                    defaultValue={session.title}
                    maxLength={200}
                    autoFocus
                    onBlur={(event) =>
                      event.currentTarget.form?.requestSubmit()
                    }
                    onKeyDown={(event) => {
                      if (event.key === "Escape") {
                        event.currentTarget.value = session.title;
                        setRenaming(null);
                      }
                    }}
                  />
                </form>
              ) : (
                <div
                  className="session"
                  data-current={screen === "chat" && session.id === selected}
                >
                  <button
                    type="button"
                    disabled={disabled}
                    aria-current={
                      screen === "chat" && session.id === selected
                        ? "true"
                        : undefined
                    }
                    onClick={() => onSelect(session.id)}
                  >
                    <span>{session.title}</span>
                    {note && (
                      <small
                        className={
                          session.status === "waiting_for_input" ? "warn" : ""
                        }
                      >
                        {note}
                      </small>
                    )}
                  </button>
                  <button
                    type="button"
                    className="more"
                    aria-label={`Options for ${session.title}`}
                    aria-expanded={menu === session.id}
                    onClick={() =>
                      setMenu(menu === session.id ? null : session.id)
                    }
                  >
                    ⋯
                  </button>
                  {menu === session.id && (
                    <div className="session-menu">
                      <button
                        type="button"
                        onClick={() => {
                          setMenu(null);
                          setRenaming(session.id);
                        }}
                      >
                        Rename
                      </button>
                      <button
                        type="button"
                        className="danger"
                        onClick={() => {
                          setMenu(null);
                          if (
                            window.confirm(
                              `Delete “${session.title}” and its files? This can't be undone.`,
                            )
                          )
                            onDelete(session);
                        }}
                      >
                        Delete
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
        {!found.length && (
          <p className="quiet">
            {find
              ? "No conversations match."
              : "Your conversations will appear here."}
          </p>
        )}
      </div>
      <div className="user">{user}</div>
    </nav>
  );
}
