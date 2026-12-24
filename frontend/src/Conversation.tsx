import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  api,
  ApiError,
  message as problemText,
  post,
  terminal,
  type Artifact,
  type Capabilities,
  type Decision,
  type ModelGroup,
  type Run,
  type Session,
  type SessionDetail,
} from "./api";
import ModelPicker from "./ModelPicker";
import { viewsOf, type Selection } from "./Results";
import Review from "./Review";
import RichText from "./RichText";
import FinishedSteps, { StepList, stepsOf, useRunEvents } from "./Steps";

const WORKFLOWS: Record<string, string> = {
  single_agent: "Single agent",
  multi_agent: "Multi-agent",
  deep_agent: "Deep agent",
};
const workflowLabel = (value: string) =>
  WORKFLOWS[value] ||
  value.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
const ENDED: Record<string, string> = {
  failed: "This run failed.",
  interrupted: "This run was interrupted when ChemGraph stopped.",
  cancelled: "You stopped this run.",
};
const EXAMPLES = [
  "Optimize water with MACE and compute its IR spectrum",
  "What is the enthalpy of combustion of methane at 400 K?",
  "Build ethanol from its name and show me the structure",
];
type Submission = {
  sessionId: string;
  body: { query: string; attachments: string[]; request_id: string };
};

interface Props {
  capabilities: Capabilities | null;
  groups: ModelGroup[];
  defaultModel: string;
  recent: string[];
  selected: string | null;
  detail: SessionDetail | null;
  onCreated: (session: SessionDetail) => void;
  onChanged: () => void;
  onLocked: (locked: boolean) => void;
  onShow: (selection: Selection) => void;
  onConnections: () => void;
  error: string;
  setError: (error: string) => void;
}

function Chips({ files }: { files: Artifact[] }) {
  if (!files.length) return null;
  return (
    <div className="chips">
      {files.map((file) => (
        <a key={file.id} href={file.url} download>
          {file.name}
        </a>
      ))}
    </div>
  );
}

function Turn({
  run,
  onShow,
}: {
  run: Run;
  onShow: (selection: Selection) => void;
}) {
  const all = viewsOf(run.artifacts, []).filter((view) => view.kind !== "file");
  const main = all.filter(
    (view) => !["image", "table", "text"].includes(view.kind),
  );
  const vibrates = run.artifacts.some((file) =>
    /(^|\/)frequencies_.*\.csv$/.test(file.name),
  );
  // Point at the main results; plots and data files are a tab away.
  const views = main.length || vibrates ? main : all;
  // While a run works, its results appear in the panel.
  const buttons = !terminal(run.status)
    ? []
    : [
        ...(vibrates ? [{ id: "vibrations", label: "Vibrations" }] : []),
        ...views,
        ...(run.artifacts.length && !views.length && !vibrates
          ? [{ id: "files", label: "Files" }]
          : []),
      ];
  return (
    <article>
      <div className="question">
        <div>{run.query}</div>
        <Chips files={run.attachments} />
      </div>
      <div className="answer">
        <FinishedSteps run={run} />
        {run.responses.map((item, i) => (
          <div className="exchange" key={i}>
            <div className="quiet">{item.question}</div>
            <div>{item.answer}</div>
          </div>
        ))}
        {run.final_text && <RichText>{run.final_text}</RichText>}
        {run.status === "completed" && !run.final_text && (
          <p className="note">
            The agent stopped without an answer. Open the steps to see what it
            did, then ask it to continue.
          </p>
        )}
        {terminal(run.status) && run.status !== "completed" && (
          <p className={run.status === "cancelled" ? "note" : "problem"}>
            {(run.status !== "cancelled" && run.error) ||
              ENDED[run.status] ||
              "This run ended early."}
          </p>
        )}
        {!!buttons.length && (
          <div className="buttons">
            {buttons.map((view) => (
              <button
                key={view.id}
                type="button"
                className="soft"
                onClick={() => onShow({ run: run.id, view: view.id })}
              >
                {view.label}
              </button>
            ))}
          </div>
        )}
      </div>
    </article>
  );
}

export default function Conversation(props: Props) {
  const { capabilities, selected, detail, error, setError } = props;
  const local = !!capabilities?.local;
  const [model, setModel] = useState("");
  const [workflow, setWorkflow] = useState("single_agent");
  const [draft, setDraft] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [saved, setSaved] = useState<Artifact[]>([]);
  const [busy, setBusy] = useState(false);
  const [answered, setAnswered] = useState<string | null>(null);
  const [pending, setPending] = useState<Submission | null>(null);
  const [dropping, setDropping] = useState(false);
  const upload = useRef<HTMLInputElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const created = useRef<string | null>(null);
  const active = detail?.runs.find((run) => !terminal(run.status));
  const { events, connected } = useRunEvents(
    active?.id || null,
    props.onChanged,
  );
  const steps = useMemo(() => stepsOf(events, false), [events]);
  const asked =
    active?.status === "waiting_for_input" && active.question_id !== answered;
  const review = asked && active?.review?.length ? active.review : null;
  const waiting = asked && !review;
  const chosen = detail?.model || (selected ? "" : model);

  // Prefer the last working choice when the list of models changes.
  useEffect(() => {
    if (!capabilities) return;
    const usable = local
      ? props.groups.flatMap((group) => group.models)
      : capabilities.models.filter(
          (name) => capabilities.model_status?.[name]?.configured !== false,
        );
    setModel((previous) => {
      if (previous && (local || usable.includes(previous))) return previous;
      if (usable.includes(props.defaultModel)) return props.defaultModel;
      const first = props.groups.find((group) => group.models.length);
      return (local && first?.default) || usable[0] || "";
    });
  }, [capabilities, props.groups, props.defaultModel]);
  useEffect(() => {
    if (capabilities && !capabilities.workflows.includes(workflow))
      setWorkflow(capabilities.workflows[0] || "single_agent");
  }, [capabilities]);

  const status = local
    ? detail?.model_status
    : detail?.model_status || capabilities?.model_status?.[chosen];
  const unavailable = status
    ? !status.configured
    : local
      ? !chosen
      : !capabilities?.models.includes(chosen);
  const noModels =
    !!capabilities &&
    (local
      ? !!props.groups.length && !props.groups.some((group) => group.ready)
      : !capabilities.models.some(
          (name) => capabilities.model_status?.[name]?.configured !== false,
        ));

  useLayoutEffect(() => props.onLocked(busy || !!pending), [busy, pending]);
  useEffect(() => {
    // A conversation created by sending keeps what is being sent.
    if (selected && selected === created.current) return;
    created.current = null;
    setDraft("");
    setFiles([]);
    setSaved([]);
    setAnswered(null);
    follow.current = true;
  }, [selected]);
  useEffect(() => {
    const box = scroll.current;
    if (box && follow.current) box.scrollTop = box.scrollHeight;
  }, [detail, events.length, active?.status]);

  const attach = (list: Iterable<File>) => {
    const next = [...files, ...list];
    if (next.length + saved.length > 10)
      setError("Attach up to 10 files per message.");
    else setFiles(next);
  };
  const canAttach =
    !busy && !active && !pending && !unavailable && !!capabilities;

  async function answer(body: object) {
    setBusy(true);
    setError("");
    try {
      await api(
        `/runs/${active!.id}/response`,
        post({ question_id: active!.question_id, ...body }),
      );
      setAnswered(active!.question_id);
      setDraft("");
      props.onChanged();
    } catch (problem) {
      setError(problemText(problem, "Unable to send the response."));
    } finally {
      setBusy(false);
    }
  }

  async function send(event: React.FormEvent) {
    event.preventDefault();
    if (busy || (!draft.trim() && !pending)) return;
    if (waiting) return answer({ answer: draft });
    if ((unavailable || active) && !pending) return;
    setBusy(true);
    setError("");
    follow.current = true;
    try {
      let submission = pending;
      if (!submission) {
        let sessionId = selected;
        if (!sessionId) {
          const session = await api<Session>(
            "/sessions",
            post({ model, workflow }),
          );
          sessionId = session.id;
          created.current = sessionId;
          props.onCreated({ ...session, runs: [] });
        }
        const attachments = saved.map((file) => file.id);
        for (const file of files) {
          if (file.size > (capabilities?.upload_limit || 0))
            throw new Error(`${file.name} exceeds the upload limit.`);
          const artifact = await api<Artifact>(
            `/sessions/${sessionId}/uploads?filename=${encodeURIComponent(file.name)}`,
            {
              method: "POST",
              headers: { "Content-Type": "application/octet-stream" },
              body: file,
            },
          );
          attachments.push(artifact.id);
          setSaved((previous) => [...previous, artifact]);
          setFiles((previous) => previous.filter((item) => item !== file));
        }
        submission = {
          sessionId,
          body: { query: draft, attachments, request_id: crypto.randomUUID() },
        };
        setPending(submission);
      }
      await api<Run>(
        `/sessions/${submission.sessionId}/runs`,
        post(submission.body),
      );
      setPending(null);
      setDraft("");
      setFiles([]);
      setSaved([]);
      props.onChanged();
    } catch (problem) {
      setError(problemText(problem, "Unable to send the request."));
      if (
        problem instanceof ApiError &&
        (problem.submissionRejected ||
          (problem.status >= 400 && problem.status < 500))
      ) {
        setPending(null);
        props.onChanged();
      }
    } finally {
      setBusy(false);
    }
  }

  async function stop() {
    if (!active) return;
    try {
      await api(`/runs/${active.id}/cancel`, { method: "POST" });
      props.onChanged();
    } catch (problem) {
      setError(problemText(problem));
    }
  }

  return (
    <main
      className={dropping ? "chat dropping" : "chat"}
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        setDropping(canAttach);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null))
          setDropping(false);
      }}
      onDrop={(event) => {
        event.preventDefault();
        setDropping(false);
        if (canAttach) attach(event.dataTransfer.files);
      }}
    >
      <header>
        <h1>{detail?.title || "New conversation"}</h1>
        <div className="toolbar">
          <ModelPicker
            value={chosen}
            onChange={setModel}
            disabled={!!selected || busy || !!pending}
            capabilities={capabilities}
            groups={props.groups}
            recent={props.recent}
          />
          <label>
            Workflow
            <select
              value={detail?.workflow || workflow}
              disabled={!!selected || busy || !!pending}
              onChange={(event) => setWorkflow(event.target.value)}
            >
              {[
                ...new Set([
                  ...(capabilities?.workflows || []),
                  detail?.workflow || workflow,
                ]),
              ].map((name) => (
                <option key={name} value={name}>
                  {workflowLabel(name)}
                </option>
              ))}
            </select>
          </label>
        </div>
      </header>

      <div
        className="messages"
        ref={scroll}
        onScroll={(event) => {
          const box = event.currentTarget;
          follow.current =
            box.scrollHeight - box.scrollTop - box.clientHeight < 80;
        }}
      >
        {!selected && (
          <div className="welcome">
            <h2>What would you like to compute?</h2>
            <p>
              Ask in plain words, and attach a structure if you have one. You
              can watch each step and open the results beside the conversation.
            </p>
            <div className="examples">
              {EXAMPLES.map((text) => (
                <button
                  key={text}
                  type="button"
                  className="soft"
                  disabled={busy || !!pending}
                  onClick={() => setDraft(text)}
                >
                  {text}
                </button>
              ))}
            </div>
          </div>
        )}
        {selected && !detail && <p className="quiet">Loading…</p>}
        {detail?.runs.map((run) => (
          <Turn key={run.id} run={run} onShow={props.onShow} />
        ))}
        {active && (
          <div className="answer working">
            <StepList steps={steps} />
            {!asked && (
              <div className="working-row">
                <span role="status">
                  {!connected
                    ? "Reconnecting. The calculation is still going."
                    : active.status === "queued"
                      ? "Waiting to start"
                      : active.status === "cancelling"
                        ? "Stopping"
                        : "Working"}
                </span>
                {active.status !== "cancelling" && (
                  <button type="button" onClick={stop}>
                    Stop
                  </button>
                )}
              </div>
            )}
            {review && (
              <Review
                key={active.question_id}
                actions={review}
                busy={busy}
                onDecide={(decisions: Decision[]) => answer({ decisions })}
              />
            )}
            {waiting && (
              <section className="review" aria-label="Question from the agent">
                <h3>A quick clarification</h3>
                <RichText>{active.question || ""}</RichText>
              </section>
            )}
            {asked && (
              <button type="button" onClick={stop}>
                Stop this run
              </button>
            )}
          </div>
        )}
      </div>

      <div className="composer-area">
        {error && (
          <div className="problem dismiss" role="alert">
            <span>{error}</span>
            <button
              type="button"
              className="link"
              aria-label="Dismiss error"
              onClick={() => setError("")}
            >
              Dismiss
            </button>
          </div>
        )}
        {noModels ? (
          local ? (
            <div className="note">
              Connect a model to get started.{" "}
              <button
                type="button"
                className="link"
                onClick={props.onConnections}
              >
                Open Connections
              </button>
            </div>
          ) : (
            <p className="problem">
              No model providers are ready. Ask your administrator to configure
              a provider and its credentials.
            </p>
          )
        ) : (
          status &&
          (unavailable || !local) && (
            <p
              className={unavailable ? "problem" : "quiet"}
              role={unavailable ? "status" : undefined}
            >
              {status.message}
            </p>
          )
        )}
        <form
          className={waiting ? "composer needs-response" : "composer"}
          onSubmit={send}
        >
          {!!(files.length + saved.length) && (
            <div className="chips">
              {saved.map((file) => (
                <span key={file.id}>
                  {file.name}
                  <button
                    type="button"
                    disabled={busy || !!pending}
                    aria-label={`Remove ${file.name}`}
                    onClick={() =>
                      setSaved(saved.filter((item) => item.id !== file.id))
                    }
                  >
                    ×
                  </button>
                </span>
              ))}
              {files.map((file, index) => (
                <span key={`${file.name}-${index}`}>
                  {file.name}
                  <button
                    type="button"
                    disabled={busy || !!pending}
                    aria-label={`Remove ${file.name}`}
                    onClick={() =>
                      setFiles(files.filter((_, i) => i !== index))
                    }
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
          )}
          <textarea
            aria-label={waiting ? "Response to agent" : "Message"}
            placeholder={
              waiting
                ? "Reply to continue the calculation"
                : selected
                  ? "Ask a follow-up, or drop files here"
                  : "Ask a chemistry question, or drop files here"
            }
            value={draft}
            disabled={
              busy ||
              !!pending ||
              (unavailable && !waiting) ||
              (!!active && !waiting)
            }
            onChange={(event) => setDraft(event.target.value)}
            onPaste={(event) => {
              if (event.clipboardData.files.length && canAttach) {
                event.preventDefault();
                attach(event.clipboardData.files);
              }
            }}
            onKeyDown={(event) => {
              if (
                event.key === "Enter" &&
                !event.shiftKey &&
                !event.nativeEvent.isComposing
              ) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            rows={2}
          />
          <div className="composer-row">
            <input
              ref={upload}
              type="file"
              multiple
              accept={
                local ? undefined : ".xyz,.pdb,.cif,.traj,.json,.csv,.txt"
              }
              aria-label="Attach structure or data files"
              hidden
              onChange={(event) => {
                attach(event.target.files || []);
                event.target.value = "";
              }}
            />
            <button
              type="button"
              disabled={!canAttach}
              onClick={() => upload.current?.click()}
            >
              Attach files
            </button>
            <button
              type="submit"
              className="primary"
              aria-label={
                pending
                  ? "Retry send"
                  : waiting
                    ? "Send response"
                    : "Send message"
              }
              disabled={
                busy ||
                (unavailable && !waiting && !pending) ||
                (!draft.trim() && !pending) ||
                (!!active && !waiting && !pending)
              }
            >
              {busy ? "Sending…" : pending ? "Retry send" : "Send"}
            </button>
          </div>
        </form>
        {capabilities?.demo && (
          <p className="quiet">
            Local demo workspace. Runs a real EMT calculation without a model.
          </p>
        )}
      </div>
    </main>
  );
}
