import { useEffect, useMemo, useState } from "react";
import { terminal, type Run } from "./api";

export interface Progress {
  id: string;
  kind: string;
  tool?: string | null;
  reason?: string;
  arguments?: string;
  error?: string;
  call?: string;
}
export interface Step {
  key: string;
  label: string;
  tool: string;
  state: "running" | "done" | "failed";
  arguments?: string;
  error?: string;
}

const KNOWN: Record<string, string> = {
  molecule_name_to_smiles: "Looked up the molecule",
  smiles_to_coordinate_file: "Built a 3D structure",
  run_ase: "Ran the simulation",
  extract_output_json: "Read the results",
  file_to_atomsdata: "Read the structure",
  calculator: "Did the arithmetic",
  generate_html: "Wrote a report",
};
const humanize = (tool: string) =>
  KNOWN[tool] || tool.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

/** Pair the start and end of each tool call. */
export function stepsOf(events: Progress[], finished: boolean): Step[] {
  const steps: Step[] = [];
  for (const event of events) {
    if (!event.tool || !event.kind.startsWith("tool_call_")) continue;
    if (event.kind === "tool_call_started") {
      steps.push({
        key: event.call || event.id,
        label: event.reason || humanize(event.tool),
        tool: event.tool,
        state: "running",
        arguments: event.arguments,
      });
      continue;
    }
    const step = steps.find(
      (item) =>
        item.state === "running" &&
        (event.call ? item.key === event.call : item.tool === event.tool),
    );
    if (!step) continue;
    step.state = event.kind === "tool_call_failed" ? "failed" : "done";
    step.error = event.error;
  }
  // A run that ended cannot still be working on something.
  if (finished)
    for (const step of steps)
      if (step.state === "running") step.state = "failed";
  return steps;
}

/** Follow a run's events; the server replays them for finished runs. */
export function useRunEvents(
  runId: string | null,
  onChange?: () => void,
): { events: Progress[]; connected: boolean } {
  const [events, setEvents] = useState<Progress[]>([]);
  const [connected, setConnected] = useState(true);
  useEffect(() => {
    if (!runId || typeof EventSource === "undefined") return;
    setEvents([]);
    setConnected(true);
    const stream = new EventSource(`/api/v1/runs/${runId}/events`);
    stream.onopen = () => setConnected(true);
    stream.onerror = () => {
      setConnected(false);
      onChange?.();
    };
    stream.addEventListener("progress", (event) => {
      const { data, lastEventId } = event as MessageEvent;
      setEvents((previous) =>
        previous.some((item) => item.id === lastEventId)
          ? previous
          : [...previous.slice(-499), { id: lastEventId, ...JSON.parse(data) }],
      );
    });
    for (const name of ["status", "human_response", "files"])
      stream.addEventListener(name, () => onChange?.());
    stream.addEventListener("end", () => {
      stream.close();
      onChange?.();
    });
    return () => stream.close();
  }, [runId]);
  return { events, connected };
}

export function StepList({ steps }: { steps: Step[] }) {
  return (
    <ol className="steps">
      {steps.map((step) => (
        <li key={step.key} className={step.state}>
          <span className="mark" aria-hidden />
          <div>
            {step.label}
            {step.state === "running" && (
              <span className="quiet"> (working)</span>
            )}
            {step.state === "failed" && (
              <span className="failed-text"> (failed)</span>
            )}
            {step.error && <div className="failed-text">{step.error}</div>}
            {step.arguments && (
              <details>
                <summary>Details</summary>
                <div className="quiet">{step.tool}</div>
                <pre>{step.arguments}</pre>
              </details>
            )}
          </div>
        </li>
      ))}
    </ol>
  );
}

/** The steps of a finished run, fetched when opened. */
export default function FinishedSteps({ run }: { run: Run }) {
  const [open, setOpen] = useState(false);
  const { events } = useRunEvents(open ? run.id : null);
  const steps = useMemo(() => stepsOf(events, true), [events]);
  if (run.id.startsWith("history-") || !terminal(run.status)) return null;
  return (
    <details
      className="run-steps"
      onToggle={(event) => {
        if (event.target === event.currentTarget)
          setOpen(event.currentTarget.open);
      }}
    >
      <summary>
        {steps.length
          ? `Ran ${steps.length} step${steps.length === 1 ? "" : "s"}`
          : "Steps"}
      </summary>
      {steps.length ? (
        <StepList steps={steps} />
      ) : (
        <p className="quiet">No tools were used.</p>
      )}
    </details>
  );
}
