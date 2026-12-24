import { useState } from "react";
import type { Decision, ReviewAction } from "./api";

/** Ask before the agent runs a command, writes a file or submits a job. */
export default function Review({
  actions,
  busy,
  onDecide,
}: {
  actions: ReviewAction[];
  busy: boolean;
  onDecide: (decisions: Decision[]) => void;
}) {
  const [decisions, setDecisions] = useState<(Decision | null)[]>(() =>
    actions.map(() => null),
  );
  const [reason, setReason] = useState<Record<number, string>>({});
  const single = actions.length === 1;
  const decide = (index: number, type: Decision["type"]) => {
    const next = decisions.map((item, i) => (i === index ? { type } : item));
    setDecisions(next);
    if (single) submit(next);
  };
  const submit = (list: (Decision | null)[]) =>
    onDecide(
      list.map((item, i) => ({
        type: item!.type,
        ...(item!.type === "reject" && reason[i] ? { message: reason[i] } : {}),
      })),
    );
  return (
    <section className="review" aria-label="Approval needed">
      <h3>
        {single
          ? "The agent needs your approval"
          : `The agent needs your approval for ${actions.length} actions`}
      </h3>
      {actions.map((action, i) => (
        <div className="review-action" key={i}>
          <strong>{action.summary}</strong>
          {action.blocks.map(([label, text, language]) => (
            <div key={label}>
              <div className="quiet">{label}</div>
              <pre>
                {language === "diff"
                  ? text.split("\n").map((line, n) => (
                      <span
                        key={n}
                        className={
                          line[0] === "+"
                            ? "added"
                            : line[0] === "-"
                              ? "removed"
                              : ""
                        }
                      >
                        {line + "\n"}
                      </span>
                    ))
                  : text}
              </pre>
            </div>
          ))}
          {action.truncated && (
            <details>
              <summary>Shortened above. Show everything</summary>
              <pre>{action.arguments}</pre>
            </details>
          )}
          {action.decisions.includes("reject") && (
            <label className="review-reason">
              If you reject it, tell the agent why (optional)
              <input
                value={reason[i] || ""}
                disabled={busy}
                onChange={(event) =>
                  setReason({ ...reason, [i]: event.target.value })
                }
              />
            </label>
          )}
          <div className="buttons">
            {action.decisions.includes("approve") && (
              <button
                type="button"
                className={
                  single || decisions[i]?.type === "approve" ? "primary" : ""
                }
                aria-pressed={
                  single ? undefined : decisions[i]?.type === "approve"
                }
                disabled={busy}
                onClick={() => decide(i, "approve")}
              >
                Approve
              </button>
            )}
            {action.decisions.includes("reject") && (
              <button
                type="button"
                className={decisions[i]?.type === "reject" ? "primary" : ""}
                aria-pressed={
                  single ? undefined : decisions[i]?.type === "reject"
                }
                disabled={busy}
                onClick={() => decide(i, "reject")}
              >
                Reject
              </button>
            )}
          </div>
        </div>
      ))}
      {!single && (
        <button
          type="button"
          className="primary"
          disabled={busy || decisions.some((item) => !item)}
          onClick={() => submit(decisions)}
        >
          Send decisions
        </button>
      )}
    </section>
  );
}
