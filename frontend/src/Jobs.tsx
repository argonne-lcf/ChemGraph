import { useEffect, useRef, useState } from "react";
import { api, message, type Job, type JobList } from "./api";

const ACTIVE = ["queued", "running", "unknown"];
export const STATE: Record<Job["state"], string> = {
  queued: "Queued",
  running: "Running",
  done: "Finished",
  failed: "Failed",
  cancelled: "Cancelled",
  ended: "Ended",
  unknown: "Unknown",
};
export function duration(seconds: number) {
  const minutes = Math.round(seconds / 60);
  if (minutes < 1) return "under a minute";
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  if (hours < 48)
    return minutes % 60 ? `${hours} h ${minutes % 60} min` : `${hours} h`;
  return `${Math.round(hours / 24)} days`;
}
const ago = (seen: number | null) =>
  seen
    ? `Checked ${duration(Date.now() / 1000 - seen)} ago`
    : "Not checked yet";

export default function Jobs({
  list,
  onList,
  onOpen,
  onConnections,
}: {
  list: JobList | null;
  onList: (list: JobList) => void;
  onOpen: (session: string) => void;
  onConnections: () => void;
}) {
  const [show, setShow] = useState("all");
  const [machine, setMachine] = useState<string | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [asking, setAsking] = useState<string | null>(null);
  const alive = useRef(true);
  const act = async (name: string, path: string) => {
    setBusy(name);
    setError("");
    try {
      const next = await api<JobList>(path, { method: "POST" });
      if (alive.current) onList(next);
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy("");
      setAsking(null);
    }
  };
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  if (!list)
    return (
      <main className="screen">
        <p className="quiet">Loading your jobs…</p>
      </main>
    );
  const rows = list.jobs.filter(
    (job) =>
      (!machine || job.source === machine) &&
      (show === "all" || (show === "active") === ACTIVE.includes(job.state)),
  );
  return (
    <main className="screen">
      <header>
        <h1>Jobs</h1>
        <div className="toolbar">
          <label>
            Show
            <select
              value={show}
              onChange={(event) => setShow(event.target.value)}
            >
              <option value="all">All jobs</option>
              <option value="active">Running and queued</option>
              <option value="done">Finished</option>
            </select>
          </label>
          <button
            type="button"
            disabled={!!busy}
            onClick={() => act("refresh", "/jobs/refresh")}
          >
            {busy === "refresh" ? "Checking…" : "Check now"}
          </button>
        </div>
      </header>
      {error && (
        <p className="problem" role="alert">
          {error}
        </p>
      )}
      {!list.machines.length ? (
        <div className="empty">
          <p>
            Connect a machine to see your jobs from Polaris, Aurora, or any
            cluster you reach over SSH.
          </p>
          <button type="button" className="primary" onClick={onConnections}>
            Open Connections
          </button>
        </div>
      ) : (
        <>
          <div className="machines" role="group" aria-label="Filter by machine">
            {list.machines.map((item) => {
              const jobs = list.jobs.filter((job) => job.source === item.id);
              const running = jobs.filter(
                (job) => job.state === "running",
              ).length;
              const queued = jobs.filter(
                (job) => job.state === "queued",
              ).length;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={machine === item.id}
                  onClick={() =>
                    setMachine(machine === item.id ? null : item.id)
                  }
                >
                  <strong>{item.name}</strong>
                  <span>
                    {running} running{queued ? `, ${queued} queued` : ""}
                  </span>
                  <small className={item.error ? "warn" : ""}>
                    {item.error || (item.busy ? "Checking…" : ago(item.seen))}
                  </small>
                </button>
              );
            })}
          </div>
          {list.machines.some(
            (item) => item.id.startsWith("alcf-") && item.code === "sign_in",
          ) && (
            <p className="note">
              Your ALCF sign-in has expired, so some jobs may be out of date.{" "}
              <button type="button" className="link" onClick={onConnections}>
                Open Connections
              </button>
            </p>
          )}
          {rows.length ? (
            <div className="table-scroll">
              <table className="jobs">
                <thead>
                  <tr>
                    <th scope="col">Job</th>
                    <th scope="col">Machine</th>
                    <th scope="col">Status</th>
                    <th scope="col">Time</th>
                    <th scope="col">
                      <span className="hidden">Actions</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((job) => (
                    <tr key={job.id}>
                      <th scope="row">
                        {job.name}
                        <small>
                          {job.session_id ? (
                            <button
                              type="button"
                              className="link"
                              onClick={() => onOpen(job.session_id!)}
                            >
                              {job.conversation || "Open conversation"}
                            </button>
                          ) : (
                            job.native_id
                          )}
                        </small>
                      </th>
                      <td>
                        {job.machine}
                        <small>
                          {job.queue ? `${job.queue} queue` : job.via}
                        </small>
                      </td>
                      <td>
                        <strong className={`state ${job.state}`}>
                          {STATE[job.state]}
                        </strong>
                        {job.progress && !!job.progress.total && (
                          <>
                            <progress
                              value={job.progress.done + job.progress.failed}
                              max={job.progress.total}
                              aria-label={`${job.name} progress`}
                            />
                            <small>
                              {job.progress.done} of {job.progress.total} done
                              {job.progress.failed
                                ? `, ${job.progress.failed} failed`
                                : ""}
                            </small>
                          </>
                        )}
                        {job.detail && <small>{job.detail}</small>}
                      </td>
                      <td>
                        {job.state === "queued"
                          ? job.walltime
                            ? `Up to ${duration(job.walltime)}`
                            : "–"
                          : job.elapsed !== null
                            ? duration(job.elapsed) +
                              (job.walltime
                                ? ` of ${duration(job.walltime)}`
                                : "")
                            : "–"}
                      </td>
                      <td>
                        {job.can_cancel &&
                          (asking === job.id ? (
                            <div className="buttons">
                              <button
                                type="button"
                                className="danger"
                                disabled={!!busy}
                                onClick={() =>
                                  act(
                                    job.id,
                                    `/jobs/${encodeURIComponent(job.id)}/cancel`,
                                  )
                                }
                              >
                                {busy === job.id ? "Cancelling…" : "Cancel job"}
                              </button>
                              <button
                                type="button"
                                onClick={() => setAsking(null)}
                              >
                                Keep it
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              aria-label={`Cancel ${job.name}`}
                              onClick={() => setAsking(job.id)}
                            >
                              Cancel
                            </button>
                          ))}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="quiet">No jobs to show.</p>
          )}
        </>
      )}
    </main>
  );
}
