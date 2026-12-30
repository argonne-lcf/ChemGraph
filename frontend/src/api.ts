export interface Artifact {
  id: string;
  name: string;
  kind: string;
  size: number;
  /** Changes whenever the contents do. */
  revision: string;
  url: string;
  preview_url: string | null;
  run_id: string | null;
}
export interface Session {
  id: string;
  title: string;
  model: string;
  workflow: string;
  created?: string;
  updated?: string;
  status?: string | null;
  /** Saved by the CLI or the classic UI and not yet continued here. */
  shared?: boolean;
}
export interface Capabilities {
  user: string;
  models: string[];
  model_status?: Record<string, ModelStatus>;
  workflows: string[];
  calculators: string[];
  upload_limit: number;
  demo: boolean;
  local?: boolean;
}
export interface ModelStatus {
  configured: boolean;
  code: string;
  message: string;
}
export interface ReviewAction {
  name: string;
  summary: string;
  blocks: [label: string, text: string, language: string | null][];
  truncated: boolean;
  arguments: string;
  decisions: ("approve" | "reject")[];
}
export interface Decision {
  type: "approve" | "reject";
  message?: string;
}
export interface Run {
  id: string;
  session_id: string;
  query: string;
  status: string;
  final_text: string;
  error: string | null;
  error_code?: string | null;
  question_id: string | null;
  question: string | null;
  review?: ReviewAction[] | null;
  artifacts: Artifact[];
  attachments: Artifact[];
  responses: { question: string; answer: string }[];
}
export interface SessionDetail extends Session {
  runs: Run[];
  model_status?: ModelStatus;
}
export interface ModelGroup {
  id: string;
  label: string;
  ready: boolean;
  detail: string;
  models: string[];
  default: string | null;
}
export type Vector = [number, number, number];
export interface Frame {
  step: number;
  positions: Vector[];
  energy: number | null;
  fmax: number | null;
  cell: [Vector, Vector, Vector] | null;
  symbols?: string[];
}
export interface Structure {
  symbols: string[];
  frames: Frame[];
  total_frames: number;
  formula: string;
  mass: number;
  center_of_mass: Vector;
  periodic: boolean[];
}
export interface Mode {
  mode: number;
  frequency: number;
  imaginary: boolean;
  intensity: number | null;
  file_id: string | null;
}
export interface Spectrum {
  name: string;
  modes: Mode[];
}
export interface Job {
  id: string;
  machine: string;
  native_id: string;
  name: string;
  state:
    | "queued"
    | "running"
    | "done"
    | "failed"
    | "cancelled"
    | "ended"
    | "unknown";
  detail: string;
  queue: string | null;
  submitted: string | null;
  started: string | null;
  elapsed: number | null;
  walltime: number | null;
  progress: { done: number; failed: number; total: number } | null;
  can_cancel: boolean;
  via: string;
  source: string;
  seen: number;
  session_id: string | null;
  conversation: string | null;
}
export interface Machine {
  id: string;
  name: string;
  via: string;
  seen: number | null;
  checked: number | null;
  error: string | null;
  code: string | null;
  busy: boolean;
}
export interface JobList {
  jobs: Job[];
  machines: Machine[];
}
export interface Connection {
  id: string;
  group: "models" | "computing";
  name: string;
  state: "ready" | "action" | "off";
  detail: string;
  kind: string;
  help?: string;
  env_var?: string | null;
  value?: string | null;
  removable?: boolean;
}
export interface ConnectionList {
  items: Connection[];
  stored_in: string;
}
export const terminal = (status: string) =>
  ["completed", "failed", "interrupted", "cancelled"].includes(status);

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public submissionRejected = false,
  ) {
    super(message);
  }
}
export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api/v1${path}`, init);
  if (
    response.ok &&
    !response.headers.get("Content-Type")?.includes("application/json")
  ) {
    throw new ApiError(
      "Your sign-in may have expired. Refresh this page to sign in again.",
      401,
    );
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(
      body?.error?.message || `Request failed (${response.status}).`,
      response.status,
      body?.error?.submission_rejected === true,
    );
  }
  return response.json();
}
export async function apiEmpty(path: string, init: RequestInit): Promise<void> {
  const response = await fetch(`/api/v1${path}`, init);
  if (response.ok) return;
  const body = await response.json().catch(() => null);
  throw new ApiError(
    body?.error?.message || `Request failed (${response.status}).`,
    response.status,
  );
}
export const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
export const send = (method: string, body: unknown): RequestInit => ({
  ...post(body),
  method,
});
export const message = (error: unknown, fallback = "Something went wrong.") =>
  error instanceof Error && error.message ? error.message : fallback;
