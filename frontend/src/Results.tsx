import { useEffect, useMemo, useState } from "react";
import type { Artifact, Run, Spectrum } from "./api";
import { Picture, Table, Text } from "./Documents";
import Page from "./Page";
import Structure from "./Structure";
import { useData } from "./useData";
import Vibrations from "./Vibrations";

export type Kind =
  | "vibrations"
  | "trajectory"
  | "structure"
  | "page"
  | "image"
  | "table"
  | "text"
  | "file";

const base = (name: string) => name.split("/").pop()!;
export const MODE = /_vib\.\d+\.traj$/;

export function kindOf(file: Artifact): Kind {
  const name = base(file.name);
  if (MODE.test(name) || /^(frequencies|ir_peaks)_.*\.csv$/.test(name))
    return "vibrations";
  if (/\.traj$/i.test(name)) return "trajectory";
  if (file.preview_url) return "structure";
  if (/\.html?$/i.test(name)) return "page";
  if (/\.(png|jpe?g|gif|webp|svg)$/i.test(name)) return "image";
  if (/\.csv$/i.test(name)) return "table";
  if (/\.(json|txt|md|log|out|dat|inp|ya?ml|py|sh)$/i.test(name)) return "text";
  return "file";
}

/** What a run can show, in the order the tabs appear. */
export interface View {
  id: string;
  label: string;
  kind: Kind;
  files: Artifact[];
}
const TABS: [Kind, string][] = [
  ["trajectory", "Trajectory"],
  ["structure", "Structure"],
  ["image", "Images"],
  ["table", "Tables"],
  ["text", "Text"],
];

const pageName = (file: Artifact) => {
  const name = base(file.name).replace(/\.html?$/i, "");
  if (/^page_[0-9a-f]+_\d+$/.test(name)) return "Page";
  const words = name.replace(/[_-]+/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
};

export function viewsOf(files: Artifact[], spectra: Spectrum[]): View[] {
  const of = (kind: Kind) => files.filter((file) => kindOf(file) === kind);
  const views: View[] = [];
  if (spectra.length)
    views.push({
      id: "vibrations",
      label: "Vibrations",
      kind: "vibrations",
      files: of("vibrations"),
    });
  const pages = of("page");
  for (const [kind, label] of TABS.slice(0, 1))
    if (of(kind).length) views.push({ id: kind, label, kind, files: of(kind) });
  pages.forEach((file, i) => {
    const label = pageName(file);
    views.push({
      id: file.id,
      label: label === "Page" && pages.length > 1 ? `Page ${i + 1}` : label,
      kind: "page",
      files: [file],
    });
  });
  for (const [kind, label] of TABS.slice(1))
    if (of(kind).length) views.push({ id: kind, label, kind, files: of(kind) });
  if (files.length)
    views.push({ id: "files", label: "Files", kind: "file", files });
  return views;
}

export interface Selection {
  run: string | null;
  view: string | null;
  file?: string | null;
}

const size = (bytes: number) =>
  bytes < 1024
    ? `${bytes} B`
    : bytes < 1048576
      ? `${Math.round(bytes / 1024)} KB`
      : `${(bytes / 1048576).toFixed(1)} MB`;

/** One set of results: choose a run, then what to look at. */
export function ResultsPane({
  runs,
  local,
  selection,
  onSelect,
  title,
}: {
  runs: Run[];
  local: boolean;
  selection: Selection;
  onSelect: (selection: Selection) => void;
  title: string;
}) {
  const available = runs.filter((run) => run.artifacts.length);
  const run =
    available.find((item) => item.id === selection.run) ||
    available[available.length - 1];
  const vibrations = run?.artifacts.filter(
    (file) => kindOf(file) === "vibrations",
  );
  const spectra = useData<Spectrum[]>(
    vibrations?.length ? `/runs/${run.id}/spectra` : null,
    vibrations?.map((file) => file.revision).join(),
  );
  const [spectrumName, setSpectrumName] = useState("");
  const views = useMemo(
    () => (run ? viewsOf(run.artifacts, spectra.data || []) : []),
    [run, spectra.data],
  );
  if (!run)
    return (
      <div className="empty">
        <p>
          Structures, vibrations, plots and pages appear here as calculations
          finish.
        </p>
      </div>
    );
  const view = views.find((item) => item.id === selection.view) || views[0];
  const file =
    view.files.find((item) => item.id === selection.file) ||
    view.files[view.files.length - 1];
  const spectrum =
    spectra.data?.find((item) => item.name === spectrumName) ||
    spectra.data?.[0];
  const open = (item: Artifact) => {
    const target = views.find(
      (candidate) =>
        candidate.kind !== "file" &&
        (candidate.kind === "vibrations"
          ? false
          : candidate.files.includes(item)),
    );
    if (target) onSelect({ run: run.id, view: target.id, file: item.id });
  };
  return (
    <section className="results-pane" aria-label={title}>
      {available.length > 1 && (
        <label className="results-run">
          From
          <select
            value={run.id}
            onChange={(event) =>
              onSelect({ run: event.target.value, view: view.id })
            }
          >
            {available.map((item) => (
              <option key={item.id} value={item.id}>
                {item.query.slice(0, 80)}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="tabs" role="tablist" aria-label="Results">
        {views.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={item === view}
            onClick={() => onSelect({ run: run.id, view: item.id })}
          >
            {item.label}
          </button>
        ))}
      </div>
      <div role="tabpanel" aria-label={view.label} className="results-body">
        {view.kind === "vibrations" && spectrum && (
          <>
            {spectra.data!.length > 1 && (
              <label className="results-run">
                Molecule
                <select
                  value={spectrum.name}
                  onChange={(event) => setSpectrumName(event.target.value)}
                >
                  {spectra.data!.map((item) => (
                    <option key={item.name}>{item.name}</option>
                  ))}
                </select>
              </label>
            )}
            <Vibrations
              key={run.id + spectrum.name}
              spectrum={spectrum}
              files={run.artifacts}
            />
          </>
        )}
        {view.kind !== "vibrations" &&
          view.kind !== "file" &&
          view.files.length > 1 && (
            <label className="results-run">
              File
              <select
                aria-label="File"
                value={file.id}
                onChange={(event) =>
                  onSelect({
                    run: run.id,
                    view: view.id,
                    file: event.target.value,
                  })
                }
              >
                {view.files.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
          )}
        {(view.kind === "trajectory" || view.kind === "structure") && (
          <Structure key={file.id} file={file} />
        )}
        {view.kind === "page" && <Page file={file} local={local} />}
        {view.kind === "image" && <Picture file={file} />}
        {view.kind === "table" && <Table file={file} />}
        {view.kind === "text" && <Text file={file} />}
        {view.kind === "file" && (
          <ul className="file-list">
            {view.files.map((item) => {
              const kind = kindOf(item);
              return (
                <li key={item.id} className="artifact">
                  <span>
                    {kind !== "file" && kind !== "vibrations" ? (
                      <button
                        type="button"
                        className="link"
                        onClick={() => open(item)}
                      >
                        {item.name}
                      </button>
                    ) : (
                      item.name
                    )}
                    <small>{size(item.size)}</small>
                  </span>
                  <a
                    href={item.url}
                    download
                    aria-label={`Download ${item.name}`}
                  >
                    Download
                  </a>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </section>
  );
}

export default function Results({
  runs,
  local,
  selection,
  onSelect,
  wide,
  onWide,
  onClose,
}: {
  runs: Run[];
  local: boolean;
  selection: Selection;
  onSelect: (selection: Selection) => void;
  wide: boolean;
  onWide: (wide: boolean) => void;
  onClose: () => void;
}) {
  const [comparing, setComparing] = useState(false);
  const [second, setSecond] = useState<Selection>({ run: null, view: null });
  const some = runs.some((run) => run.artifacts.length);
  useEffect(() => {
    if (!some) setComparing(false);
  }, [some]);
  return (
    <aside className={`results ${wide ? "wide" : ""}`} aria-label="Results">
      <header>
        <h2>Results</h2>
        <div>
          {some && (
            <>
              <button
                type="button"
                aria-pressed={comparing}
                onClick={() => {
                  setSecond(selection);
                  setComparing(!comparing);
                }}
              >
                Compare
              </button>
              <button
                type="button"
                className="wide-only"
                onClick={() => onWide(!wide)}
              >
                {wide ? "Show chat" : "Full width"}
              </button>
            </>
          )}
          <button type="button" aria-label="Close results" onClick={onClose}>
            Close
          </button>
        </div>
      </header>
      <div className={comparing ? "panes two" : "panes"}>
        <ResultsPane
          title="First result"
          runs={runs}
          local={local}
          selection={selection}
          onSelect={onSelect}
        />
        {comparing && (
          <ResultsPane
            title="Second result"
            runs={runs}
            local={local}
            selection={second}
            onSelect={setSecond}
          />
        )}
      </div>
    </aside>
  );
}
