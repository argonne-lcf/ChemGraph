import { useEffect, useMemo, useState } from "react";
import type { Artifact, Structure as Data } from "./api";
import Molecule from "./Molecule";
import Plot from "./Plot";
import { useData } from "./useData";

const fixed = (value: number, digits: number) =>
  value.toFixed(digits).replace("-", "−");

export default function Structure({ file }: { file: Artifact }) {
  const { data, error } = useData<Data>(
    `/artifacts/${file.id}/frames`,
    String(file.size),
  );
  const [step, setStep] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const count = data?.frames.length || 0;
  // A finished optimization opens on its result.
  const index = Math.min(step ?? count - 1, count - 1);
  useEffect(() => {
    setStep(null);
    setPlaying(false);
  }, [file.id]);
  useEffect(() => {
    if (!playing || count < 2) return;
    const timer = window.setInterval(
      () => setStep((value) => ((value ?? count - 1) + 1) % count),
      Math.max(60, Math.min(250, 5000 / count)),
    );
    return () => window.clearInterval(timer);
  }, [playing, count]);
  const energies = useMemo(() => series(data, "energy"), [data]);
  const forces = useMemo(() => series(data, "fmax"), [data]);
  if (error) return <p className="problem">{error}</p>;
  if (!data) return <p className="quiet">Loading the structure…</p>;
  const frame = data.frames[index];
  const pick = (value: number) => {
    setPlaying(false);
    setStep(value);
  };
  const hover = (value: number | null) => {
    if (value !== null && !playing) setStep(value);
  };
  const caption = [
    count > 1 ? `Step ${frame.step} of ${data.total_frames - 1}` : data.formula,
    frame.energy !== null && `${fixed(frame.energy, 4)} eV`,
    frame.fmax !== null && `max force ${frame.fmax.toFixed(3)} eV/Å`,
  ].filter(Boolean);
  return (
    <div className="stack">
      <Molecule
        name={file.name.split("/").pop()!}
        symbols={frame.symbols || data.symbols}
        positions={frame.positions}
        cell={frame.cell}
        caption={caption.join(", ")}
        onMeasure={() => setPlaying(false)}
      />
      {count > 1 && (
        <div className="playback">
          <button
            type="button"
            className="primary"
            aria-label={playing ? "Pause trajectory" : "Play trajectory"}
            onClick={() => setPlaying(!playing)}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <input
            type="range"
            min={0}
            max={count - 1}
            value={index}
            aria-label="Trajectory step"
            onChange={(event) => pick(Number(event.target.value))}
          />
          <span className="number">
            {index + 1} / {count}
          </span>
        </div>
      )}
      {data.total_frames > count && (
        <p className="quiet">
          Showing {count} evenly spaced steps of {data.total_frames}.
        </p>
      )}
      {energies && (
        <figure>
          <figcaption>Energy, point at a step to see it</figcaption>
          <Plot
            label="Energy at each step"
            points={energies}
            xLabel="Step"
            yLabel="Energy (eV)"
            height={forces ? 170 : 200}
            active={index}
            onPoint={hover}
            onPick={pick}
          />
        </figure>
      )}
      {forces && (
        <figure>
          <figcaption>Largest force on an atom</figcaption>
          <Plot
            label="Largest force at each step"
            points={forces}
            xLabel="Step"
            yLabel="Force (eV/Å)"
            height={170}
            logY
            active={index}
            onPoint={hover}
            onPick={pick}
          />
        </figure>
      )}
      <dl className="facts">
        <dt>Formula</dt>
        <dd>
          {data.formula}, {data.symbols.length} atoms
        </dd>
        <dt>Mass</dt>
        <dd>{data.mass.toFixed(3)} amu</dd>
        <dt>Center of mass</dt>
        <dd>
          {data.center_of_mass.map((value) => fixed(value, 3)).join(", ")} Å
        </dd>
      </dl>
      <div className="downloads">
        <a href={file.url} download>
          Download {file.name.split("/").pop()}
        </a>
        {file.preview_url && !/\.(ext)?xyz$/i.test(file.name) && (
          <a
            href={file.preview_url}
            download={`${file.name
              .split("/")
              .pop()!
              .replace(/\.[^.]+$/, "")}.xyz`}
          >
            Download as XYZ
          </a>
        )}
      </div>
    </div>
  );
}

/** Values against position in the list, or null unless every frame has one. */
function series(data: Data | undefined, key: "energy" | "fmax") {
  if (!data || data.frames.length < 2) return null;
  if (data.frames.some((frame) => frame[key] === null)) return null;
  return data.frames.map((frame) => ({ x: frame.step, y: frame[key]! }));
}
