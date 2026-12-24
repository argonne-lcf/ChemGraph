import { useEffect, useMemo, useState } from "react";
import type { Artifact, Spectrum, Structure } from "./api";
import { broaden, length, sub } from "./geometry";
import Molecule from "./Molecule";
import Plot from "./Plot";
import { useData } from "./useData";

const label = (mode: { frequency: number; imaginary: boolean }) =>
  `${mode.frequency.toFixed(0)}${mode.imaginary ? "i" : ""} cm⁻¹`;

export default function Vibrations({
  spectrum,
  files,
}: {
  spectrum: Spectrum;
  files: Artifact[];
}) {
  const { modes } = spectrum;
  const intensities = modes.some((mode) => mode.intensity !== null);
  const strongest = modes.reduce(
    (best, mode, i) =>
      (mode.intensity ?? 0) > (modes[best].intensity ?? 0) ? i : best,
    intensities ? 0 : modes.length - 1,
  );
  const [chosen, setChosen] = useState(strongest);
  const [hover, setHover] = useState<number | null>(null);
  const [playing, setPlaying] = useState(true);
  const [arrows, setArrows] = useState(true);
  const [width, setWidth] = useState(40);
  useEffect(() => {
    setChosen(strongest);
    setHover(null);
  }, [spectrum.name, modes.length]);
  const active = hover ?? Math.min(chosen, modes.length - 1);
  const mode = modes[active];
  const file = files.find((item) => item.id === mode.file_id);
  const { data, error } = useData<Structure>(
    file ? `/artifacts/${file.id}/frames` : null,
    String(file?.size),
  );
  // Keep the last molecule on screen while the next mode loads.
  const [shown, setShown] = useState<Structure | null>(null);
  useEffect(() => {
    if (data) setShown(data);
  }, [data]);
  const motion = useMemo(() => {
    if (!data) return null;
    const rest = data.frames[0].positions;
    let best = rest.map(() => [0, 0, 0] as [number, number, number]);
    let size = 0;
    for (const frame of data.frames) {
      const moved = frame.positions.map((p, i) => sub(p, rest[i]));
      const total = moved.reduce((sum, v) => sum + length(v) ** 2, 0);
      if (total > size) [best, size] = [moved, total];
    }
    return best;
  }, [data]);

  const real = modes
    .map((item, index) => ({ item, index }))
    .filter(({ item }) => !item.imaginary);
  const peaks = real.map(({ item }) => ({
    x: item.frequency,
    y: intensities ? (item.intensity ?? 0) : 1,
  }));
  const top = Math.max(4000, ...peaks.map((peak) => peak.x + 200));
  const line = useMemo(
    () => broaden(peaks, width, [0, top]),
    [spectrum, width],
  );
  const dots = peaks.map((peak) => ({
    x: peak.x,
    y: line[Math.round((peak.x / top) * (line.length - 1))].y,
  }));
  const imaginary = modes.filter((m) => m.imaginary && m.frequency > 50);
  const position = real.findIndex(({ index }) => index === active);
  return (
    <div className="stack">
      {shown ? (
        <Molecule
          name={`${spectrum.name}, vibrations`}
          symbols={shown.symbols}
          positions={shown.frames[0].positions}
          cell={shown.frames[0].cell}
          motion={motion}
          // Stiff bonds move little; a large stretch would look broken.
          amplitude={mode.frequency > 2000 ? 0.18 : 0.35}
          playing={playing && !!motion}
          arrows={arrows}
          caption={
            label(mode) +
            (mode.intensity !== null
              ? `, intensity ${mode.intensity.toPrecision(3)}`
              : "")
          }
          onMeasure={() => setPlaying(false)}
        />
      ) : (
        <p className={error ? "problem" : "quiet"}>
          {error ||
            (file
              ? "Loading the motion…"
              : "This calculation did not save the motion of its modes.")}
        </p>
      )}
      <div className="playback">
        <button
          type="button"
          className="primary"
          aria-label={playing ? "Pause vibration" : "Play vibration"}
          onClick={() => setPlaying(!playing)}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <label>
          Mode
          <select
            value={active}
            onChange={(event) => setChosen(Number(event.target.value))}
          >
            {modes.map((item, i) => (
              <option key={item.mode} value={i}>
                {label(item)}
              </option>
            ))}
          </select>
        </label>
        <label>
          <input
            type="checkbox"
            checked={arrows}
            onChange={(event) => setArrows(event.target.checked)}
          />
          Arrows
        </label>
      </div>
      {!!imaginary.length && (
        <p className="note">
          {imaginary.length === 1
            ? "One vibration is imaginary"
            : `${imaginary.length} vibrations are imaginary`}{" "}
          ({imaginary.map(label).join(", ")}), so this structure is not a
          minimum.
        </p>
      )}
      <figure>
        <figcaption>
          {intensities
            ? "IR spectrum"
            : "Frequencies, intensities not computed"}
          , point at a peak to see its motion
        </figcaption>
        <Plot
          label="Spectrum"
          line={line}
          points={dots}
          xLabel="Wavenumber (cm⁻¹)"
          yLabel={intensities ? "Intensity" : "Modes"}
          height={230}
          reverseX
          fromZero
          active={position < 0 ? null : position}
          onPoint={(i) => setHover(i === null ? null : real[i].index)}
          onPick={(i) => setChosen(real[i].index)}
        />
        <label className="slider">
          Peak width
          <input
            type="range"
            min={5}
            max={150}
            step={5}
            value={width}
            onChange={(event) => setWidth(Number(event.target.value))}
          />
          <span className="number">{width} cm⁻¹</span>
        </label>
      </figure>
    </div>
  );
}
