import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { GLModel, GLViewer } from "3dmol";
import type { Vector } from "./api";
import { add, length, measure, repeat } from "./geometry";

export type Cell = [Vector, Vector, Vector];
type Look = "ball" | "stick" | "sphere" | "line";
const STYLES: Record<Look, object> = {
  ball: { stick: { radius: 0.12 }, sphere: { scale: 0.25 } },
  stick: { stick: {} },
  sphere: { sphere: {} },
  line: { line: {} },
};
// Kept while the person moves between results.
let lastLook: Look | null = null;

interface Props {
  name: string;
  symbols: string[];
  positions: Vector[];
  cell?: Cell | null;
  /** Displacement of each atom at the top of a vibration. */
  motion?: Vector[] | null;
  /** Largest displacement drawn, in Å. */
  amplitude?: number;
  playing?: boolean;
  arrows?: boolean;
  caption?: ReactNode;
  onMeasure?: () => void;
}

const point = ([x, y, z]: Vector) => ({ x, y, z });
const xyz = (symbols: string[], positions: Vector[]) =>
  `${symbols.length}\n\n${symbols
    .map((symbol, i) => `${symbol} ${positions[i].join(" ")}`)
    .join("\n")}`;

export default function Molecule(props: Props) {
  const { name, symbols, positions, cell = null, motion = null } = props;
  const { playing = false, arrows = false, amplitude = 0.35 } = props;
  const box = useRef<HTMLDivElement>(null);
  const viewer = useRef<GLViewer | null>(null);
  const model = useRef<GLModel | null>(null);
  const drawn = useRef("");
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState("");
  const [look, setLook] = useState<Look>(
    () => lastLook || (symbols.length > 3000 ? "line" : "ball"),
  );
  const [measuring, setMeasuring] = useState(false);
  const [picked, setPicked] = useState<number[]>([]);
  const [times, setTimes] = useState<Vector>([1, 1, 1]);
  const shown = useMemo(
    () => repeat(symbols, positions, cell, times),
    [symbols, positions, cell, times],
  );
  const shift = useMemo(() => {
    if (!motion) return null;
    const largest = Math.max(...motion.map(length), 1e-9);
    const scaled = motion.map((v) => add([0, 0, 0], v, amplitude / largest));
    return shown.symbols.map((_, i) => scaled[i % scaled.length]);
  }, [motion, amplitude, shown]);

  useEffect(() => {
    let disposed = false;
    let instance: GLViewer | null = null;
    const observer = new ResizeObserver(() => {
      if (!box.current?.offsetWidth) return; // Hidden.
      instance?.resize();
      instance?.render();
    });
    import("3dmol")
      .then((library) => {
        if (disposed || !box.current) return;
        instance = library.createViewer(box.current, {
          backgroundColor: "#ffffff",
          antialias: true,
          preserveDrawingBuffer: true,
          minimumZoomToDistance: 2.5,
        } as never);
        if (!instance) throw new Error();
        viewer.current = instance;
        observer.observe(box.current);
        setReady(true);
      })
      .catch(() => {
        if (!disposed)
          setFailed(
            "The 3D view needs WebGL, which this browser has turned off.",
          );
      });
    return () => {
      disposed = true;
      observer.disconnect();
      instance?.clear();
      viewer.current = null;
      model.current = null;
      drawn.current = "";
      setReady(false);
      box.current?.replaceChildren();
    };
  }, []);

  // Draw the atoms. The camera moves only when the molecule itself changes,
  // so switching modes or steps keeps the person's view.
  useEffect(() => {
    const view = viewer.current;
    if (!ready || !view) return;
    view.removeAllModels();
    model.current = view.addModel(xyz(shown.symbols, shown.positions), "xyz");
    view.setStyle({}, STYLES[look]);
    const identity = `${name}|${shown.symbols.join("")}`;
    if (drawn.current !== identity) {
      if (drawn.current.split("|")[1] !== shown.symbols.join("")) {
        view.zoomTo();
        view.rotate(20, "y");
        view.rotate(12, "x");
      }
      drawn.current = identity;
      setPicked([]);
    }
  }, [ready, shown, look, name]);

  // Everything drawn on top of the atoms.
  useEffect(() => {
    const view = viewer.current;
    if (!ready || !view) return;
    view.removeAllShapes();
    view.removeAllLabels();
    if (cell) {
      const corner = (i: number, j: number, k: number) =>
        add(add(add([0, 0, 0], cell[0], i), cell[1], j), cell[2], k);
      for (const a of [0, 1])
        for (const b of [0, 1]) {
          const edges = [
            [corner(0, a, b), corner(1, a, b)],
            [corner(a, 0, b), corner(a, 1, b)],
            [corner(a, b, 0), corner(a, b, 1)],
          ];
          for (const [start, end] of edges)
            view.addLine({
              color: "#8a90b0",
              start: point(start),
              end: point(end),
            } as never);
        }
    }
    if (arrows && shift)
      shift.forEach((move, i) => {
        if (length(move) < amplitude * 0.08) return;
        const start = shown.positions[i];
        view.addArrow({
          start: point(start),
          end: point(add(start, move, 1.1 / amplitude)),
          radius: 0.05,
          radiusRatio: 2.4,
          mid: 0.7,
          color: "#c9a800",
        } as never);
      });
    picked.forEach((index, order) => {
      const at = shown.positions[index];
      if (!at) return;
      view.addSphere({
        center: point(at),
        radius: 0.45,
        color: "#c9a800",
        opacity: 0.55,
      } as never);
      if (order)
        view.addLine({
          color: "#0b1c8d",
          dashed: true,
          start: point(shown.positions[picked[order - 1]]),
          end: point(at),
        } as never);
    });
    view.setClickable({}, measuring, (atom: { index?: number }) => {
      const index = atom.index;
      if (index === undefined) return;
      setPicked((previous) =>
        previous.includes(index)
          ? previous.filter((item) => item !== index)
          : previous.length === 4
            ? [index]
            : [...previous, index],
      );
    });
    view.setHoverable(
      {},
      !playing,
      (atom: {
        index: number;
        elem: string;
        x: number;
        y: number;
        z: number;
      }) => {
        view.removeAllLabels();
        view.addLabel(`${atom.elem}${atom.index + 1}`, {
          position: { x: atom.x, y: atom.y, z: atom.z },
          backgroundColor: "#161a33",
          fontSize: 13,
        });
        view.render();
      },
      () => {
        view.removeAllLabels();
        view.render();
      },
    );
    view.render();
  }, [ready, shown, look, cell, arrows, shift, picked, measuring, playing]);

  // Vibrate by moving atoms in place, which keeps bonds through large motions.
  useEffect(() => {
    const view = viewer.current;
    if (!ready || !view || !shift || !playing) return;
    const place = (phase: number) => {
      const atoms = model.current?.selectedAtoms({}) || [];
      atoms.forEach((atom, i) => {
        const at = add(shown.positions[i], shift[i], Math.sin(phase));
        [atom.x, atom.y, atom.z] = at;
      });
      view.setStyle({}, STYLES[look]);
      view.render();
    };
    const began = performance.now();
    let request = requestAnimationFrame(function step(now) {
      if (box.current?.offsetWidth) place(((now - began) / 1100) * 2 * Math.PI);
      request = requestAnimationFrame(step);
    });
    return () => {
      cancelAnimationFrame(request);
      if (viewer.current) place(0);
    };
  }, [ready, shift, shown, look, playing]);

  const result = measure(picked.map((i) => shown.positions[i]).filter(Boolean));
  const names = picked.map((i) => `${shown.symbols[i]}${i + 1}`).join("–");
  return (
    <div className="molecule">
      <div className="toolbar">
        <label>
          Style
          <select
            value={look}
            onChange={(event) => {
              lastLook = event.target.value as Look;
              setLook(lastLook);
            }}
          >
            <option value="ball">Ball and stick</option>
            <option value="stick">Stick</option>
            <option value="sphere">Space filling</option>
            <option value="line">Wireframe</option>
          </select>
        </label>
        {cell && (
          <label>
            Repeat
            <select
              value={times.join("×")}
              onChange={(event) =>
                setTimes(event.target.value.split("×").map(Number) as Vector)
              }
            >
              {["1×1×1", "2×2×1", "2×2×2", "3×3×1", "3×3×3"].map((option) => (
                <option key={option}>{option}</option>
              ))}
            </select>
          </label>
        )}
        <button
          type="button"
          aria-pressed={measuring}
          onClick={() => {
            if (!measuring) props.onMeasure?.();
            setMeasuring(!measuring);
            setPicked([]);
          }}
        >
          Measure
        </button>
        <button
          type="button"
          onClick={() => {
            viewer.current?.zoomTo();
            viewer.current?.render();
          }}
        >
          Reset view
        </button>
        <button
          type="button"
          onClick={() => {
            if (!viewer.current) return;
            const link = document.createElement("a");
            link.href = viewer.current.pngURI();
            link.download = `${name.replace(/\.[^.]+$/, "")}.png`;
            link.click();
          }}
        >
          Save image
        </button>
      </div>
      <div className="molecule-frame">
        <div
          ref={box}
          className="molecule-canvas"
          role="img"
          aria-label={`${name} in 3D. Drag to rotate, scroll to zoom.`}
        />
        {props.caption && <div className="caption">{props.caption}</div>}
        <div className="hint" role={measuring ? "status" : undefined}>
          {failed ||
            (!ready
              ? "Loading the 3D view…"
              : !measuring
                ? "Drag to rotate, scroll to zoom"
                : result
                  ? `${names}: ${result}`
                  : "Click two atoms for a distance, three for an angle, four for a dihedral")}
        </div>
      </div>
    </div>
  );
}
