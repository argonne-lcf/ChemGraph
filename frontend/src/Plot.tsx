import { useEffect, useRef, useState } from "react";
import { ticks } from "./geometry";

export interface Point {
  x: number;
  y: number;
}
interface Props {
  label: string;
  line?: Point[];
  points?: Point[];
  xLabel: string;
  yLabel: string;
  height?: number;
  reverseX?: boolean;
  logY?: boolean;
  fromZero?: boolean;
  active?: number | null;
  onPoint?: (index: number | null) => void;
  onPick?: (index: number) => void;
}

const MARGIN = { left: 66, right: 16, top: 12, bottom: 40 };
const format = (value: number) =>
  value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 1e5)
    ? value.toExponential(0)
    : String(Number(value.toPrecision(6))).replace("-", "−");

/** A small line plot whose points can be hovered and picked. */
export default function Plot(props: Props) {
  const { points = [], line = points, height = 210, active = null } = props;
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(560);
  useEffect(() => {
    if (!box.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.max(220, entry.contentRect.width)),
    );
    observer.observe(box.current);
    return () => observer.disconnect();
  }, []);

  const log = !!props.logY && [...line, ...points].every((p) => p.y > 0);
  const scale = (y: number) => (log ? Math.log10(y) : y);
  const all = [...line, ...points];
  if (!all.length) return null;
  const xs = all.map((p) => p.x);
  const ys = all.map((p) => scale(p.y));
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs, x0 + 1e-9);
  let y0 = props.fromZero ? 0 : Math.min(...ys);
  let y1 = Math.max(...ys);
  if (y1 - y0 < 1e-12) [y0, y1] = [y0 - 0.5, y1 + 0.5];
  const pad = (y1 - y0) * 0.08;
  y1 += pad;
  if (!props.fromZero) y0 -= pad;
  const right = width - MARGIN.right;
  const bottom = height - MARGIN.bottom;
  const px = (x: number) => {
    const t = (x - x0) / (x1 - x0);
    return MARGIN.left + (props.reverseX ? 1 - t : t) * (right - MARGIN.left);
  };
  const py = (y: number) =>
    bottom - ((scale(y) - y0) / (y1 - y0)) * (bottom - MARGIN.top);
  const yTicks = log
    ? ticks(Math.floor(y0), Math.ceil(y1), 3)
        .filter((t) => Number.isInteger(t) && t >= y0 && t <= y1)
        .map((t) => 10 ** t)
    : ticks(y0, y1, height > 150 ? 4 : 2);
  const nearest = (event: React.PointerEvent | React.MouseEvent) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - bounds.left) * width) / bounds.width;
    let best: number | null = null;
    let distance = 26;
    points.forEach((p, i) => {
      const d = Math.abs(px(p.x) - x);
      if (d < distance) [best, distance] = [i, d];
    });
    return best;
  };
  const current = active === null ? undefined : points[active];
  return (
    <div className="plot" ref={box}>
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={props.label}
        style={{ cursor: props.onPick ? "pointer" : undefined }}
        onPointerMove={(event) => props.onPoint?.(nearest(event))}
        onPointerLeave={() => props.onPoint?.(null)}
        onClick={(event) => {
          const index = nearest(event);
          if (index !== null) props.onPick?.(index);
        }}
      >
        {yTicks.map((t) => (
          <g key={t}>
            <line
              className="grid"
              x1={MARGIN.left}
              x2={right}
              y1={py(t)}
              y2={py(t)}
            />
            <text x={MARGIN.left - 8} y={py(t) + 4} textAnchor="end">
              {format(t)}
            </text>
          </g>
        ))}
        {ticks(x0, x1, Math.max(2, Math.floor(width / 110))).map((t) => (
          <text key={t} x={px(t)} y={bottom + 17} textAnchor="middle">
            {format(t)}
          </text>
        ))}
        <text x={(MARGIN.left + right) / 2} y={height - 5} textAnchor="middle">
          {props.xLabel}
        </text>
        <text
          textAnchor="middle"
          transform={`translate(12 ${(MARGIN.top + bottom) / 2}) rotate(-90)`}
        >
          {props.yLabel}
        </text>
        {current && (
          <line
            className="cursor"
            x1={px(current.x)}
            x2={px(current.x)}
            y1={MARGIN.top}
            y2={bottom}
          />
        )}
        <polyline
          className="curve"
          points={line.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")}
        />
        {points.length <= 400 &&
          points.map((p, i) => (
            <circle
              key={i}
              className={i === active ? "point active" : "point"}
              cx={px(p.x)}
              cy={py(p.y)}
              r={i === active ? 6 : 3.5}
            />
          ))}
      </svg>
    </div>
  );
}
