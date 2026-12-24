import type { Vector } from "./api";

export const sub = (a: Vector, b: Vector): Vector => [
  a[0] - b[0],
  a[1] - b[1],
  a[2] - b[2],
];
export const add = (a: Vector, b: Vector, scale = 1): Vector => [
  a[0] + b[0] * scale,
  a[1] + b[1] * scale,
  a[2] + b[2] * scale,
];
export const dot = (a: Vector, b: Vector) =>
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const length = (a: Vector) => Math.sqrt(dot(a, a));
export const cross = (a: Vector, b: Vector): Vector => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const degrees = 180 / Math.PI;

/** Distance, angle or dihedral for two, three or four picked atoms. */
export function measure(points: Vector[]): string {
  if (points.length === 2)
    return `${length(sub(points[0], points[1])).toFixed(3)} Å`;
  if (points.length === 3) {
    const a = sub(points[0], points[1]);
    const b = sub(points[2], points[1]);
    const cosine = dot(a, b) / (length(a) * length(b));
    return `${(Math.acos(Math.min(1, Math.max(-1, cosine))) * degrees).toFixed(1)}°`;
  }
  if (points.length === 4) {
    const b1 = sub(points[1], points[0]);
    const b2 = sub(points[2], points[1]);
    const b3 = sub(points[3], points[2]);
    const n1 = cross(b1, b2);
    const n2 = cross(b2, b3);
    const angle = Math.atan2(length(b2) * dot(b1, n2), dot(n1, n2));
    return `${(angle * degrees).toFixed(1)}°`;
  }
  return "";
}

/** Repeat a periodic structure along its cell vectors. */
export function repeat(
  symbols: string[],
  positions: Vector[],
  cell: [Vector, Vector, Vector] | null,
  times: Vector,
): { symbols: string[]; positions: Vector[] } {
  if (!cell || times.every((n) => n === 1)) return { symbols, positions };
  const all: { symbols: string[]; positions: Vector[] } = {
    symbols: [],
    positions: [],
  };
  for (let i = 0; i < times[0]; i++)
    for (let j = 0; j < times[1]; j++)
      for (let k = 0; k < times[2]; k++) {
        const shift = add(
          add(add([0, 0, 0], cell[0], i), cell[1], j),
          cell[2],
          k,
        );
        all.symbols.push(...symbols);
        all.positions.push(...positions.map((p) => add(p, shift)));
      }
  return all;
}

/** Gaussian-broadened spectrum; the width is the full width at half maximum. */
export function broaden(
  peaks: { x: number; y: number }[],
  width: number,
  range: [number, number],
  points = 700,
): { x: number; y: number }[] {
  const sigma = width / 2.3548;
  return Array.from({ length: points }, (_, i) => {
    const x = range[0] + ((range[1] - range[0]) * i) / (points - 1);
    const y = peaks.reduce(
      (sum, peak) =>
        sum + peak.y * Math.exp(-((x - peak.x) ** 2) / (2 * sigma ** 2)),
      0,
    );
    return { x, y };
  });
}

/** Round tick values covering a range. */
export function ticks(low: number, high: number, count = 4): number[] {
  if (!(high > low)) return [low];
  const raw = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((n) => n * power).find((n) => n >= raw)!;
  const found = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-6; v += step)
    found.push(Number(v.toPrecision(12)));
  return found;
}

export function parseCsv(text: string, limit = 5000): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length && rows.length < limit; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') cell += c;
      else if (text[i + 1] === '"') cell += text[++i];
      else quoted = false;
    } else if (c === '"') quoted = true;
    else if (c === ",") {
      row.push(cell);
      cell = "";
    } else if (c === "\n") {
      row.push(cell.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      cell = "";
    } else cell += c;
  }
  if ((cell || row.length) && rows.length < limit) rows.push([...row, cell]);
  return rows.filter((r) => r.some((value) => value.trim()));
}
