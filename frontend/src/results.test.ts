import { expect, test } from "vitest";
import type { Artifact } from "./api";
import { broaden, measure, parseCsv, repeat } from "./geometry";
import { viewsOf } from "./Results";
import { stepsOf } from "./Steps";

const file = (name: string): Artifact => ({
  id: name,
  name,
  kind: "file",
  size: 1,
  revision: "a",
  url: "",
  preview_url: /\.(xyz|traj)$/.test(name) ? "/preview" : null,
  run_id: "r",
});

test("results are grouped by what they show, with pages as their own tabs", () => {
  const files = [
    "water.xyz",
    "opt.traj",
    "h2o_vib.6.traj",
    "frequencies_h2o.csv",
    "peak_width.html",
    "energies.csv",
  ].map(file);
  const spectrum = { name: "h2o", modes: [] };
  expect(viewsOf(files, [spectrum]).map((view) => view.label)).toEqual([
    "Vibrations",
    "Trajectory",
    "Peak width",
    "Structure",
    "Tables",
    "Files",
  ]);
  // Mode files never crowd the trajectory list.
  expect(
    viewsOf(files, [])
      .find((view) => view.id === "trajectory")!
      .files.map((item) => item.name),
  ).toEqual(["opt.traj"]);
});

test("steps pair by call and unfinished ones do not look successful", () => {
  const events = [
    { id: "1", kind: "tool_call_started", tool: "run_ase", call: "a" },
    { id: "2", kind: "tool_call_started", tool: "run_ase", call: "b" },
    { id: "3", kind: "tool_call_finished", tool: "run_ase", call: "b" },
  ];
  expect(stepsOf(events, false).map((s) => s.state)).toEqual([
    "running",
    "done",
  ]);
  expect(stepsOf(events, true).map((s) => s.state)).toEqual(["failed", "done"]);
});

test("measurements use distances, angles and signed dihedrals", () => {
  expect(measure([[0, 0, 0]])).toBe("");
  expect(
    measure([
      [0, 0, 0],
      [0, 3, 4],
    ]),
  ).toBe("5.000 Å");
  expect(
    measure([
      [1, 0, 0],
      [0, 0, 0],
      [0, 1, 0],
    ]),
  ).toBe("90.0°");
  expect(
    measure([
      [1, 0, 0],
      [0, 0, 0],
      [0, 0, 1],
      [0, 1, 1],
    ]),
  ).toBe("90.0°");
});

test("cells repeat, peaks keep their height, and quoted cells survive", () => {
  const cell: Parameters<typeof repeat>[2] = [
    [2, 0, 0],
    [0, 2, 0],
    [0, 0, 2],
  ];
  const { symbols, positions } = repeat(["Cu"], [[0, 0, 0]], cell, [2, 1, 1]);
  expect(symbols).toHaveLength(2);
  expect(positions[1]).toEqual([2, 0, 0]);
  const line = broaden([{ x: 50, y: 3 }], 10, [0, 100], 101);
  expect(line[50].y).toBeCloseTo(3);
  expect(line[45].y).toBeCloseTo(1.5, 2);
  expect(parseCsv('a,"b, ""c"""\r\n1,2\n\n')).toEqual([
    ["a", 'b, "c"'],
    ["1", "2"],
  ]);
});
