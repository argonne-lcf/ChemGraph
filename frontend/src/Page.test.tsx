import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import type { Artifact } from "./api";
import { Picture } from "./Documents";
import Page from "./Page";

const page = (id: string, revision: string): Artifact => ({
  id,
  name: `${id}.html`,
  kind: "html",
  size: 10,
  revision,
  url: `/files/${id}`,
  preview_url: null,
  run_id: "r",
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

test("internet permission never reaches another page or version", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(
      async (path: string) =>
        new Response(
          JSON.stringify({
            needs_internet: true,
            revision: path.includes("/a/") ? "hash-a" : "hash-b",
          }),
          { headers: { "Content-Type": "application/json" } },
        ),
    ),
  );
  // Every address a frame is ever given, including ones replaced at once.
  const loaded: string[] = [];
  const setAttribute = Element.prototype.setAttribute;
  vi.spyOn(Element.prototype, "setAttribute").mockImplementation(function (
    this: Element,
    name,
    value,
  ) {
    if (this.tagName === "IFRAME" && name === "src") loaded.push(String(value));
    setAttribute.call(this, name, value);
  });
  const allow = async () =>
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Allow internet for this page",
      }),
    );

  const view = render(<Page file={page("a", "1")} local />);
  await allow();
  expect(loaded).toEqual([
    "/api/v1/artifacts/a/page",
    "/api/v1/artifacts/a/page?network=hash-a",
  ]);
  loaded.length = 0;
  view.rerender(<Page file={page("b", "1")} local />);
  expect(loaded).toEqual(["/api/v1/artifacts/b/page"]);

  await allow();
  loaded.length = 0;
  view.rerender(<Page file={page("b", "2")} local />);
  expect(loaded).toEqual(["/api/v1/artifacts/b/page"]);
});

test("a page the server refuses shows why instead of a frame", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(
      async () =>
        new Response(
          JSON.stringify({ error: { message: "This page is too large." } }),
          { status: 413, headers: { "Content-Type": "application/json" } },
        ),
    ),
  );
  const view = render(<Page file={page("large", "1")} local />);
  await screen.findByText("This page is too large.");
  expect(view.container.querySelector("iframe")).toBeNull();
  expect(screen.queryByRole("button", { name: "View source" })).toBeNull();
});

test("a rewritten image gets a new address", () => {
  const view = render(<Picture file={page("plot", "1")} />);
  const address = () => view.container.querySelector("img")!.src;
  const before = address();
  view.rerender(<Picture file={page("plot", "2")} />);
  expect(address()).not.toBe(before);
});
