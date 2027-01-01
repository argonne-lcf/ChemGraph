import { expect, test } from "@playwright/test";

// Runs against `chemgraph ui --react` with tests/web_model_server.py.
const link = process.env.WEB_TEST_LOCAL!;
const runWait = { timeout: 45000 };

test("connect a model, optimize a structure, and open an agent page", async ({
  page,
}, testInfo) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(link);
  expect(page.url()).not.toContain("token");

  await page.getByRole("button", { name: /^Connections/ }).click();
  await page.getByRole("button", { name: /, Custom endpoint/ }).click();
  await page.getByLabel("Server address").fill("http://127.0.0.1:9999/v1");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(
    page.getByText("Endpoint: http://127.0.0.1:9999/v1"),
  ).toBeVisible();

  await page.getByRole("button", { name: "New conversation" }).click();
  await page
    .getByRole("combobox", { name: "Model" })
    .selectOption({ label: "Another model…" });
  await page.getByRole("textbox", { name: "Model" }).fill("test-model");
  await page.getByRole("button", { name: "Use" }).click();
  const message = page.getByRole("textbox", { name: "Message", exact: true });
  await page.getByLabel("Attach structure or data files").setInputFiles({
    name: "copper.xyz",
    mimeType: "text/plain",
    buffer: Buffer.from("2\nCopper dimer\nCu 0 0 0\nCu 0 0 2.5\n"),
  });
  await message.fill("Optimize the attached copper dimer");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Calculation complete.")).toBeVisible(runWait);
  await page.getByRole("tab", { name: "Trajectory" }).click();
  await expect(page.locator(".molecule-canvas canvas")).toBeVisible();
  await expect(page.locator(".caption")).toContainText("eV, max force");
  await page.getByText("Steps", { exact: true }).click();
  await expect(page.getByText("Ran the simulation")).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath("local.png") });

  await page.getByRole("button", { name: "New conversation" }).click();
  await message.fill("Write a page about the peak width");
  await page.getByRole("button", { name: "Send message" }).click();
  await page.getByRole("tab", { name: "Page" }).click(runWait);
  const frame = page.frameLocator("iframe");
  await frame.getByRole("button", { name: "Press" }).click();
  await expect(frame.getByText("Clicked")).toBeVisible();
  await expect(frame.getByText("isolated")).toBeVisible();

  await page.getByRole("button", { name: /^Options for Write a page/ }).click();
  page.once("dialog", (dialog) => void dialog.accept());
  await page.getByRole("button", { name: "Delete" }).click();
  await expect(
    page.getByRole("button", { name: /^Options for Write a page/ }),
  ).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("the workspace stays closed without its link", async ({ browser }) => {
  const context = await browser.newContext();
  const page = await context.newPage();
  await page.goto(new URL("/", link).href);
  await expect(page.getByText("Open ChemGraph from its link")).toBeVisible();
  await context.close();
});
