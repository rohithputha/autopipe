// M8: create task -> confirm labels (Gate 1) -> leaderboard -> approve (Gate 2) -> report -> export.
import { expect, test } from "@playwright/test";
import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";

const EXAMPLE = path.resolve(__dirname, "../../examples/shelf_gap_detection");

test("create task → confirm labels → leaderboard → export", async ({ page }) => {
  const dataDir = path.join(EXAMPLE, "data");
  const files = readdirSync(dataDir).filter((f) => f.endsWith(".jpg")).sort().map((f) => path.join(dataDir, f));
  expect(files.length).toBe(20);
  const spec = readFileSync(path.join(EXAMPLE, "task_spec.yaml"), "utf8");

  // 1. task form + upload
  await page.goto("/");
  await page.getByTestId("description").fill(
    "Find every empty facing (missing product) on store shelf photos and draw a box around it.");
  await page.getByTestId("file-input").setInputFiles(files);
  await expect(page.getByTestId("file-summary")).toContainText("20 file(s)");
  await page.getByTestId("task-spec").fill(spec);
  await page.getByTestId("gate-mode").selectOption("human");
  await page.getByTestId("submit-run").click();

  await page.waitForURL(/\/runs\/run_[a-z0-9]+$/, { timeout: 60_000 });
  const runPage = page.getByTestId("run-page");
  await expect(runPage).toBeVisible();
  await expect(page.getByTestId("timeline-event").first()).toBeVisible({ timeout: 30_000 });

  // 2. Gate 1: labeling screen
  const gate1 = page.getByTestId("gate1");
  await expect(gate1).toBeVisible({ timeout: 180_000 });
  const cards = page.getByTestId("label-card");
  await expect(cards.first()).toBeVisible();
  expect(await cards.count()).toBeGreaterThan(0);
  // detection items show the image with the auto boxes drawn over it
  await expect(cards.first().getByTestId("media-image")).toBeVisible();
  await expect(cards.first().getByTestId("box-overlay")).toBeVisible({ timeout: 15_000 });

  await page.getByTestId("accept-all").click();
  await expect(page.locator('[data-testid="label-card"][data-action="pending"]')).toHaveCount(0);
  await page.getByTestId("submit-gate1").click();
  await expect(page.getByTestId("gate1-summary")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId("gate1-agreement")).toHaveText("100%");

  // 3. experiments -> Gate 2, with a live leaderboard
  await expect(runPage).toHaveAttribute("data-state", "awaiting_gate2", { timeout: 8 * 60_000 });
  await expect.poll(() => page.getByTestId("leaderboard-row").count(), { timeout: 30_000 }).toBeGreaterThanOrEqual(3);
  const gate2 = page.getByTestId("gate2");
  await expect(gate2).toBeVisible();
  await expect(page.getByTestId("gate2-metrics")).toBeVisible();
  await expect(page.getByTestId("beats-baseline")).toHaveText("beats baseline");

  await page.getByTestId("gate2-note").fill("looks good (e2e)");
  await page.getByTestId("approve-gate2").click();

  // 4. packaging -> completed (export builds wheels; can take a few minutes)
  await expect(runPage).toHaveAttribute("data-state", "completed", { timeout: 10 * 60_000 });

  // 5. report + export download
  await page.getByTestId("open-report").click();
  await expect(page.getByTestId("report")).toContainText("Run Report", { timeout: 30_000 });
  await expect(page.getByTestId("report").locator("table").first()).toBeVisible();

  const [download] = await Promise.all([
    page.waitForEvent("download", { timeout: 5 * 60_000 }),
    page.getByTestId("export-button").click(),
  ]);
  expect(download.suggestedFilename()).toMatch(/_export\.zip$/);
  const saved = test.info().outputPath(download.suggestedFilename());
  await download.saveAs(saved);
  expect(statSync(saved).size).toBeGreaterThan(1000);
});
