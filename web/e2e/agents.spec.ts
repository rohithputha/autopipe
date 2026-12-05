// Agentic research in the UI, with the scripted demo agents (AUTOPIPE_AGENT_PLATFORM=scripted-demo, not Claude):
// create an agentic run -> Gate 1 -> agents board -> answer a question -> steer an agent in its thread ->
// raise a paused agent's budget -> Gate 2 shows hidden test scores.
import { expect, test } from "@playwright/test";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

const EXAMPLE = path.resolve(__dirname, "../../examples/shelf_gap_detection");

// E2E_SHOTS=<dir> saves screenshots of each step (for reviewing the UI)
async function shot(page: import("@playwright/test").Page, name: string) {
  if (process.env.E2E_SHOTS) await page.screenshot({ path: path.join(process.env.E2E_SHOTS, `${name}.png`), fullPage: true });
}

test("agents: board, questions, steering, budget raise", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  const dataDir = path.join(EXAMPLE, "data");
  const files = readdirSync(dataDir).filter((f) => f.endsWith(".jpg")).sort().map((f) => path.join(dataDir, f));

  await page.goto("/");
  // the server runs scripted demo agents, and the top bar says so
  await expect(page.getByTestId("claude-account")).toContainText("Demo agents (not Claude)");
  await page.getByTestId("description").fill("Find every empty facing on store shelf photos (agentic research).");
  await page.getByTestId("file-input").setInputFiles(files);
  await page.getByTestId("task-spec").fill(readFileSync(path.join(EXAMPLE, "task_spec.yaml"), "utf8"));
  await page.getByTestId("gate-mode").selectOption("human");
  await page.getByTestId("research-mode").selectOption("agentic");
  await page.getByTestId("agent-budget").fill("2");
  await page.getByTestId("submit-run").click();
  await page.waitForURL(/\/runs\/run_[a-z0-9]+$/, { timeout: 60_000 });
  const runUrl = page.url();
  const runPage = page.getByTestId("run-page");

  // Gate 1 as in the catalog flow
  await expect(page.getByTestId("gate1")).toBeVisible({ timeout: 180_000 });
  await page.getByTestId("accept-all").click();
  await page.getByTestId("submit-gate1").click();
  await expect(page.getByTestId("gate1-summary")).toBeVisible({ timeout: 30_000 });

  // agents board: the researcher, then one engineer per candidate, marked as scripted
  const board = page.getByTestId("agents-board");
  await expect(board).toBeVisible({ timeout: 60_000 });
  await expect(board.getByTestId("scripted-note")).toBeVisible();
  await expect(page.getByTestId("agent-card")).toHaveCount(4, { timeout: 60_000 });
  await expect(page.getByTestId("split-info")).toContainText("hidden");

  // a question from the steerable engineer lands in "Waiting for you"; answer it with an option
  const decision = page.locator('[data-testid="decision"][data-kind="question"]');
  await expect(decision).toBeVisible({ timeout: 90_000 });
  await expect(decision.getByTestId("decision-text")).toContainText("recall");
  await shot(page, "1-run-question");
  await decision.getByTestId("decision-option").first().click();
  await expect(decision).toHaveCount(0);

  // while agents work, the leaderboard shows dev scores only
  await expect(page.getByTestId("leaderboard-dev-note")).toBeVisible({ timeout: 60_000 });

  // open the steerable agent's thread and send a message
  await page.locator('[data-testid="agent-card"][data-candidate="cand_demo_steerable"]').click();
  const thread = page.getByTestId("agent-thread");
  await expect(thread).toBeVisible();
  await expect(page.getByTestId("thread-answer")).toContainText("recall");
  await expect(page.getByTestId("thread-submission").first()).toBeVisible();
  await expect(page.getByTestId("submission-dev").first()).toContainText("dev");
  await page.getByTestId("steer-text").fill("Focus on narrow gaps between products.");
  await page.getByTestId("send-steer").click();
  const mine = page.locator('[data-testid="thread-user"][data-kind="message"]');
  await expect(mine).toContainText("narrow gaps");
  await expect(mine.getByTestId("receipt")).toContainText("delivered", { timeout: 30_000 });
  await shot(page, "2-thread-steer");
  await expect(page.getByTestId("thread-note").filter({ hasText: "I read your message" })).toBeVisible({ timeout: 30_000 });

  // the agent runs out of budget and asks for more; raise it from the thread page
  const budgetReq = page.locator('[data-testid="decision"][data-kind="budget"]');
  await expect(budgetReq).toBeVisible({ timeout: 60_000 });
  await expect(thread).toHaveAttribute("data-status", "budget_paused");
  await shot(page, "3-thread-budget");
  await budgetReq.getByTestId("raise-budget").click();
  await expect(budgetReq).toHaveCount(0);
  await expect(page.getByTestId("thread-submission")).toHaveCount(2, { timeout: 90_000 });
  await expect(thread).toHaveAttribute("data-status", "finished", { timeout: 60_000 });

  // all engineers done -> Gate 2, where hidden test scores are revealed
  await page.goto(runUrl);
  await expect(runPage).toHaveAttribute("data-state", "awaiting_gate2", { timeout: 120_000 });
  await expect(page.getByTestId("gate2")).toBeVisible();
  await expect(page.getByTestId("leaderboard-dev-note")).toHaveCount(0);
  await expect(page.getByTestId("steer-closed")).toHaveCount(0);
  await shot(page, "4-run-gate2");
});

test("ChatGPT sign-in entry point (does not contact OpenAI)", async ({ page }) => {
  await page.goto("/");
  const btn = page.getByTestId("chatgpt-button");
  await expect(btn).toHaveText(/Continue with ChatGPT/);
  await btn.click();
  const pop = page.getByTestId("chatgpt-pop");
  await expect(pop).toContainText("Use your ChatGPT plan");
  await expect(pop).toContainText("autopipe login --chatgpt");
  await expect(pop.getByTestId("chatgpt-start")).toBeVisible();
  await shot(page, "5-continue-with-chatgpt");
  // agentic research: the provider picker offers ChatGPT, disabled until signed in (demo agents enable both)
  await page.getByTestId("research-mode").selectOption("agentic");
  await expect(page.getByTestId("agent-provider")).toBeVisible();
});
