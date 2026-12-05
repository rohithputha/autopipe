import { defineConfig, devices } from "@playwright/test";
import { existsSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

const API_PORT = Number(process.env.E2E_API_PORT ?? 8000);
const WEB_PORT = Number(process.env.E2E_WEB_PORT ?? 3000);
const API_URL = `http://localhost:${API_PORT}`;
const REPO = path.resolve(__dirname, "..");

// One fresh AUTOPIPE_HOME per `playwright test` invocation (workers inherit the env of the main process).
process.env.AUTOPIPE_E2E_HOME ??= mkdtempSync(path.join(tmpdir(), "autopipe-e2e-"));

// Use the preinstalled Chromium if Playwright's own browser build is not available.
const PREINSTALLED = "/opt/pw-browsers/chromium";
let executablePath: string | undefined = process.env.PW_CHROMIUM_PATH;
if (!executablePath) {
  try {
    const { chromium } = require("@playwright/test");
    if (!existsSync(chromium.executablePath()) && existsSync(PREINSTALLED)) executablePath = PREINSTALLED;
  } catch {
    if (existsSync(PREINSTALLED)) executablePath = PREINSTALLED;
  }
}

export default defineConfig({
  testDir: "./e2e",
  timeout: 15 * 60_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: `http://localhost:${WEB_PORT}`,
    trace: "off",
    acceptDownloads: true,
    launchOptions: executablePath ? { executablePath } : {},
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `autopipe api --worker --port ${API_PORT}`,
      cwd: REPO,
      url: `${API_URL}/health`,
      // scripted demo agents (not Claude) back the agentic-mode test; catalog runs are unaffected
      env: { AUTOPIPE_HOME: process.env.AUTOPIPE_E2E_HOME!, AUTOPIPE_OFFLINE: "1", AUTOPIPE_AGENT_PLATFORM: "scripted-demo" },
      reuseExistingServer: false,
      timeout: 60_000,
      stdout: "ignore",
      stderr: "pipe",
    },
    {
      command: `npx next build && npx next start -p ${WEB_PORT}`,
      cwd: __dirname,
      url: `http://localhost:${WEB_PORT}`,
      env: { NEXT_PUBLIC_API_URL: API_URL, NEXT_TELEMETRY_DISABLED: "1" },
      reuseExistingServer: false,
      timeout: 240_000,
      stdout: "ignore",
      stderr: "pipe",
    },
  ],
});
