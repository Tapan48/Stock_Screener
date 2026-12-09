import { defineConfig } from "@playwright/test";

// Demo-mode backend shared by two people (each with a password), so the login page, the guarded
// API and keeping each person's portfolio separate are tested
// without changing the other suites (which run as one person with no password).
export default defineConfig({
  testDir: "./tests/login",
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:13002",
    browserName: "chromium",
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: `${process.env.BACKEND_PYTHON || "../.venv/bin/python"} -m uvicorn main:app --app-dir ../backend/app --host 127.0.0.1 --port 18002`,
      url: "http://127.0.0.1:18002/health",
      env: {
        DATA_MODE: "mock", APP_USERS: "tapan,mom", APP_PASSWORD: "", APP_PASSWORD_TAPAN: "test-pass",
        APP_PASSWORD_MOM: "mom-pass", APP_SESSION_SECRET: "e2e-secret",
        FRONTEND_URL: "http://127.0.0.1:13002", KITE_REDIRECT_URL: "http://127.0.0.1:18002/api/auth/kite/callback",
        TELEGRAM_BOT_TOKEN: "", TELEGRAM_CHAT_ID: "", ALLOW_LAN: "",
      },
      reuseExistingServer: false,
      timeout: 60000,
    },
    {
      command: "npm run dev -- --hostname 127.0.0.1 --port 13002",
      url: "http://127.0.0.1:13002",
      env: { NEXT_PUBLIC_API_URL: "http://127.0.0.1:18002", NEXT_TELEMETRY_DISABLED: "1", NEXT_DIST_DIR: ".next-login-e2e" },
      reuseExistingServer: false,
      timeout: 60000,
    },
  ],
});
