import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  testIgnore: ["**/auth/**", "**/login/**"],
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:13000",
    browserName: "chromium",
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: `${process.env.BACKEND_PYTHON || "../.venv/bin/python"} -m uvicorn main:app --app-dir ../backend/app --host 127.0.0.1 --port 18000`,
      url: "http://127.0.0.1:18000/health",
      env: {
        DATA_MODE: "mock", FRONTEND_URL: "http://127.0.0.1:13000", KITE_REDIRECT_URL: "http://127.0.0.1:18000/api/auth/kite/callback",
        // Settings from backend/app/.env must not change the test server.
        TELEGRAM_BOT_TOKEN: "", TELEGRAM_CHAT_ID: "", APP_PASSWORD: "", APP_USERS: "", ALLOW_LAN: "",
      },
      reuseExistingServer: false,
      timeout: 60000,
    },
    {
      command: "npm run dev -- --hostname 127.0.0.1 --port 13000",
      url: "http://127.0.0.1:13000",
      env: { NEXT_PUBLIC_API_URL: "http://127.0.0.1:18000", NEXT_TELEMETRY_DISABLED: "1", NEXT_DIST_DIR: ".next-e2e" },
      reuseExistingServer: false,
      timeout: 60000,
    },
  ],
});
