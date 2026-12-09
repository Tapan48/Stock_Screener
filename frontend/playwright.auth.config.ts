import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests/auth",
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:13001",
    browserName: "chromium",
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: `${process.env.BACKEND_PYTHON || "../.venv/bin/python"} -m uvicorn auth_test_server:app --app-dir ../backend/tests --host 127.0.0.1 --port 18001`,
      url: "http://127.0.0.1:18001/health",
      env: {
        DATA_MODE: "live", API_KEY_TAPAN: "test-key", API_SECRET_TAPAN: "test-secret", ACCESS_TOKEN_TAPAN: "",
        FRONTEND_URL: "http://127.0.0.1:13001", KITE_REDIRECT_URL: "http://127.0.0.1:18001/api/auth/kite/callback",
        // Settings from backend/app/.env must not change the test server.
        TELEGRAM_BOT_TOKEN: "", TELEGRAM_CHAT_ID: "", APP_PASSWORD: "", APP_USERS: "", ALLOW_LAN: "",
      },
      reuseExistingServer: false,
      timeout: 60000,
    },
    {
      command: "npm run dev -- --hostname 127.0.0.1 --port 13001",
      url: "http://127.0.0.1:13001",
      env: { NEXT_PUBLIC_API_URL: "http://127.0.0.1:18001", NEXT_TELEMETRY_DISABLED: "1", NEXT_DIST_DIR: ".next-auth-e2e" },
      reuseExistingServer: false,
      timeout: 60000,
    },
  ],
});
