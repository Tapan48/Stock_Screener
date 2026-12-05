import { expect, test } from "@playwright/test";

const api = "http://127.0.0.1:18001";

test("Connect Kite, automatic exchange, saved session, expiry and reconnect", async ({ page, request }) => {
  test.setTimeout(60000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(page.getByRole("link", { name: "Connect Kite", exact: true })).toBeVisible();
  expect((await request.get(`${api}/api/stocks/signals`)).status()).toBe(401);
  await expect(page.locator("tbody tr")).toHaveCount(0);
  await page.getByRole("link", { name: "Connect Kite", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Fake Kite login for tests" })).toBeVisible();
  await page.getByRole("link", { name: "Cancel test login" }).click();
  await expect(page.getByText("Kite login was cancelled. You can try again.")).toBeVisible();
  await page.getByRole("link", { name: "Connect Kite", exact: true }).click();
  await page.getByRole("link", { name: "Approve test login" }).click();
  await expect(page.getByText("Kite connected", { exact: true })).toBeVisible({ timeout: 30000 });
  await expect(page.locator("tbody tr")).toHaveCount(10);
  expect(page.url()).not.toContain("request_token");
  expect(page.url()).not.toContain("access_token");
  const status = await (await request.get(`${api}/api/auth/kite/status`)).json();
  expect(status.connected).toBe(true);
  expect(status.expires_at).toBeTruthy();
  expect(JSON.stringify(status)).not.toContain("test-session-token");
  const storedInBrowser = await page.evaluate(() => JSON.stringify([Object.entries(localStorage), Object.entries(sessionStorage), document.cookie]));
  expect(storedInBrowser).not.toContain("test-session-token");
  // Restore from the private saved session without another login.
  expect((await (await request.post(`${api}/test/restore`)).json()).restored).toBe(true);
  await page.reload();
  await expect(page.locator("tbody tr")).toHaveCount(10);
  // Expiry removes the old table and exposes reconnection without a restart.
  await request.post(`${api}/test/expire`);
  await expect(page.getByText("Kite session expired. Reconnect to continue viewing live stocks.")).toBeVisible({ timeout: 10000 });
  await expect(page.locator("tbody tr")).toHaveCount(0);
  expect((await request.get(`${api}/api/stocks/signals`)).status()).toBe(401);
  await page.getByRole("link", { name: "Reconnect Kite", exact: true }).click();
  await page.getByRole("link", { name: "Approve test login" }).click();
  await expect(page.getByText("Kite connected", { exact: true })).toBeVisible({ timeout: 30000 });
  await expect(page.locator("tbody tr")).toHaveCount(10);
  expect(errors).toEqual([]);
});
