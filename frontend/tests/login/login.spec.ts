import { expect, test } from "@playwright/test";

const api = "http://127.0.0.1:18002";

test("password login guards the dashboard, API and live updates", async ({ page, request }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));

  // Without a session the API refuses, and the dashboard sends you to the login page.
  const denied = await request.get(`${api}/api/stocks/signals`);
  expect(denied.status()).toBe(401);
  expect(await denied.json()).toMatchObject({ login_required: true });
  expect(await (await request.get(`${api}/health`)).json()).toEqual({ status: "ok", data_mode: "mock" });

  await page.goto("/");
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.getByRole("heading", { name: "Log in to your dashboard" })).toBeVisible();
  await expect(page.getByText("A personal stock screener: flags SELL signals")).toBeVisible();
  await page.goto("/stock/SBIN");
  await expect(page).toHaveURL(/\/login$/);

  await page.getByLabel("Dashboard password").fill("wrong-pass");
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "Wrong password." })).toBeVisible();

  await page.getByLabel("Dashboard password").fill("test-pass");
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page).toHaveURL(/\/$/);
  const watchlist = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: /^Watchlist/ }) });
  await expect(watchlist.getByRole("radio", { name: "All (7)", exact: true })).toBeVisible();
  // Live updates connect with the session cookie: no connection warning.
  await expect(page.getByText(/connection (lost|unavailable)/i)).toHaveCount(0);
  // The cookie is httpOnly, so page scripts can't read it.
  expect(await page.evaluate(() => document.cookie)).not.toContain("screener_session");
  // Opening the login page while logged in goes back to the dashboard.
  await page.goto("/login");
  await expect(page).toHaveURL(/\/$/);

  await page.getByRole("button", { name: "Log out" }).click();
  await expect(page).toHaveURL(/\/login$/);
  await page.goto("/");
  await expect(page).toHaveURL(/\/login$/);
  expect(errors).toEqual([]);
});
