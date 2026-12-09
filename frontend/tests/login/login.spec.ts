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

  // Two people share this app, so the login asks for a name too.
  await page.getByLabel("Name").fill("tapan");
  await page.getByLabel("Dashboard password").fill("mom-pass");
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "Wrong name or password." })).toBeVisible();

  await page.getByLabel("Dashboard password").fill("test-pass");
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page).toHaveURL(/\/$/);
  const watchlist = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: /^Watchlist/ }) });
  await expect(watchlist.getByRole("radio", { name: "All (7)", exact: true })).toBeVisible();
  await expect(page.getByText("Logged in as")).toContainText("tapan");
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

test("each person sees only their own portfolio", async ({ browser, playwright }) => {
  // Mom removes a stock from her watchlist through the API, as her dashboard would.
  const momApi = await playwright.request.newContext({ baseURL: api });
  expect((await momApi.post("/api/app-auth/login", { data: { username: "mom", password: "mom-pass" } })).status()).toBe(204);
  expect((await momApi.delete("/api/watchlist/TCS")).status()).toBe(204);

  const logIn = async (name: string, password: string) => {
    const context = await browser.newContext();
    const page = await context.newPage();
    await page.goto("/login");
    await page.getByLabel("Name").fill(name);
    await page.getByLabel("Dashboard password").fill(password);
    await page.getByRole("button", { name: "Log in" }).click();
    await expect(page).toHaveURL(/\/$/);
    return { context, watchlist: page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: /^Watchlist/ }) }) };
  };

  const mom = await logIn("Mom", "mom-pass");
  await expect(mom.watchlist.getByRole("radio", { name: "All (6)", exact: true })).toBeVisible();
  await expect(mom.watchlist.getByRole("link", { name: "TCS", exact: true })).toHaveCount(0);

  // Tapan's watchlist is untouched.
  const tapan = await logIn("tapan", "test-pass");
  await expect(tapan.watchlist.getByRole("radio", { name: "All (7)", exact: true })).toBeVisible();

  // Put Mom's watchlist back so the test can run again.
  expect((await momApi.post("/api/watchlist", { data: { symbol: "TCS" } })).status()).toBe(201);
  await Promise.all([mom.context.close(), tapan.context.close(), momApi.dispose()]);
});
