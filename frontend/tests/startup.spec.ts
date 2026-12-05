import { expect, test } from "@playwright/test";

test("offline dashboard, holdings and watchlist sections, history periods and socket cleanup", async ({ page, request }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(page.getByText("Sample data · Demo prices and holdings.", { exact: false })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(10);
  // Holdings and watchlist render as separate sections, each ordered by its most actionable signal.
  const holdings = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: "My holdings (3)" }) });
  const watchlist = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: "Watchlist (7)" }) });
  await expect(holdings.locator("tbody tr")).toHaveCount(3);
  await expect(watchlist.locator("tbody tr")).toHaveCount(7);
  await expect(holdings.locator("tbody tr").first()).toContainText("SBIN");
  await expect(holdings.locator("tbody tr").first().locator("td").nth(1)).toHaveText("SELL");
  await expect(watchlist.locator("tbody tr").first()).toContainText("INFY");
  await expect(watchlist.locator("tbody tr").first().locator("td").nth(1)).toHaveText("BUY");
  await expect.poll(async () => (await (await request.get("http://127.0.0.1:18000/health")).json()).websocket_active).toBe(true);
  await page.getByRole("link", { name: "INFY", exact: true }).click();
  await expect(page.getByText("INFY Historical Data", { exact: true })).toBeVisible();
  await expect(page.getByText("Sample data", { exact: false })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(30);
  await expect(page.getByRole("columnheader", { name: "RSI", exact: true })).toBeVisible();
  await expect.poll(async () => (await (await request.get("http://127.0.0.1:18000/health")).json()).websocket_active).toBe(false);
  for (const days of [60, 90, 30]) {
    await page.getByRole("radio", { name: `${days} Days`, exact: true }).click();
    await expect(page.locator("tbody tr")).toHaveCount(days);
  }
  await expect(page.locator("main")).not.toContainText("NaN");
  await page.reload();
  await expect(page.locator("tbody tr")).toHaveCount(30);
  await page.getByRole("link", { name: "Back to Stock List" }).click();
  await expect(page.locator("tbody tr")).toHaveCount(10);
  await page.goto("/stocks/INFY");
  await expect(page).toHaveURL(/\/stock\/INFY$/);
  await expect(page.locator("tbody tr")).toHaveCount(30);
  expect(errors).toEqual([]);
});

test("unknown symbol shows a useful error", async ({ page }) => {
  await page.goto("/stock/UNKNOWN");
  await expect(page.getByText("Stock history not found", { exact: true })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(0);
});

test("API outage shows an error and reconnects when the backend returns", async ({ page }) => {
  await page.route("**/api/stocks/signals", (route) => route.abort());
  await page.routeWebSocket("**/ws/live", (socket) => socket.close());
  await page.goto("/");
  await expect(page.locator("main").getByRole("alert")).toContainText("Unable to load stocks");
  await expect(page.getByText("Stock update connection lost. Reconnecting…")).toBeVisible();
  // Restore HTTP and allow the retrying WebSocket to reach the actual backend.
  await page.unroute("**/api/stocks/signals");
  await page.routeWebSocket("**/ws/live", (socket) => { socket.connectToServer(); });
  await expect(page.locator("tbody tr")).toHaveCount(10, { timeout: 15000 });
  await expect(page.locator("main").getByRole("alert")).toHaveCount(0);
  await expect(page.getByText("Sample data", { exact: false })).toBeVisible();
});
