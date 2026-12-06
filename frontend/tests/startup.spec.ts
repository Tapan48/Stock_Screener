import { expect, test } from "@playwright/test";

test("offline dashboard, holdings and watchlist filters, watchlist editing, history periods and socket cleanup", async ({ page, request }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(page.getByText("Sample data · Demo prices and holdings.", { exact: false })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(10);
  // Holdings and watchlist render as separate sections, each ordered by its most actionable signal.
  const holdings = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: "My holdings (3)" }) });
  await expect(page.getByRole("heading", { name: "Watchlist (7)" })).toBeVisible();
  const watchlist = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: /^Watchlist \(\d+\)$/ }) });
  await expect(holdings.locator("tbody tr")).toHaveCount(3);
  await expect(watchlist.locator("tbody tr")).toHaveCount(7);
  const rows = (section: typeof holdings) => section.locator("tbody tr");
  const filter = (section: typeof holdings, name: string) => section.getByRole("radio", { name, exact: true });
  // Holdings show position totals and per-row quantity, cost and P&L; the watchlist does not.
  for (const label of ["Invested", "Current value", "Total P&L", "Today's P&L"]) {
    await expect(holdings.getByText(label, { exact: true })).toBeVisible();
  }
  await expect(watchlist.getByText("Total P&L", { exact: true })).toHaveCount(0);
  const cell = (symbol: string, column: string) => {
    const index = ["Symbol", "Signal", "Price", "Qty", "Avg cost", "P&L"].indexOf(column);
    return holdings.locator("tbody tr", { hasText: symbol }).locator("td").nth(index);
  };
  await expect(cell("SBIN", "Qty")).toHaveText("20");
  await expect(cell("RELIANCE", "Avg cost")).toHaveText("₹1,000.00");
  await expect(cell("SBIN", "P&L")).toContainText("+₹");
  await expect(page.locator("main")).not.toContainText("NaN");
  // Holdings: SELL first, BUY reads as "Add more".
  await expect(rows(holdings).first()).toContainText("SBIN");
  await expect(rows(holdings).first().locator("td").nth(1).locator("[data-slot=badge]")).toHaveText("SELL");
  // Each signal explains the rule behind it.
  await expect(rows(holdings).first().locator("td").nth(1)).toContainText("Stalling at upper Bollinger band");
  await expect(filter(holdings, "Add more (0)")).toBeVisible();
  await filter(holdings, "SELL (1)").click();
  await expect(rows(holdings)).toHaveCount(1);
  await filter(holdings, "HOLD (2)").click();
  await expect(rows(holdings)).toHaveCount(2);
  await filter(holdings, "All (3)").click();
  await expect(rows(holdings)).toHaveCount(3);
  // Watchlist: BUY first; HOLD and SELL both read as "Wait".
  await expect(rows(watchlist).first()).toContainText("INFY");
  await filter(watchlist, "BUY (1)").click();
  await expect(rows(watchlist)).toHaveCount(1);
  await expect(rows(watchlist).first().locator("td").nth(1).locator("[data-slot=badge]")).toHaveText("BUY");
  await expect(rows(watchlist).first().locator("td").nth(1)).toContainText("Pullback in uptrend");
  await filter(watchlist, "Wait (6)").click();
  await expect(rows(watchlist)).toHaveCount(6);
  expect(new Set(await rows(watchlist).locator("td:nth-child(2) [data-slot=badge]").allTextContents())).toEqual(new Set(["Wait"]));
  await filter(watchlist, "All (7)").click();
  await expect(rows(watchlist)).toHaveCount(7);
  // Watchlist editing: search suggests stocks, add puts them in the section, remove takes them out.
  const addInput = watchlist.getByLabel("Add stock");
  await addInput.fill("wip");
  await expect(watchlist.locator("#watchlist-matches option[value=WIPRO]")).toHaveCount(1);
  await addInput.fill("WIPRO");
  await watchlist.getByRole("button", { name: "Add", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Watchlist (8)" })).toBeVisible();
  await expect(rows(watchlist).filter({ hasText: "WIPRO" })).toHaveCount(1);
  await expect(addInput).toHaveValue("");
  await addInput.fill("SBIN");
  await watchlist.getByRole("button", { name: "Add", exact: true }).click();
  await expect(watchlist.getByText("SBIN is already in your holdings.")).toBeVisible();
  await addInput.fill("");
  await watchlist.getByRole("button", { name: "Remove WIPRO from watchlist" }).click();
  await expect(page.getByRole("heading", { name: "Watchlist (7)" })).toBeVisible();
  await expect(rows(watchlist).filter({ hasText: "WIPRO" })).toHaveCount(0);
  await expect.poll(async () => (await (await request.get("http://127.0.0.1:18000/health")).json()).websocket_active).toBe(true);
  await page.getByRole("link", { name: "INFY", exact: true }).click();
  await expect(page.getByText("INFY Historical Data", { exact: true })).toBeVisible();
  await expect(page.getByText("Sample data", { exact: false })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(30);
  await expect(page.getByRole("columnheader", { name: "RSI", exact: true })).toBeVisible();
  // Price (with MA44 and Bollinger band) and RSI charts sit above the table.
  for (const chart of ["INFY price chart", "INFY RSI chart"]) {
    await expect(page.getByLabel(chart).locator("svg path.recharts-curve").first()).toBeVisible();
  }
  await expect(page.getByLabel("INFY price chart")).toContainText("Bollinger band");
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
