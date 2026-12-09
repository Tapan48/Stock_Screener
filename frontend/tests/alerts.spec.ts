import { expect, test } from "@playwright/test";

// Mock signals never change, so the test passes the real socket through and slips in a change.
test("an alert pops up when a signal turns into something to act on", async ({ page }) => {
  let inject: (message: object) => void = () => {};
  const connected = new Promise<void>((resolve) => {
    void page.routeWebSocket("**/ws/live", (ws) => {
      const server = ws.connectToServer();
      server.onMessage((message) => ws.send(message));
      ws.onMessage((message) => server.send(message));
      inject = (message) => ws.send(JSON.stringify(message));
      resolve();
    });
  });

  await page.goto("/");
  const watchlist = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: /^Watchlist/ }) });
  await expect(watchlist.getByRole("radio", { name: "All (7)", exact: true })).toBeVisible();
  await connected;
  // The first load is the starting point, not an alert.
  const alerts = page.getByRole("region", { name: "Signal alerts" });
  await expect(alerts).toHaveCount(0);

  const update = (symbol: string, signal: string, reason: string) =>
    ({ symbol, price: 1234.5, volume: 1, timestamp: new Date().toISOString(), signal, reason });
  inject({
    type: "live_updates",
    data_mode: "mock",
    data: [
      update("TCS", "BUY", "Bounce test: price back above lower band"),
      update("HDFCBANK", "SELL", "Breakdown test: price below lower band"),
      // On the watchlist SELL still reads "Wait", so this one stays quiet.
      update("ITC", "SELL", "Quiet test"),
    ],
  });

  await expect(alerts.getByRole("alert")).toHaveCount(2);
  const tcs = alerts.getByRole("alert").filter({ hasText: "TCS" });
  await expect(tcs).toContainText("Watchlist stock is now");
  await expect(tcs.locator("[data-slot=badge]")).toHaveText("BUY");
  await expect(tcs).toContainText("Bounce test: price back above lower band");
  await expect(alerts.getByRole("alert").filter({ hasText: "HDFCBANK" }).locator("[data-slot=badge]")).toHaveText("SELL");
  await expect(alerts).not.toContainText("ITC");
  await expect(page).toHaveTitle(/^\(2\) /);

  await alerts.getByRole("button", { name: "Dismiss TCS alert" }).click();
  await expect(alerts.getByRole("alert")).toHaveCount(1);
  await expect(page).toHaveTitle(/^\(1\) /);
  await alerts.getByRole("button", { name: "Dismiss HDFCBANK alert" }).click();
  await expect(alerts).toHaveCount(0);
  await expect(page).not.toHaveTitle(/^\(/);

  // The alert links to the stock page.
  inject({ type: "live_updates", data_mode: "mock", data: [update("RELIANCE", "SELL", "Link test")] });
  await alerts.getByRole("link", { name: "RELIANCE" }).click();
  // The first visit to a stock page compiles it in dev mode, which can take a while.
  await expect(page).toHaveURL(/\/stock\/RELIANCE$/, { timeout: 15_000 });
});
