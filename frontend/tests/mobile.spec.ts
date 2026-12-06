import { expect, Page, test } from "@playwright/test";

// Phone-sized screen (iPhone 13/14).
test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

const sidewaysOverflow = (page: Page) =>
  page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);

test("phone layout shows stock cards without sideways scrolling", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");

  const holdings = page.getByRole("list", { name: "My holdings list" });
  const watchlist = page.getByRole("list", { name: "Watchlist list" });
  await expect(holdings.getByRole("listitem")).toHaveCount(3);
  await expect(watchlist.getByRole("listitem")).toHaveCount(7);
  // Wide tables are replaced by cards on phones.
  await expect(page.locator("table").first()).toBeHidden();

  // A card carries the signal, its reason and the position.
  const sbin = holdings.getByRole("listitem").first();
  await expect(sbin).toContainText("SBIN");
  await expect(sbin).toContainText("SELL");
  await expect(sbin).toContainText("Stalling at upper Bollinger band");
  await expect(sbin).toContainText("Qty");
  await expect(sbin).toContainText("20");
  await expect(watchlist.getByRole("button", { name: "Remove INFY from watchlist" })).toBeVisible();

  // Filters work on cards.
  const holdingsCard = page.locator("[data-slot=card]", { has: page.getByRole("heading", { name: /^My holdings/ }) });
  await holdingsCard.getByRole("radio", { name: "HOLD (2)", exact: true }).click();
  await expect(holdings.getByRole("listitem")).toHaveCount(2);
  await holdingsCard.getByRole("radio", { name: "All (3)", exact: true }).click();
  await expect(holdings.getByRole("listitem")).toHaveCount(3);

  expect(await sidewaysOverflow(page)).toBeLessThanOrEqual(0);

  await holdings.getByRole("link", { name: "SBIN", exact: true }).click();
  await expect(page.getByLabel("SBIN price chart").locator("svg path.recharts-curve").first()).toBeVisible();
  // Stock page on a phone: latest values up top, and the full table (it scrolls sideways in its box).
  await expect(page.getByLabel("Latest values")).toContainText("RSI");
  for (const column of ["Date", "Open", "Close", "Volume", "RSI", "BB Lower"]) {
    await expect(page.getByRole("columnheader", { name: column, exact: true })).toBeVisible();
  }
  expect(await sidewaysOverflow(page)).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});
