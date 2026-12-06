"use client";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { fetchSession, login } from "@/lib/api";
import { LineChart, Lock } from "lucide-react";
import { useRouter } from "next/navigation";
import { FormEvent, useEffect, useState } from "react";

export default function LoginPage() {
  const router = useRouter();
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  // Already logged in, or no password set: go straight to the dashboard.
  useEffect(() => {
    const controller = new AbortController();
    fetchSession(controller.signal)
      .then((session) => {
        if (!session.required || session.authenticated) router.replace("/");
      })
      .catch(() => {});
    return () => controller.abort();
  }, [router]);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await login(password);
      router.replace("/");
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Login failed. Try again.");
      setPassword("");
      setBusy(false);
    }
  };

  return (
    <main className="flex min-h-svh items-center justify-center px-4 py-10">
      <Card className="w-full max-w-sm">
        <CardHeader className="space-y-3">
          <div className="flex items-center gap-2 text-blue-400">
            <LineChart className="h-6 w-6" aria-hidden />
            <span className="text-sm font-medium tracking-wide uppercase">Stock Screener</span>
          </div>
          <h1 className="text-xl font-semibold leading-none">Log in to your dashboard</h1>
          <p className="text-sm leading-relaxed text-muted-foreground">
            A personal stock screener: flags SELL signals on holdings and BUY signals on a watchlist using
            RSI, the 44-day moving average and Bollinger Bands, with live updates, plain-English reasons
            and Telegram alerts.
          </p>
          {/* Says plainly what this is, so nobody mistakes it for a broker's login page. */}
          <p className="text-xs leading-relaxed text-muted-foreground">
            Private dashboard for one user. This is not a broker login: never enter a broker or bank
            password here.
          </p>
        </CardHeader>
        <CardContent>
          <form onSubmit={submit} className="space-y-3">
            <label htmlFor="password" className="block text-sm font-medium">Dashboard password</label>
            <input
              id="password"
              type="password"
              autoComplete="current-password"
              autoFocus
              required
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              className="w-full rounded-md border bg-background px-3 py-2 text-base outline-none focus:ring-2 focus:ring-blue-500/50"
            />
            {error && <p role="alert" className="text-sm text-red-400">{error}</p>}
            <Button type="submit" className="w-full" disabled={busy || !password}>
              <Lock className="h-4 w-4" aria-hidden />
              {busy ? "Logging in…" : "Log in"}
            </Button>
          </form>
        </CardContent>
      </Card>
    </main>
  );
}
