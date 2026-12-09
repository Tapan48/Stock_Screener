"use client";

import { createContext, useContext, useEffect, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { LogOut } from "lucide-react";
import { AppSession, fetchKiteStatus, fetchSession, KiteStatus, logout } from "@/lib/api";

const ConnectionContext = createContext<(status: KiteStatus) => void>(() => {});
export const useKiteStatusUpdate = () => useContext(ConnectionContext);

const outcomes: Record<string, string> = {
  denied: "Kite login was cancelled. You can try again.",
  invalid_state: "This login link expired or belongs to another browser. Click Connect Kite to start again.",
  failed: "Kite login could not be completed. Please try again.",
  not_configured: "Enable live mode and configure your Kite API key and secret first.",
  storage_error: "The backend could not save your Kite session. Check that its session folder is writable, then reconnect.",
  data_error: "Kite login succeeded, but stock data could not be loaded. Reconnect to retry.",
  busy: "Too many login attempts. Please wait a few minutes and try again.",
};

const LOCAL_NAMES = new Set(["localhost", "127.0.0.1", "[::1]"]);
const sameMachine = (a: string, b: string) => a === b || (LOCAL_NAMES.has(a) && LOCAL_NAMES.has(b));

export function KiteConnection({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = useState<KiteStatus | null>(null);
  const [error, setError] = useState(false);
  const [notice, setNotice] = useState("");
  // Kite redirects back to the Mac's localhost, so logging in only works on the Mac itself.
  const [loginHost, setLoginHost] = useState(true);
  const [session, setSession] = useState<AppSession | null>(null);
  const router = useRouter();
  const onLoginPage = usePathname() === "/login";

  useEffect(() => {
    if (onLoginPage) return;
    const url = new URL(window.location.href);
    const outcome = url.searchParams.get("kite_auth");
    if (outcome) {
      setNotice(outcomes[outcome] || "");
      url.searchParams.delete("kite_auth");
      window.history.replaceState(window.history.state, "", url);
    }
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await fetchKiteStatus(controller.signal);
        if (!controller.signal.aborted) {
          setStatus(next);
          setError(false);
          setLoginHost(sameMachine(new URL(next.login_url).hostname, window.location.hostname));
        }
      } catch {
        if (!controller.signal.aborted) setError(true);
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, 5000);
      }
    };
    // With a password set (APP_PASSWORD), check the app login before anything else.
    fetchSession(controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return;
        setSession(next);
        if (next.required && !next.authenticated) router.replace("/login");
        else poll();
      })
      .catch(() => {
        if (!controller.signal.aborted) poll();
      });
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [onLoginPage, router]);

  if (onLoginPage) return <>{children}</>;

  const signOut = async () => {
    await logout().catch(() => {});
    router.replace("/login");
  };

  let description = "Checking Kite connection…";
  if (error) description = "Backend unavailable. Start the backend; this page will retry automatically.";
  else if (status?.status === "mock") description = "Demo mode · Kite is not connected. Set DATA_MODE=live on the backend to connect your account.";
  else if (status?.status === "not_configured") description = "Kite setup needed. Add your API key and secret to backend/app/.env, then restart the backend.";
  else if (status?.status === "expired") description = "Kite session expired. Reconnect to continue viewing live stocks.";
  else if (status?.status === "error") description = "Could not restore the Kite session. Connect Kite again.";
  else if (status?.connected) description = status.data_error
    ? "Kite connected, but stock data could not be loaded. Reconnect to retry."
    : status.data_ready ? "Kite connected" : "Kite connected · Loading stock data…";
  else if (status) description = "Connect Kite to load your holdings and live stock data.";

  return (
    <ConnectionContext.Provider value={setStatus}>
      <section aria-label="Kite connection" className="container mx-auto px-3 pt-3 sm:px-4 sm:pt-4">
        <div className="rounded-md border bg-card p-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <p role="status" className="font-medium">{description}</p>
            {!error && status?.connected && status.expires_at && (
              <p className="text-sm text-muted-foreground">
                Session expires {new Date(status.expires_at).toLocaleString("en-IN", { timeZone: "Asia/Kolkata" })} IST. Login again after expiry.
              </p>
            )}
            {notice && <p role="alert" className="mt-2 text-sm text-amber-300">{notice}</p>}
          </div>
          {!error && status?.can_connect && !loginHost && (
            <p className="text-sm text-muted-foreground">
              {status.connected ? "To reconnect Kite" : "To connect Kite"}, use the dashboard on your Mac, then refresh this page.
            </p>
          )}
          <div className="flex flex-wrap items-center gap-2">
            {!error && status?.can_connect && loginHost && (
              <a href={status.login_url} className="rounded-md bg-blue-600 px-4 py-2 text-white hover:bg-blue-500">
                {status.connected || status.status === "expired" ? "Reconnect Kite" : "Connect Kite"}
              </a>
            )}
            {session?.multi_user && session.user && (
              <span className="text-sm text-muted-foreground">
                Logged in as <span className="font-medium text-foreground capitalize">{session.user}</span>
              </span>
            )}
            {session?.required && (
              <button
                type="button"
                onClick={signOut}
                className="inline-flex items-center gap-1.5 rounded-md border px-3 py-2 text-sm text-muted-foreground hover:bg-muted hover:text-foreground"
              >
                <LogOut className="h-4 w-4" aria-hidden />
                Log out
              </button>
            )}
          </div>
        </div>
      </section>
      {status?.data_ready && children}
    </ConnectionContext.Provider>
  );
}
