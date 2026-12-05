"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ChatGPTStatus } from "@/lib/api";

/** Top-bar "Continue with ChatGPT": lets agentic runs use the user's ChatGPT plan instead of API billing. */
export default function ChatGPTAccount() {
  const [st, setSt] = useState<ChatGPTStatus | null>(null);
  const [demo, setDemo] = useState(false);
  const [open, setOpen] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    const a = await api.authStatus();
    setDemo(a.scripted_demo_agents);
    setSt(a.chatgpt ?? null);
    return a.chatgpt ?? null;
  }, []);

  useEffect(() => { refresh().catch(() => setSt(null)); }, [refresh]);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("click", close);
    return () => document.removeEventListener("click", close);
  }, []);
  useEffect(() => {
    if (!waiting) return;
    const t = setInterval(async () => {
      try {
        const s = await refresh();
        if (s?.signed_in) { setWaiting(false); setUrl(null); }
        else if (s && !s.pending) { setWaiting(false); setError(s.error || "Sign-in did not complete."); }
      } catch { /* keep polling */ }
    }, 1500);
    return () => clearInterval(t);
  }, [waiting, refresh]);

  if (!st) return null;

  async function start() {
    setError(null);
    // open the tab synchronously (popup blockers), then point it at the authorize URL
    const tab = window.open("about:blank", "_blank");
    try {
      const r = await api.chatgptStart();
      setUrl(r.authorize_url);
      if (tab) tab.location.href = r.authorize_url;
      setWaiting(true);
    } catch (e) {
      tab?.close();
      setError((e as Error).message);
    }
  }

  async function cancel() {
    await api.chatgptCancel().catch(() => undefined);
    setWaiting(false); setUrl(null);
    await refresh();
  }

  async function signOut() {
    await api.chatgptLogout();
    await refresh();
  }

  const on = st.signed_in && !!st.plan_usage;
  const label = st.signed_in ? `ChatGPT: ${st.email || "signed in"}` : "Continue with ChatGPT";
  return (
    <div className="account" ref={ref} data-testid="chatgpt-account" data-signed-in={st.signed_in}>
      <button className={`account-btn ${st.signed_in ? "" : "gpt"}`} onClick={() => setOpen((o) => !o)}
        data-testid="chatgpt-button">
        <span className={`dot ${on ? "on" : ""}`} />{waiting ? "Waiting for ChatGPT…" : label}
      </button>
      {open && (
        <div className="account-pop" data-testid="chatgpt-pop">
          {st.signed_in ? (<>
            <p>Agentic runs that choose <strong>ChatGPT</strong> use the plan of <strong>{st.email}</strong>.
              Plan limits apply, and any per-app limit you set in ChatGPT (Settings → Usage → App limits).</p>
            {st.warning && <p className="small warn-text">{st.warning}</p>}
            <div className="row">
              {st.usage_url && <a href={st.usage_url} target="_blank" rel="noreferrer">Usage and limits ↗</a>}
              <span className="spacer" />
              <button onClick={signOut} data-testid="chatgpt-sign-out">Sign out</button>
            </div>
          </>) : (<>
            <p><strong>Use your ChatGPT plan for AutoPipe&apos;s agents</strong> (Go, Plus, Pro or Business) instead
              of paying per API call.</p>
            {waiting ? (<>
              <p className="small">Finish signing in in the tab that opened.{url && <> If it didn&apos;t open, {" "}
                <a href={url} target="_blank" rel="noreferrer" data-testid="chatgpt-url">open the sign-in page</a>.</>}</p>
              <button onClick={cancel}>Cancel</button>
            </>) : (
              <button className="btn-primary" onClick={start} data-testid="chatgpt-start">Continue with ChatGPT</button>
            )}
            <p className="muted small">Sign-in finishes on this computer (the AutoPipe server must run here). From a
              terminal: <code>{st.sign_in_command}</code>. Allowed for personal and open-source use run locally;
              ChatGPT agents run their commands on this machine (in docker when available).</p>
          </>)}
          {error && <p className="small warn-text" data-testid="chatgpt-error">{error}</p>}
          {demo && <p className="small warn-text">This server runs scripted demo agents
            (AUTOPIPE_AGENT_PLATFORM=scripted-demo): neither Claude nor ChatGPT.</p>}
        </div>
      )}
    </div>
  );
}
