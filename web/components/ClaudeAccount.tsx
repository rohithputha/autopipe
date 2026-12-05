"use client";

import { useEffect, useRef, useState } from "react";
import { api, AuthStatus } from "@/lib/api";

/** Top-bar indicator: which Claude account the AutoPipe server uses, and how to sign in. */
export default function ClaudeAccount() {
  const [st, setSt] = useState<AuthStatus | null>(null);
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => { api.authStatus().then(setSt).catch(() => setSt(null)); }, []);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("click", close);
    return () => document.removeEventListener("click", close);
  }, []);
  if (!st) return null;

  const label = st.scripted_demo_agents ? "Demo agents (not Claude)"
    : st.signed_in ? `Claude: ${st.method === "profile" ? `signed in${st.profile && st.profile !== "default" ? ` (${st.profile})` : ""}` : st.label}`
      : "Sign in with Claude";
  return (
    <div className="account" ref={ref} data-testid="claude-account" data-signed-in={st.signed_in}>
      <button className={`account-btn ${st.signed_in || st.scripted_demo_agents ? "" : "cta"}`}
        onClick={() => setOpen((o) => !o)}>
        <span className={`dot ${st.signed_in && !st.offline ? "on" : ""}`} />{label}
      </button>
      {open && (
        <div className="account-pop" data-testid="account-pop">
          {st.signed_in ? (
            <p>The AutoPipe server uses <strong>{st.label}</strong>. Agent work is billed to that Console
              organization.</p>
          ) : (
            <>
              <p><strong>Sign in with your Claude Console account.</strong> There is no API key to create or paste.
                On the machine that runs the AutoPipe server, run:</p>
              <pre data-testid="sign-in-command">{st.sign_in_command}</pre>
              <p className="muted small">It opens your browser. Then reload this page. Servers and CI can set
                ANTHROPIC_API_KEY instead.</p>
            </>
          )}
          <p className="muted small">Using your Claude plan: Max, Ultra and Team plans include monthly API credits.
            On claude.ai, under Settings → Billing, link them to the Console organization you sign in with. Pro
            and Free plans don&apos;t include API credits, and a claude.ai login itself can&apos;t be used by
            other apps such as AutoPipe.</p>
          {st.offline && <p className="small warn-text">The server runs with AUTOPIPE_OFFLINE=1: agents use their
            offline policies and agentic research is off.</p>}
          {st.scripted_demo_agents && <p className="small warn-text">Agentic runs use scripted demo agents
            (AUTOPIPE_AGENT_PLATFORM=scripted-demo), not Claude.</p>}
        </div>
      )}
    </div>
  );
}
