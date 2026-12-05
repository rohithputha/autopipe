"use client";

import { useEffect, useRef } from "react";

/** Calls `fn` immediately and then every `ms` while `active`; never overlaps calls. */
export function usePoll(fn: () => Promise<void> | void, ms: number, active = true, deps: unknown[] = []) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try { await ref.current(); } catch { /* keep polling */ }
      if (!stopped) timer = setTimeout(tick, ms);
    };
    tick();
    return () => { stopped = true; if (timer) clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ms, active, ...deps]);
}
