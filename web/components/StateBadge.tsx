import type { RunState } from "@/lib/api";

const CLASS: Partial<Record<RunState, string>> = {
  completed: "ok",
  awaiting_gate1: "warn",
  awaiting_gate2: "warn",
  failed: "bad",
  budget_exceeded: "bad",
  stopped: "gray",
};

export default function StateBadge({ state }: { state: RunState | string }) {
  return (
    <span className={`badge ${CLASS[state as RunState] ?? ""}`} data-testid="state-badge" data-state={state}>
      {state.replace(/_/g, " ")}
    </span>
  );
}
