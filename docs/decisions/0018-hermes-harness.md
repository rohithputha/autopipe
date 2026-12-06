# 0018 Hermes Agent as a local harness for Claude and ChatGPT agents

**Context.** Agents ran on Claude Managed Agents (Claude) or AutoPipe's own small loop (ChatGPT). The user asked to
run both on the open-source Hermes Agent harness locally.

**Decision.**
- `HermesPlatform(provider)` (`autopipe/research/hermes_platform.py`) implements `AgentPlatform`. Each agent session
  gets its own Hermes profile under AutoPipe's Hermes root (`$AUTOPIPE_HOME/hermes`, never the user's `~/.hermes`)
  and its own gateway (`hermes gateway run --force --external-supervisor`) with the API server on a random loopback
  port and a random key. Runs go through `POST /v1/runs`; the SSE events map to AgentEvents; steering uses
  `/steer`, interrupt uses `/stop`. Closing a session kills the gateway's process group, copies its log to the
  workspace (`hermes-gateway.log`) and deletes the profile (about 12 MB each; `AUTOPIPE_HERMES_KEEP_PROFILES=1`
  keeps them).
- Hermes never holds a real credential. Its only provider is `autopipe`, pointed at AutoPipe's local model proxy
  (`model_proxy.py`, 127.0.0.1) with a per-session key. The proxy forwards Claude calls with the Anthropic SDK's
  own credential chain (`autopipe login` or `ANTHROPIC_API_KEY`) and ChatGPT calls with the user's ChatGPT sign-in
  (decision 0017), reshaped for plan sharing (`store:false`, `stream:true`, unsupported fields, reasoning items
  and item ids dropped). Hermes's environment is scrubbed of keys, external logins are not adopted
  (`auth.adopt_external_logins: false`), its telemetry is off, and Hermes's own Anthropic OAuth and
  `openai-codex` provider (another product's OAuth client) are not used.
- The proxy meters each session: Claude at list price from the response usage (`pricing.py`, an estimate, not a
  bill), ChatGPT in model calls (`AUTOPIPE_CHATGPT_MAX_CALLS`). Over budget, or at the plan's usage limit, it
  refuses further calls and stops the run; the agent pauses with the usual budget question.
- AutoPipe's tools (submit_candidate, ask_human, finish, ...) reach Hermes through a stdlib MCP stdio server
  (`mcp_shim.py`) that forwards each call to the proxy, which hands it to the session's supervisor as a
  `custom_tool_use` event. `tools.tool_search` is off so they are always visible.
- Agents' commands run in Hermes's docker backend with the workspace mounted, or directly on the host only with
  `AUTOPIPE_HERMES_SANDBOX=local`.
- Runs choose `agent_harness: default | managed | hermes | loop`. `default` keeps Managed Agents for Claude, and
  for ChatGPT uses Hermes when it is set up, else the built-in loop. `autopipe hermes-setup` prepares the root once
  (`hermes pm install` without the browser packages, then the `anthropic` extra, which Hermes otherwise installs
  lazily and races on when several agents start together).

**Limits.** Tested against a real Hermes checkout (commit a5180cfb) with scripted fake model endpoints: a ChatGPT
session (terminal, MCP tool, steering), the call cap, a Claude session through Hermes's Anthropic transport, and a
full agentic run. Not tested: the docker backend (no daemon where it was built), real Anthropic or OpenAI models
through the proxy. Hermes now prefers one multiplexing gateway per host; the per-agent gateway relies on `--force`,
which a future Hermes may change.
