# 0017 Sign in with ChatGPT: agents on the user's ChatGPT plan

**Context.** The user asked for "sign in with ChatGPT" so their ChatGPT subscription pays for agentic research.

**Decision.**
- Implement OpenAI's documented subscription-sharing flow for apps from the docs (not from OpenAI's DevKit code,
  which is under a noncommercial licence): authorization code + PKCE on a loopback redirect
  (`http://127.0.0.1:1455/auth/callback`), dynamic registration on the first sign-in (`dynamic_agent_client`,
  `agent_name_hint=AutoPipe`, a persistent `ext_agent_host_id`), and the issued `oaiapp_...` client id afterwards
  (with `id_token_hint`). AutoPipe never reuses another product's OAuth client.
- ID tokens are verified against the issuer's JWKS (issuer, audience = issued client id, expiry, nonce). Plan usage
  is only on when the grant includes `chatgpt.tokens.use.direct`. Refreshes are serialised (thread lock + file lock),
  refresh tokens rotate, and the dead-refresh errors clear the tokens (the registration is kept). Sign-out revokes.
- Credentials live in `$AUTOPIPE_HOME/chatgpt/` (0700 directory, 0600 files, atomic writes) and are never logged
  or returned by the API.
- `ChatGPTPlatform` implements `AgentPlatform` with a local loop over streamed `POST /v1/responses`
  (`store:false`, full history each call, reasoning items dropped, no unsupported fields). Tools: bash/file tools
  confined to the session workspace, OpenAI-hosted `web_search` (dropped if the service refuses it), and the
  supervisor's custom tools. Commands run in a docker container per session; running them directly on the host
  needs an explicit `AUTOPIPE_CHATGPT_SANDBOX=local`.
- Budgets: plan usage has no dollar price, so sessions report $0 and are capped in model calls. The usage-limit
  error and the call cap both pause the agent with the usual budget question; "allow more" grants another block.
- Runs pick the provider (`agent_provider: claude | chatgpt`); the API endpoints that start or end a ChatGPT
  sign-in only accept requests from the local machine.

**Limits.** OpenAI allows this for personal local use and open-source projects; hosted or paid deployments need
its waitlist. Untested against the live service: tests use fake OAuth/JWKS and Responses SSE endpoints.
