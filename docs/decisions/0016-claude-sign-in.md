# 0016 Sign in with Claude (browser sign-in) instead of API keys

**Context.** The user asked AutoPipe to use "sign in with Claude", so that their Claude subscription pays for it
instead of an API key.

**Decision.**
- AutoPipe adds no OAuth code of its own. `autopipe login` runs `ant auth login`, which signs in to a Claude
  Console account in the browser and stores a profile under `~/.config/anthropic`. The Anthropic SDK reads that
  profile with no arguments (`anthropic.Anthropic()`), so AutoPipe never handles the token. `autopipe whoami` and
  `GET /auth/status` report which credential the SDK will use, following the SDK's precedence: key, token,
  explicit profile, federation, active profile. Only file existence is checked; secrets are never read.
- Keys (`ANTHROPIC_API_KEY`) still work and stay the right choice for servers and CI.
- The web UI shows the account in the top bar, explains how to sign in, and disables agentic research when the
  server has no credential.

**What this does not do.** It does not use a claude.ai (Pro/Max) login or its usage limits. API usage is never
billed to a claude.ai plan, and Anthropic does not allow third-party apps to offer claude.ai login without
approval. The supported way for a subscription to pay is through API credits: Max, Ultra and Team plans include
monthly API credits that the user links to a Console organization on claude.ai (Settings → Billing). Sign in to
that organization.
