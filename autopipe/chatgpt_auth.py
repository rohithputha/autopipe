"""Sign in with ChatGPT (decision 0017): lets AutoPipe's agents use the user's ChatGPT plan instead of API billing.

Implements OpenAI's documented subscription-sharing flow for apps (OAuth 2 authorization code + PKCE on a loopback
redirect, with dynamic app registration on first sign-in). AutoPipe has its own registration: it never reuses
another product's OAuth client.

Who may use it: OpenAI allows plan sharing for open-source projects and personal projects that run locally.
Hosted or paid deployments must join OpenAI's waitlist first. Sign-in happens on the machine that runs AutoPipe
(the browser must reach http://127.0.0.1:<port>/auth/callback). For a remote box, sign in locally and copy
$AUTOPIPE_HOME/chatgpt/ over SSH.

Files under $AUTOPIPE_HOME/chatgpt/ (directory 0700, files 0600, written atomically, never logged):
  host_id            persistent per-host id sent as ext_agent_host_id on every sign-in
  registration.json  the client_id OpenAI issued to this AutoPipe install (kept across sign-outs)
  credentials.json   tokens + who signed in
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import html
import json
import os
import secrets
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
DEFAULT_JWKS_URL = f"{ISSUER}/.well-known/jwks.json"
RESOURCE = "https://api.openai.com/v1"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPE = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
REGISTRATION_CLIENT_ID = "dynamic_agent_client"
APP_NAME = "AutoPipe"
CALLBACK_PATH = "/auth/callback"
DEFAULT_PORT = 1455
USAGE_URL = "https://chatgpt.com/settings/usage"
SIGN_IN_COMMAND = "autopipe login --chatgpt"

# refresh errors after which the stored tokens are useless and the user must sign in again
_DEAD_REFRESH = {"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
                 "refresh_token_invalidated", "refresh_token_reused"}


class ChatGPTAuthError(RuntimeError):
    pass


class SignInRequired(ChatGPTAuthError):
    def __init__(self, why: str = "not signed in with ChatGPT"):
        super().__init__(f"{why}: run `{SIGN_IN_COMMAND}` (or use \"Continue with ChatGPT\" in the web UI)")


# ------------------------------------------------------------------------------------------------ small helpers
def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def pkce_pair() -> tuple[str, str]:
    verifier = _b64url(secrets.token_bytes(48))
    return verifier, _b64url(hashlib.sha256(verifier.encode()).digest())


def _write_private(path: Path, data: str) -> None:
    """Atomic owner-only write: temp file created 0600 in the same directory, fsynced, then renamed over."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _error_code(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return f"http_{resp.status_code}"
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return str(err.get("code") or err.get("type") or f"http_{resp.status_code}")
    if isinstance(err, str):
        return err
    return f"http_{resp.status_code}"


@dataclass
class PendingSignIn:
    authorize_url: str
    redirect_uri: str
    state: str
    nonce: str
    verifier: str
    client_id: str  # the id sent on the authorize request
    registering: bool  # first sign-in: OpenAI issues our client_id in the callback
    done: threading.Event = field(default_factory=threading.Event)
    error: str | None = None
    account: dict[str, Any] | None = None
    started_at: float = field(default_factory=time.time)
    _server: ThreadingHTTPServer | None = None

    def close(self) -> None:
        if self._server is not None:
            srv, self._server = self._server, None

            def stop() -> None:
                srv.shutdown()
                srv.server_close()

            threading.Thread(target=stop, daemon=True).start()


class ChatGPTAuth:
    """Sign-in state for one AutoPipe home. Thread-safe; token refreshes are serialised (also across processes,
    where the platform supports file locks)."""

    def __init__(self, home: Path | None = None, transport: httpx.BaseTransport | None = None,
                 open_browser: Callable[[str], Any] | None = None):
        if home is None:
            from autopipe.registry import autopipe_home

            home = autopipe_home()
        self.dir = home / "chatgpt"
        self._transport = transport
        self._open_browser = open_browser
        self._lock = threading.RLock()
        self.pending: PendingSignIn | None = None
        self._discovery: dict[str, Any] | None = None

    # -------------------------------------------------------------------------------------------- storage
    @property
    def creds_path(self) -> Path:
        return self.dir / "credentials.json"

    def _http(self) -> httpx.Client:
        return httpx.Client(transport=self._transport, timeout=30.0, follow_redirects=False)

    def host_id(self) -> str:
        p = self.dir / "host_id"
        try:
            v = p.read_text().strip()
            if v:
                return v
        except OSError:
            pass
        v = str(uuid.uuid4())
        _write_private(p, v)
        return v

    def client_id(self) -> str | None:
        try:
            return str(json.loads((self.dir / "registration.json").read_text())["client_id"]) or None
        except (OSError, ValueError, KeyError):
            return None

    def _save_client_id(self, cid: str) -> None:
        _write_private(self.dir / "registration.json", json.dumps({"client_id": cid, "issuer": ISSUER}))

    def credentials(self) -> dict[str, Any] | None:
        try:
            c = json.loads(self.creds_path.read_text())
        except (OSError, ValueError):
            return None
        return c if isinstance(c, dict) and c.get("refresh_token") else None

    def _save_credentials(self, c: dict[str, Any]) -> None:
        _write_private(self.creds_path, json.dumps(c))

    def _clear_tokens(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self.creds_path.unlink()

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            import fcntl
        except ImportError:  # Windows: in-process lock only
            yield
            return
        fd = os.open(self.dir / ".refresh.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    # -------------------------------------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        """Who is signed in. No token values."""
        c = self.credentials()
        p = self.pending
        pend = bool(p and not p.done.is_set())
        if not c:
            out: dict[str, Any] = {"signed_in": False, "label": "not signed in", "pending": pend,
                                   "how": f"Run `{SIGN_IN_COMMAND}` on the machine that runs AutoPipe, or use "
                                          "\"Continue with ChatGPT\" in the web UI."}
            if p and p.done.is_set() and p.error:
                out["error"] = p.error
            return out
        plan = PLAN_SCOPE in str(c.get("scopes", "")).split()
        return {"signed_in": True, "email": c.get("email") or "", "plan_usage": plan, "pending": pend,
                "label": f"ChatGPT ({c.get('email') or 'signed in'})",
                "usage_url": USAGE_URL,
                **({} if plan else {"warning": "This sign-in did not grant plan usage, so agents cannot use your "
                                               "ChatGPT plan. Sign in again and allow it."})}

    def signed_in(self) -> bool:
        c = self.credentials()
        return bool(c and PLAN_SCOPE in str(c.get("scopes", "")).split())

    # -------------------------------------------------------------------------------------------- sign-in
    def start_sign_in(self, port: int | None = None, open_browser: bool = False) -> PendingSignIn:
        """Start the loopback listener and return the authorize URL the user must open (opened for them when
        `open_browser`). The callback finishes the sign-in by itself; `wait()` blocks until it has."""
        with self._lock:
            if self.pending and not self.pending.done.is_set():
                self.pending.close()
            cid = self.client_id()
            registering = cid is None
            if port is None:
                port = DEFAULT_PORT
            server = self._listen(port, fallback=not registering)
            redirect_uri = f"http://127.0.0.1:{server.server_address[1]}{CALLBACK_PATH}"
            verifier, challenge = pkce_pair()
            state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
            params: dict[str, str] = {
                "response_type": "code", "client_id": cid or REGISTRATION_CLIENT_ID, "redirect_uri": redirect_uri,
                "scope": SCOPE, "resource": RESOURCE, "state": state, "nonce": nonce,
                "code_challenge": challenge, "code_challenge_method": "S256", "ext_agent_host_id": self.host_id(),
            }
            if registering:
                params["agent_name_hint"] = APP_NAME
            else:
                prev = self.credentials() or {}
                if prev.get("id_token"):
                    params["id_token_hint"] = str(prev["id_token"])
                if prev.get("email"):
                    params["login_hint"] = str(prev["email"])
            p = PendingSignIn(f"{AUTHORIZE_URL}?{urlencode(params)}", redirect_uri, state, nonce, verifier,
                              cid or REGISTRATION_CLIENT_ID, registering, _server=server)
            self.pending = p
            server.auth, server.pending = self, p  # type: ignore[attr-defined]
            threading.Thread(target=server.serve_forever, name="chatgpt-oauth-callback", daemon=True).start()
        if open_browser:
            (self._open_browser or _default_browser)(p.authorize_url)
        return p

    def _listen(self, port: int, fallback: bool) -> ThreadingHTTPServer:
        try:
            return ThreadingHTTPServer(("127.0.0.1", port), _CallbackHandler)
        except OSError as e:
            if not fallback:
                raise ChatGPTAuthError(f"port {port} on 127.0.0.1 is busy; the first ChatGPT sign-in needs it. "
                                       "Free it and try again.") from e
            return ThreadingHTTPServer(("127.0.0.1", 0), _CallbackHandler)  # later sign-ins may change port

    def wait(self, timeout: float = 600.0) -> dict[str, Any]:
        p = self.pending
        if p is None:
            raise ChatGPTAuthError("no sign-in in progress")
        if not p.done.wait(timeout):
            p.close()
            raise ChatGPTAuthError("timed out waiting for the browser sign-in")
        if p.error:
            raise ChatGPTAuthError(p.error)
        return self.status()

    def cancel(self) -> None:
        with self._lock:
            if self.pending and not self.pending.done.is_set():
                self.pending.error = "sign-in cancelled"
                self.pending.done.set()
                self.pending.close()

    def handle_callback(self, p: PendingSignIn, query: dict[str, str]) -> None:
        """Validate the redirect and exchange the code. Sets p.error or p.account; always sets p.done."""
        try:
            if p.done.is_set():
                raise ChatGPTAuthError("this sign-in has already finished; start a new one")
            if not hmac.compare_digest(query.get("state", ""), p.state):
                raise ChatGPTAuthError("state mismatch: ignoring this callback")  # not ours: keep waiting
            if query.get("error"):
                desc = query.get("error_description") or query["error"]
                raise _Final("sign-in was cancelled" if query["error"] == "access_denied" else f"sign-in failed: {desc}")
            code, issued = query.get("code", ""), query.get("client_id", "")
            if not code:
                raise _Final("sign-in failed: no authorization code in the callback")
            if p.registering:
                if not issued:
                    raise _Final("OpenAI did not finish registering AutoPipe (no client_id came back); try again")
                cid = issued
            else:
                if issued and issued != p.client_id:
                    raise _Final("the callback named a different app registration; sign-in refused")
                cid = p.client_id
            tokens = self._token_request({"grant_type": "authorization_code", "client_id": cid, "code": code,
                                          "code_verifier": p.verifier, "redirect_uri": p.redirect_uri,
                                          "resource": RESOURCE})
            claims = self.verify_id_token(str(tokens.get("id_token", "")), cid, nonce=p.nonce)
            if p.registering:
                self._save_client_id(cid)
            granted = str(tokens.get("scope") or query.get("scope") or "")
            self._store(tokens, claims, cid, granted)
            p.account = self.status()
        except _Final as e:
            p.error = str(e)
        except ChatGPTAuthError as e:
            if "state mismatch" in str(e) or "already finished" in str(e):
                raise
            p.error = str(e)
        except (httpx.HTTPError, ValueError) as e:
            p.error = f"sign-in failed: {type(e).__name__}: {e}"
        p.done.set()

    def _store(self, tokens: dict[str, Any], claims: dict[str, Any], cid: str, granted: str) -> None:
        now = time.time()
        prev = self.credentials() or {}
        self._save_credentials({
            "email": claims.get("email") or prev.get("email") or "",
            "issuer": ISSUER, "subject": claims.get("sub") or prev.get("subject") or "",
            "client_id": cid, "ext_agent_host_id": self.host_id(),
            "id_token": tokens.get("id_token") or prev.get("id_token") or "",
            "access_token": tokens["access_token"],
            "refresh_token": tokens.get("refresh_token") or prev.get("refresh_token") or "",
            "token_type": tokens.get("token_type") or "Bearer",
            "expires_in": int(tokens.get("expires_in") or 3600),
            "earliest_refresh_at": tokens.get("earliest_refresh_at"),
            "scopes": granted or prev.get("scopes") or "",
            "saved_at": now,
        })

    # -------------------------------------------------------------------------------------------- tokens
    def _token_request(self, form: dict[str, str]) -> dict[str, Any]:
        with self._http() as h:
            r = h.post(TOKEN_URL, data=form, headers={"Accept": "application/json"})
        if r.status_code != 200:
            raise _TokenError(_error_code(r), r.status_code)
        body = r.json()
        if not isinstance(body, dict) or not body.get("access_token"):
            raise ChatGPTAuthError("the token endpoint returned no access token")
        return body

    def discovery(self) -> dict[str, Any]:
        if self._discovery is None:
            try:
                with self._http() as h:
                    r = h.get(DISCOVERY_URL)
                self._discovery = r.json() if r.status_code == 200 else {}
            except (httpx.HTTPError, ValueError):
                self._discovery = {}
        return self._discovery or {}

    def verify_id_token(self, token: str, client_id: str, nonce: str | None) -> dict[str, Any]:
        import jwt

        if not token:
            raise ChatGPTAuthError("no ID token in the sign-in response")
        jwks_url = str(self.discovery().get("jwks_uri") or DEFAULT_JWKS_URL)
        with self._http() as h:
            jwks = h.get(jwks_url).json()
        kid = jwt.get_unverified_header(token).get("kid")
        keys = [k for k in jwt.PyJWKSet.from_dict(jwks).keys if kid is None or k.key_id == kid]
        if not keys:
            raise ChatGPTAuthError("the ID token is signed with an unknown key")
        try:
            claims: dict[str, Any] = jwt.decode(
                token, keys[0], algorithms=["RS256", "ES256", "PS256"], audience=client_id, issuer=ISSUER,
                options={"require": ["exp", "iss", "aud", "sub"]}, leeway=60)
        except jwt.PyJWTError as e:
            raise ChatGPTAuthError(f"the ID token did not verify: {e}") from None
        if nonce is not None and not hmac.compare_digest(str(claims.get("nonce", "")), nonce):
            raise ChatGPTAuthError("the ID token nonce does not match this sign-in")
        return claims

    def access_token(self, min_valid_s: float = 120.0) -> str:
        """A valid access token, refreshed (and rotated) when it is about to expire."""
        c = self.credentials()
        if not c:
            raise SignInRequired()
        if self._fresh(c, min_valid_s):
            return str(c["access_token"])
        return self.refresh(stale=c)

    @staticmethod
    def _fresh(c: dict[str, Any], min_valid_s: float) -> bool:
        return float(c.get("saved_at", 0)) + float(c.get("expires_in", 0)) - time.time() > min_valid_s

    def refresh(self, stale: dict[str, Any] | None = None) -> str:
        with self._lock, self._file_lock():
            c = self.credentials()
            if not c:
                raise SignInRequired()
            if stale is not None and c.get("access_token") != stale.get("access_token") and self._fresh(c, 60):
                return str(c["access_token"])  # another thread/process refreshed while we waited
            ear = c.get("earliest_refresh_at")
            if ear and time.time() < float(ear) and self._fresh(c, 5):
                return str(c["access_token"])
            try:
                tokens = self._token_request({"grant_type": "refresh_token", "client_id": str(c["client_id"]),
                                              "refresh_token": str(c["refresh_token"]), "resource": RESOURCE})
            except _TokenError as e:
                if e.code in _DEAD_REFRESH or e.status in (400, 401):
                    self._clear_tokens()
                    raise SignInRequired("your ChatGPT sign-in has expired") from None
                raise ChatGPTAuthError(f"could not refresh the ChatGPT sign-in ({e.code})") from None
            claims: dict[str, Any] = {}
            if tokens.get("id_token"):
                claims = self.verify_id_token(str(tokens["id_token"]), str(c["client_id"]), nonce=None)
                if c.get("subject") and claims.get("sub") != c["subject"]:
                    self._clear_tokens()
                    raise SignInRequired("the refreshed sign-in belongs to a different account")
            self._store(tokens, claims, str(c["client_id"]), str(tokens.get("scope") or c.get("scopes") or ""))
            return str(tokens["access_token"])

    def sign_out(self) -> None:
        """Revoke the refresh token (best effort) and delete the stored tokens. The app registration is kept."""
        with self._lock, self._file_lock():
            c = self.credentials()
            self._clear_tokens()
        if not c:
            return
        url = self.discovery().get("revocation_endpoint")
        if url:
            with contextlib.suppress(httpx.HTTPError), self._http() as h:
                h.post(str(url), data={"token": str(c["refresh_token"]), "token_type_hint": "refresh_token",
                                       "client_id": str(c["client_id"])})


class _Final(ChatGPTAuthError):
    """A callback outcome that ends the sign-in attempt."""


class _TokenError(ChatGPTAuthError):
    def __init__(self, code: str, status: int):
        super().__init__(code)
        self.code, self.status = code, status


def _default_browser(url: str) -> None:
    import webbrowser

    webbrowser.open(url)


_PAGE = """<!doctype html><meta charset="utf-8"><title>AutoPipe</title>
<body style="font-family:system-ui,sans-serif;max-width:32rem;margin:4rem auto;line-height:1.5">
<h2>{title}</h2><p>{body}</p></body>"""


class _CallbackHandler(BaseHTTPRequestHandler):
    server: Any

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        if u.path != CALLBACK_PATH:
            self._reply(404, "Not found", "")
            return
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        auth: ChatGPTAuth = self.server.auth
        p: PendingSignIn = self.server.pending
        try:
            auth.handle_callback(p, q)
        except ChatGPTAuthError as e:  # not for this attempt: keep listening
            self._reply(400, "Sign-in not completed", html.escape(str(e)))
            return
        if p.error:
            self._reply(400, "Sign-in not completed", html.escape(p.error))
        else:
            who = html.escape(str((p.account or {}).get("email") or "your account"))
            self._reply(200, "Connected to ChatGPT",
                        f"AutoPipe is signed in as {who}. You can close this tab.")
        p.close()

    def _reply(self, code: int, title: str, body: str) -> None:
        data = _PAGE.format(title=title, body=body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # the query holds the code: never log it
        pass


_default: ChatGPTAuth | None = None
_default_lock = threading.Lock()


def default_auth() -> ChatGPTAuth:
    """Process-wide instance for the current AUTOPIPE_HOME."""
    global _default
    from autopipe.registry import autopipe_home

    with _default_lock:
        if _default is None or _default.dir != autopipe_home() / "chatgpt":
            _default = ChatGPTAuth()
        return _default


def login(port: int | None = None, open_browser: bool = True, timeout: float = 600.0) -> int:
    """CLI sign-in: prints the URL, opens the browser, waits for the callback."""
    import sys

    a = default_auth()
    try:
        p = a.start_sign_in(port=port, open_browser=False)
    except ChatGPTAuthError as e:
        print(str(e), file=sys.stderr)
        return 2
    print("Continue with ChatGPT: sign in in your browser. AutoPipe's agents will then use your ChatGPT plan "
          "(Go, Plus, Pro or Business), within its limits and any per-app limit you set in ChatGPT "
          f"(Settings > Usage > App limits). Allowed for personal and open-source local use.\n\n"
          f"If the browser does not open, visit:\n{p.authorize_url}\n", file=sys.stderr)
    if open_browser:
        with contextlib.suppress(Exception):
            _default_browser(p.authorize_url)
    try:
        st = a.wait(timeout)
    except ChatGPTAuthError as e:
        print(str(e), file=sys.stderr)
        return 1
    print(f"Signed in: {st['label']}" + (f"\nWarning: {st['warning']}" if st.get("warning") else ""),
          file=sys.stderr)
    return 0


def logout() -> int:
    default_auth().sign_out()
    return 0
