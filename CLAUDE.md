# AutoPipe — notes for coding agents

`SPEC.md` is the source of truth. Read it, and the README of the module you touch, before changing code.
Design decisions not covered by the spec live in `docs/decisions/` — add one (a few lines) when you make one.

Rules (SPEC §12):
- Type hints on every public function; every contract is a Pydantic model (`autopipe/contracts/`).
- No model names in blocks: use the registry (`registry://name@version`, `autopipe/registry/models.yaml`).
- New block or metric ⇒ unit test + fixture + entry in `autopipe/blocks/README.md` (`python scripts/gen_blocks_readme.py`).
- Long work goes through `JobBackend` (`autopipe/runner/`), never in platform API handlers.
- Log every experiment, failed ones included, with the reason. Never touch a frozen eval set.
- Fixtures stay tiny (<5 MB each); regenerate with `python scripts/make_fixtures.py`.

Checks before you finish:
```bash
ruff check autopipe tests scripts && mypy autopipe
pytest -m "not slow and not docker"     # fast suite (~1 min)
pytest -m slow                          # end-to-end runs (M3/M4/M6), a few minutes
pytest -m docker                        # needs a docker daemon (M7 + docker backend)
cd web && npm run e2e                   # Playwright (M8)
```
Tests force `AUTOPIPE_OFFLINE=1` and a throwaway `AUTOPIPE_HOME`; agents use their offline policies there.
