#!/usr/bin/env bash
# Build the standalone `autopipe` executable into dist/ (one file, for the OS and CPU it is built on).
#   pip install -e ".[llm]" pyinstaller && scripts/build_executable.sh
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(python -c "import autopipe; print(autopipe.__version__)")
os=$(python -c "import platform; print({'Darwin': 'macos'}.get(platform.system(), platform.system().lower()))")
arch=$(python -c "import platform; m = platform.machine().lower(); print({'amd64': 'x86_64', 'aarch64': 'arm64'}.get(m, m))")
name="autopipe-${version}-${os}-${arch}"
pyinstaller --noconfirm --clean --onefile --name autopipe \
  --distpath dist --workpath build/pyinstaller --specpath build/pyinstaller \
  --paths "$PWD" --collect-submodules autopipe --collect-data autopipe \
  --add-data "$PWD/autopipe/research/predict_harness.py:autopipe/research" \
  --add-data "$PWD/autopipe/research/mcp_shim.py:autopipe/research" \
  --collect-submodules uvicorn --collect-submodules sqlalchemy.dialects.sqlite \
  --collect-submodules anthropic \
  --exclude-module pytest --exclude-module mypy --exclude-module ruff --exclude-module matplotlib \
  --exclude-module tkinter --exclude-module torch --exclude-module ultralytics \
  packaging/autopipe_main.py
exe=dist/autopipe
[ -f dist/autopipe.exe ] && exe=dist/autopipe.exe
"$exe" --version
cp "$exe" "dist/${name}${exe##dist/autopipe}"
(cd dist && sha256sum "${name}"* > "${name}.sha256" 2>/dev/null || shasum -a 256 "${name}"* > "${name}.sha256")
echo "built dist/${name}"
