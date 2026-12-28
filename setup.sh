#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv python install 3.10
uv lock --check
uv sync --locked --python 3.10
bash prepare.sh
