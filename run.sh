#!/usr/bin/env bash
# Plot the saved SPGG paper data.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'HELP'
Usage: bash run.sh [--install] [plotting options]

Default: plot all saved figure sets as PNG/PDF.
  --install  Create .venv and install NumPy/Matplotlib first.

Examples:
  bash run.sh --install
  bash run.sh --figure m1

Set SPGG_PYTHON to an absolute interpreter path or a command name.
All other options are passed to plot_paper_figures.py.
HELP
    exit 0
fi

install_dependencies=false
if [[ "${1:-}" == "--install" ]]; then
    install_dependencies=true
    shift
fi

if [[ -n "${SPGG_PYTHON:-}" ]]; then
    python_bin="$SPGG_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    python_bin="$script_dir/.venv/bin/python"
elif [[ -x .venv/Scripts/python.exe ]]; then
    python_bin="$script_dir/.venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    python_bin=python3
elif command -v python >/dev/null 2>&1; then
    python_bin=python
else
    printf '%s\n' 'Python 3.10 or later is required.' >&2
    exit 1
fi

if ! command -v "$python_bin" >/dev/null 2>&1; then
    printf 'Python interpreter not found: %s\n' "$python_bin" >&2
    exit 1
fi

"$python_bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or later is required.")'

if "$install_dependencies"; then
    if [[ ! -x .venv/bin/python && ! -x .venv/Scripts/python.exe ]]; then
        "$python_bin" -m venv .venv
    fi
    if [[ -x .venv/bin/python ]]; then
        python_bin="$script_dir/.venv/bin/python"
    else
        python_bin="$script_dir/.venv/Scripts/python.exe"
    fi
    "$python_bin" -m pip install -r requirements.txt
fi

if ! "$python_bin" -c 'import importlib.util, sys; missing = [name for name in ("numpy", "matplotlib") if importlib.util.find_spec(name) is None]; sys.exit("Missing dependencies: " + ", ".join(missing) if missing else 0)'; then
    printf '%s\n' 'Install the dependencies with: bash run.sh --install' >&2
    exit 1
fi

exec "$python_bin" plot_paper_figures.py "$@"
