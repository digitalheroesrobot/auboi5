#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    --setup-gpu) exec /usr/bin/python3 "$SCRIPT_DIR/../reachability/Setup_CUDA.py" ;;
    --repair-gpu) exec /usr/bin/python3 "$SCRIPT_DIR/../reachability/Setup_CUDA.py" --repair ;;
    --check-gpu) exec /usr/bin/python3 "$SCRIPT_DIR/../reachability/Setup_CUDA.py" --check ;;
esac

# ROS, MoveIt and the analysis UI emit UTF-8 diagnostic text even when the
# desktop or terminal inherited an ASCII locale.
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

# Prefer an explicit interpreter, then the active/local app environment.
# A user who installed the application dependencies in system Python does
# not need to recreate a venv. Probe imports before launching the UI.
candidates=()
if [[ -n "${AUBO_APP_PYTHON:-}" ]]; then
    candidates+=("$AUBO_APP_PYTHON")
else
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        candidates+=("$VIRTUAL_ENV/bin/python")
    fi
    candidates+=("$SCRIPT_DIR/venv/bin/python" "$SCRIPT_DIR/.venv/bin/python" /usr/bin/python3 python3)
fi

PYTHON=""
for candidate in "${candidates[@]}"; do
    resolved="$(command -v -- "$candidate" 2>/dev/null || true)"
    if [[ -z "$resolved" || ! -x "$resolved" ]]; then
        continue
    fi
    if diagnostic="$("$resolved" -c 'import numpy, scipy, trimesh, pyvista, pyvistaqt, PySide6, OCP' 2>&1)"; then
        PYTHON="$resolved"
        break
    fi
    echo "[PAINTING APP] $resolved is not ready: $diagnostic" >&2
done

if [[ -z "$PYTHON" ]]; then
    echo "No usable Python interpreter with the painting app dependencies was found." >&2
    echo "Use AUBO_APP_PYTHON=/path/to/python, or create an app virtualenv:" >&2
    echo "  /usr/bin/python3 -m venv \"$SCRIPT_DIR/venv\"" >&2
    echo "  \"$SCRIPT_DIR/venv/bin/python\" -m pip install -r \"$SCRIPT_DIR/requirements.txt\"" >&2
    exit 1
fi

# Share optional CUDA wheels with an ABI-matching GUI, without changing its
# NumPy/SciPy precedence or PYTHONPATH. ROS workers strip this overlay.
if [[ "${AUBO_COMPUTE_BACKEND:-auto}" != "cpu" ]]; then
    mapfile -t cuda_paths < <("$PYTHON" "$SCRIPT_DIR/../reachability/GPU_Environment.py")
    if [[ "${#cuda_paths[@]}" -ge 1 && -n "${cuda_paths[0]}" ]]; then
        export AUBO_GUI_CUDA_SITE="${cuda_paths[0]}"
        export AUBO_GUI_CUDA_LIBS="${cuda_paths[1]:-}"
        if [[ -n "$AUBO_GUI_CUDA_LIBS" ]]; then
            export LD_LIBRARY_PATH="$AUBO_GUI_CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
    fi
fi
echo "[PAINTING APP] Python: $PYTHON"
cd "$SCRIPT_DIR"
exec "$PYTHON" -m app.aubo_main

