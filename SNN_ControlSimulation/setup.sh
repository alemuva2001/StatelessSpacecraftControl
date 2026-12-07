#!/bin/zsh
# SNN Satellite Controller environment setup (macOS / zsh).
# Usage: source setup.sh

# Project root directory containing .venv
PROJECT_ROOT="$(cd "$(dirname "${(%):-%x}")" && pwd)"

# Directory containing the derivative SNN Python module
SNN_MODULE_DIR="$PROJECT_ROOT/SNN/Derivative"

# Preferred MATLAB installation path
MATLAB_APP="/Applications/MATLAB_R2024b.app"

echo ""
echo "SNN Satellite Controller - Environment Setup"

# 1. Activate the Python virtual environment
echo ""
echo "[1/3] Activating virtual environment..."
source "$PROJECT_ROOT/.venv/bin/activate" || {
    echo "ERROR: .venv not found at $PROJECT_ROOT"
    echo "Create it with: python3 -m venv $PROJECT_ROOT/.venv && pip install torch snntorch"
    return 1
}
echo "OK - $(which python3)"

# 2. Verify required Python packages
echo ""
echo "[2/3] Checking dependencies..."
python3 -c "
import torch, snntorch
print(f'PyTorch  {torch.__version__}')
print(f'snntorch {snntorch.__version__}')
" || {
    echo "ERROR: Missing required packages (torch, snntorch)."
    return 1
}

# 3. Print MATLAB Python environment configuration commands
PYTHON_EXEC=$(which python3)
echo ""
echo "[3/3] Environment ready."
echo ""
echo "Run once in the MATLAB Command Window:"
echo "  pyenv('Version', '$PYTHON_EXEC')"
echo ""
echo "Model InitFcn callback:"
echo "  insert(py.sys.path, int32(0), '$SNN_MODULE_DIR');"
echo "  py.importlib.reload(py.importlib.import_module('snn_controller'));"
echo "  py.snn_controller.controller_interface.reset_memory();"
echo ""

# 4. Launch MATLAB
echo "Launching MATLAB..."
if [ -d "$MATLAB_APP" ]; then
    open "$MATLAB_APP"
else
    MATLAB_FOUND=$(ls /Applications/ 2>/dev/null | grep -i "^MATLAB" | head -1)
    if [ -n "$MATLAB_FOUND" ]; then
        echo "Found: $MATLAB_FOUND"
        open "/Applications/$MATLAB_FOUND"
    else
        echo "WARNING: MATLAB not found in /Applications. Open it manually."
    fi
fi
