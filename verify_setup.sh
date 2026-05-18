#!/bin/bash
# Setup and verification script for arab-kids-video project

set -e

echo "=========================================="
echo "KI-ndervideos - Project Setup Verification"
echo "=========================================="
echo ""

# Color codes
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check virtual environment
echo "[1/5] Checking virtual environment..."
if [ -d "venv" ]; then
    echo -e "${GREEN}✓${NC} Virtual environment exists"
else
    echo -e "${RED}✗${NC} Virtual environment not found"
    exit 1
fi

# Activate venv
source venv/bin/activate
echo -e "${GREEN}✓${NC} Virtual environment activated"
echo ""

# Check Python version
echo "[2/5] Checking Python version..."
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
echo "  Python version: $PYTHON_VERSION"
if [[ $PYTHON_VERSION == 3.12* ]] || [[ $PYTHON_VERSION == 3.11* ]]; then
    echo -e "${GREEN}✓${NC} Compatible Python version"
else
    echo -e "${YELLOW}⚠${NC} Untested Python version (expected 3.11+ or 3.12+)"
fi
echo ""

# Check required packages
echo "[3/5] Checking required packages..."
REQUIRED_PACKAGES=("torch" "transformers" "diffusers" "openai" "moviepy" "pydub")

ALL_INSTALLED=true
for package in "${REQUIRED_PACKAGES[@]}"; do
    if python -c "import $package" 2>/dev/null; then
        echo -e "  ${GREEN}✓${NC} $package"
    else
        echo -e "  ${RED}✗${NC} $package MISSING"
        ALL_INSTALLED=false
    fi
done

if [ "$ALL_INSTALLED" = false ]; then
    echo -e "${RED}✗${NC} Some packages missing. Run: pip install -r requirements.txt"
    exit 1
fi
echo -e "${GREEN}✓${NC} All required packages installed"
echo ""

# Check TTS/Audio generation
echo "[4/5] Checking audio generation system..."
if python -c "from qwen_tts import Qwen3TTSModel" 2>/dev/null; then
    echo -e "  ${GREEN}✓${NC} Qwen3TTS available"
    TTS_MODE="Qwen3TTS"
else
    echo -e "  ${RED}✗${NC} Qwen3TTS not available"
    exit 1
fi
echo ""

# Check environment variables
echo "[5/5] Checking configuration..."
if [ -f ".env" ]; then
    echo -e "  ${GREEN}✓${NC} .env file exists"
    if grep -q "OPENAI_API_KEY=" .env && [ "$(grep 'OPENAI_API_KEY=' .env | cut -d'=' -f2)" != "your_openai_api_key_here" ]; then
        echo -e "  ${GREEN}✓${NC} OPENAI_API_KEY configured"
    else
        echo -e "  ${YELLOW}⚠${NC} OPENAI_API_KEY not configured"
    fi
    if grep -q "HF_TOKEN=" .env && [ "$(grep 'HF_TOKEN=' .env | cut -d'=' -f2)" != "your_huggingface_token_here" ]; then
        echo -e "  ${GREEN}✓${NC} HF_TOKEN configured"
    else
        echo -e "  ${YELLOW}⚠${NC} HF_TOKEN not configured"
    fi
else
    echo -e "  ${RED}✗${NC} .env file missing"
fi
echo ""

# Check gated FLUX.2 9B access
echo "[6/6] Checking model access (FLUX.2-klein-9B)..."
if python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
api.model_info("black-forest-labs/FLUX.2-klein-9B")
print("ok")
PY
then
    echo -e "  ${GREEN}✓${NC} FLUX.2-klein-9B access available"
else
    echo -e "  ${RED}✗${NC} FLUX.2-klein-9B access denied or missing token"
fi
echo ""

# Summary
echo "=========================================="
echo "Verification Summary"
echo "=========================================="
echo "Python: $PYTHON_VERSION"
echo "TTS Mode: $TTS_MODE"
echo "Virtual Environment: venv/"
echo "Status: Ready for testing" 
echo ""
echo "Next steps:"
echo "1. Configure API keys in .env (if not done)"
echo "2. Run: python main.py fruits"
echo "=========================================="
