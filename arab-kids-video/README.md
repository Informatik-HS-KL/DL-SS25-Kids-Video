# KI-ndervideos - AI-Powered Educational Video Generator

A fully automated video generation pipeline that creates bilingual (German-English) educational videos for preschool children.

## Project Overview

**Purpose:** Generate engaging vocabulary learning videos automatically from topic names.

**Input:** Topic name (e.g., "fruits", "animals", "colors")

**Output:** Final MP4 video with:
- Educational content with 10 vocabulary words
- German + English narration
- Generated images & videos for each word
- Background music
- Interactive quiz section
- Professional layouts with text overlays

## Quick Start

### 1. Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Git

### 2. Setup

```bash
# Clone/open the project directory
cd arab-kids-video

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and add your API keys
# - OPENAI_API_KEY: Get from https://platform.openai.com/account/api-keys
# - HF_TOKEN: Get from https://huggingface.co/settings/tokens
```

### 3. Run

```bash
# Generate video(s) for one or more topics
python main.py fruits
python main.py fruits animals vegetables
```

## Project Structure

- `main.py` - Entry point and orchestrator
- `prompts.py` - GPT-4 prompt generation for vocabulary
- `audiogen/` - Text-to-speech audio generation
- `videogen/` - Image and video generation (FLUX.1, LTX-Video)
- `musicgen/` - Background music generation
- `moviegen/` - Layout templates and final video composition

## Output

Generated files are saved to:
- `prompts/` - JSON vocabulary data
- `audiogen/audios/` - Voiceovers (WAV)
- `videogen/images/` - Generated images (PNG)
- `videogen/videos/` - Generated videos (MP4)
- `musicgen/music/` - Background tracks (WAV)
- `moviegen/layouts/` - Layout templates (PNG)
- `moviegen/videos/` - Final composite videos (MP4)

## Hardware Requirements

- **GPU Memory:** ~12-16GB VRAM (dual GPU setup recommended)
- **Storage:** ~20-30GB per video topic (intermediate + final files)
- **Internet:** Required for API calls and model downloads

## Troubleshooting

### API Keys Not Found
- Ensure `.env` file exists and has valid keys
- Check file permissions on `.env`

### Out of Memory
- Reduce concurrent operations
- Use single GPU mode (edit device configurations in generator files)

### Model Download Issues
- Ensure HuggingFace token is valid
- Check internet connectivity
- Models cache in `.hugging_cache/` directory

## Development Notes

- All paths are relative to project root
- Font files: `moviegen/fonts/Roboto-*.ttf` (included)
- Flag images: `moviegen/img/flags/` (included)
- Cache directory: `.hugging_cache/` (auto-created)

---

For detailed changes and modifications, see `CHANGES.txt`
