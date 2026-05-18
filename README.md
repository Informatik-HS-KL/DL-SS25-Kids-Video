# KI-ndervideos 2.0 (SOTA AI Pipeline)

This project is a fully automated, agentic AI pipeline for generating high-quality, bilingual (English/German) educational videos for children. By simply providing a topic (e.g., "fruits", "animals"), the system autonomously writes scripts, generates consistent 3D images, animates them into videos, synthesizes voiceovers, composes background music, creates custom sing-along jingles, and edits everything together into a final MP4 video.

##  Pipeline Architecture

The system relies on a highly specialized pipeline of State-of-the-Art (SOTA) open-source AI models:

1. **Prompt Factory (GPT-5):** The "brain" of the operation. It generates a detailed JSON blueprint containing vocabulary, translations, TTS scripts, image/video prompts, and custom lyrics for the jingles.
2. **Image Generator (FLUX.2-klein-9B + ChibiCuddle LoRA):** Creates the base images. It uses a custom Safetensors-to-PEFT mapping to fuse the LoRA, ensuring every generated asset adheres strictly to our "Soft 3D Children Style" to maintain visual consistency.
3. **Video Generator (LTX-2.3 + Gemma-3):** Animates the generated images (Image-to-Video). To prevent OOM crashes and chaotic movements, the video generation runs in an isolated subprocess with optimized negative prompts to force calm, child-friendly *idle animations*.
4. **Music & Audio Generator:** 
   - **MusicGen:** Generates thematic ambient background instrumentals.
   - **ACE-Step v1.5 Turbo:** Generates fully synthesized, sung children's jingles (Intro, Quiz, Outro) based on GPT-5's lyrics.
   - **Qwen3-TTS:** Generates natural, emotional bilingual voiceovers (English/German).
5. **Movie Generator (MoviePy & Pillow):** The final compositing step. It stitches all media together, overlays dynamic UI elements (like color-extracted quiz layouts), and uses **Audio Ducking** to smoothly lower the background music when voiceovers or jingles play.

##  Hardware Requirements & Multi-GPU Setup

Video generation (LTX-2.3) is extremely memory-intensive. Therefore, this pipeline enforces a strict **Multi-GPU** isolation architecture:
- **GPU 0 (`cuda:0`):** Handles Text (GPT), Audio (Qwen3), Music (MusicGen/ACE-Step), and Image Generation (FLUX).
- **GPU 2 (`cuda:2`):** Strictly reserved for LTX-2.3 Video generation. The `VideoGenerator.py` spawns an isolated subprocess with `CUDA_VISIBLE_DEVICES="2"` to prevent memory leaks and out-of-memory crashes.

##  Installation

1. **Standard Dependencies:**
```bash
pip install -r requirements.txt
```

2. **Custom Model Repositories:** Several cutting-edge models require installation directly from their GitHub repositories. Run the following commands:
```bash
# FLUX.2 diffusers support
pip install git+https://github.com/huggingface/diffusers.git -U

# LTX-2.3 support
pip install git+https://github.com/Lightricks/LTX-2.git#subdirectory=packages/ltx-core
pip install git+https://github.com/Lightricks/LTX-2.git#subdirectory=packages/ltx-pipelines

# ACE-Step (Jingles) support
pip install git+https://github.com/ace-step/ACE-Step.git
```

3. **Environment Variables:** Create a `.env` file in the root directory:
```env
HF_TOKEN = your_huggingface_token_here
OPENAI_API_KEY = your_openAI_API_key_here
```

##  Usage

### Generating Educational Videos
You can run the main pipeline in two ways:

**1. CLI Mode (Fast Execution):** Pass your topics directly as arguments.
```bash
python main.py fruits animals colors
```

**2. Interactive Mode:** Run the script without arguments to be prompted for the number of videos and their topics.
```bash
python main.py
```
*Outputs: The final rendered videos will be saved in the `moviegen/videos/` directory.*


##  Model Caching (.hugging_cache)

To prevent system drive clutter and avoid re-downloading massive models, the project overrides the default HuggingFace cache path. All models are stored locally in the project directory at `./.hugging_cache/`. 
**Do not delete folders in here**, as the pipeline relies on all of them (FLUX, LTX, Gemma, MusicGen, ACE-Step, Qwen, and the ChibiCuddle LoRA).
