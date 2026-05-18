import os
import random
import scipy
import torch # for GPU acceleration
import gc
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, MusicgenForConditionalGeneration

print("Loading MusicGen model on GPU...")
processor = AutoProcessor.from_pretrained("facebook/musicgen-medium")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-medium").to("cuda")


def create_music(theme: str):
    output_base = os.path.join(".", "musicgen", "music", theme)
    os.makedirs(f"{output_base}", exist_ok=True)

    create_intro_music(theme, output_base)
    create_background_music(theme, output_base)
    create_quiz_music(theme, output_base)

def create_intro_music(theme: str, output_base: str):
    inputs = processor(
    text=[f"""Create a bright, welcoming musical intro for a children's educational video about {theme}. The music should be joyful and catchy, using instruments like marimba, 
          ukulele, glockenspiel, and soft drums. It should build excitement and curiosity, as the video introduces a new vocabulary category in both English and German. 
          Give it a clear, positive tone that invites young viewers to learn and have fun."""],
    padding=True,
    return_tensors="pt",
    ).to("cuda") # GPU usage

    sampling_rate = model.config.audio_encoder.sampling_rate

    audio_values = model.generate(**inputs, max_new_tokens=500)
    scipy.io.wavfile.write(f"{output_base}/intro_music.wav", rate=sampling_rate, data=audio_values[0, 0].cpu().numpy())
    print(f"intro music generated")

def create_background_music(theme: str, output_base: str):
    inputs = processor(
    text=[f"""Create cheerful, light-hearted background music suitable for a children's educational video about {theme}. 
          The music should be upbeat and playful, featuring gentle instruments like xylophones, ukuleles, bells, and light percussion. 
          It should maintain a moderate pace to allow clear voiceover narration in both English and German. The tone should be friendly, 
          engaging, and not too distracting—ideal for keeping young learners focused and entertained while learning new words."""],

    padding=True,
    return_tensors="pt",
    ).to("cuda") # GPU usage

    sampling_rate = model.config.audio_encoder.sampling_rate

    audio_values = model.generate(**inputs, max_new_tokens=1500)
    scipy.io.wavfile.write(f"{output_base}/background_music.wav", rate=sampling_rate, data=audio_values[0, 0].cpu().numpy())
    print(f"backgorund music generated")

def create_quiz_music(theme: str, output_base: str):
    inputs = processor(
    text=[f"""Create playful, lightly suspenseful background music for a children's vocabulary quiz segment about {theme}.
    The music should have a steady rhythm and an upbeat yet focused tone, using instruments like light percussion, pizzicato strings, xylophone, and soft synths.
    It should maintain a sense of fun and curiosity, encouraging kids to think and participate without feeling pressured."""],
    padding=True,
    return_tensors="pt",
    ).to("cuda") # GPU usage

    sampling_rate = model.config.audio_encoder.sampling_rate

    audio_values = model.generate(**inputs, max_new_tokens=1500)
    scipy.io.wavfile.write(f"{output_base}/quiz_music.wav", rate=sampling_rate, data=audio_values[0, 0].cpu().numpy())
    print(f"quiz music generated")


# ACE-Step Jingle Generator
def _build_jingle_tags(jingle_type: str) -> str:
    """ACE-Step v1.5 Turbo Tags — ComfyUI-validiert."""
    # Musical parameters (from ComfyUI) are usually passed as tags to the model
    advanced_music_tags = "120 bpm, 4/4 time signature, C major, en"
    
    base = (
        f"childrens music, acoustic guitar, light piano, kids choir, "
        f"cheerful, upbeat, catchy jingle, folk pop, bright, happy, clear vocals, {advanced_music_tags}"
    )
    if jingle_type == "intro":
        return base + ", welcoming, playful, energetic intro"
    elif jingle_type == "quiz":
        return base + ", curious, encouraging, light suspense, game show feel"
    else:  # outro
        return base + ", triumphant, warm, satisfying, feel-good ending"


# HuggingFace Repo for the correct model
ACE_STEP_REPO = "ACE-Step/acestep-v15-xl-turbo"
# Local cache path in the project directory
ACE_STEP_CACHE = os.path.abspath(
    os.path.join(".", ".hugging_cache", "acestep-v15-xl-turbo")
)

def create_jingles(theme: str, jingle_lyrics: dict):
    """
    Generate 3 thematic jingles using ACE-Step v1.5 via the acestep Python API.

    Args:
        theme:         The video topic (e.g. "flowers", "animals").
        jingle_lyrics: Dict with keys intro_jingle, quiz_jingle, outro_jingle.
                       Comes from PromptFactory.get_jingle_lyrics() — GPT-5 generated,
                       always specific to the theme!
    Output:
        musicgen/music/{theme}/jingle_intro.wav
        musicgen/music/{theme}/jingle_quiz.wav
        musicgen/music/{theme}/jingle_outro.wav
    """
    try:
        from acestep.pipeline_ace_step import ACEStepPipeline
    except ImportError:
        print("[ERROR] 'ace_step' is not installed in the active venv!")
        print("  Please run: pip install git+https://github.com/ace-step/ACE-Step.git")
        return

    # checkpoint_dir=None uses this default path automatically
    checkpoint_dir = os.path.expanduser("~/.cache/ace-step/checkpoints")
    if not os.path.exists(checkpoint_dir):
        checkpoint_dir = None  # Fallback: automatic download
        print("  No local cache found, downloading model from HuggingFace...")
    else:
        print(f"  Using existing model cache: {checkpoint_dir}")

    output_base = os.path.join(".", "musicgen", "music", theme)
    os.makedirs(output_base, exist_ok=True)

    jingle_map = {
        "intro": jingle_lyrics.get("intro_jingle", ""),
        "quiz":  jingle_lyrics.get("quiz_jingle", ""),
        "outro": jingle_lyrics.get("outro_jingle", ""),
    }

    # Check if all 3 already exist
    all_exist = all(
        os.path.exists(os.path.join(output_base, f"jingle_{t}.wav"))
        for t in jingle_map
    )
    if all_exist:
        print(f"All jingles for theme '{theme}' already exist, skipping generation.")
        return

    print(f"Loading ACE-Step v1.5 Turbo pipeline (theme: {theme})...")
    # Model: ACE-Step/acestep-v15-xl-turbo 
    if not os.path.exists(ACE_STEP_CACHE) or not os.listdir(ACE_STEP_CACHE):
        print(f"  Downloading model from HuggingFace to: {ACE_STEP_CACHE}")
        snapshot_download(
            repo_id=ACE_STEP_REPO,
            local_dir=ACE_STEP_CACHE,
        )
    else:
        print(f"  Using project cache: {ACE_STEP_CACHE}")
    pipe = ACEStepPipeline(
        checkpoint_dir=ACE_STEP_CACHE,
        dtype="bfloat16",
        device="cuda:0",
    )

    for jingle_type, lyrics in jingle_map.items():
        output_path = os.path.join(output_base, f"jingle_{jingle_type}.wav")

        if os.path.exists(output_path):
            print(f"  Jingle '{jingle_type}' already exists, skipping.")
            continue

        if not lyrics:
            print(f"  [WARNING] No lyrics for '{jingle_type}' — skipping jingle.")
            continue

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        audio_tags = _build_jingle_tags(jingle_type)
        print(f"  Generating jingle [{jingle_type}] for theme '{theme}'...")
        print(f"  Lyrics preview: {lyrics[:80].replace(chr(10), ' ')}...")

        # Parameters 
        pipe(
            audio_duration=32.0,      # 35s
            prompt=audio_tags,
            lyrics=lyrics,
            infer_step=20, #50
            guidance_scale=10.0, #7.0
            scheduler_type="euler",
            cfg_type="apg",
            omega_scale=10.0,
            manual_seeds=str(random.randint(1, 9999999)),   # Random seed for variety
            guidance_interval=0.5,
            guidance_interval_decay=0.0,
            min_guidance_scale=3.0,
            use_erg_tag=True,
            use_erg_lyric=True,
            use_erg_diffusion=True,
            oss_steps="",
            guidance_scale_text=0.0,
            guidance_scale_lyric=0.0,
            save_path=output_path,
        )
        print(f"  Jingle [{jingle_type}] saved → {output_path}")

    del pipe
    torch.cuda.empty_cache()
    gc.collect()
    print(f"All jingles generated for theme: {theme}")
