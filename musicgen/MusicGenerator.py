import os

import numpy as np
import scipy
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

processor = None
model = None


def _get_cuda_device_index() -> int:
    raw = os.getenv("GENERATION_CUDA_DEVICE") or os.getenv("LOCAL_RANK") or "0"
    try:
        idx = int(raw)
    except ValueError:
        idx = 0
    if idx < 0:
        idx = 0
    if torch.cuda.is_available() and idx >= torch.cuda.device_count():
        idx = 0
    return idx


def _get_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    return f"cuda:{_get_cuda_device_index()}"


def _load_musicgen():
    global processor, model
    if processor is None or model is None:
        device = _get_device()
        print(f"Loading MusicGen model on {device}...")
        processor = AutoProcessor.from_pretrained("facebook/musicgen-medium")
        model = MusicgenForConditionalGeneration.from_pretrained(
            "facebook/musicgen-medium",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        ).to(device)
        print("MusicGen model loaded.")


def _generate(inputs: dict, max_new_tokens: int):
    """Run generation with inputs moved to the model's device."""
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return audio_values.cpu()


def _to_wav_array(audio_values):
    # scipy.io.wavfile.write does not support float16 arrays.
    return np.asarray(audio_values[0, 0].numpy(), dtype=np.float32)


def create_music(theme: str):
    output_base = os.path.join(".", "musicgen", "music", theme)
    os.makedirs(f"{output_base}", exist_ok=True)

    create_intro_music(theme, output_base)
    create_background_music(theme, output_base)
    create_quiz_music(theme, output_base)


def create_intro_music(theme: str, output_base: str):
    output_file = f"{output_base}/intro_music.wav"
    if os.path.exists(output_file):
        print("intro music already exists, skipping")
        return
    _load_musicgen()

    inputs = processor(
        text=[
            f"Create a bright, welcoming musical intro for a children's educational video about {theme}. "
            "The music should be joyful and catchy, using instruments like marimba, ukulele, glockenspiel, "
            "and soft drums. It should build excitement and curiosity, as the video introduces a new vocabulary "
            "category in both English and Arabic. Give it a clear, positive tone that invites young viewers "
            "to learn and have fun."
        ],
        padding=True,
        return_tensors="pt",
    )

    sampling_rate = model.config.audio_encoder.sampling_rate
    audio_values = _generate(inputs, max_new_tokens=500)
    scipy.io.wavfile.write(output_file, rate=sampling_rate, data=_to_wav_array(audio_values))
    print("intro music generated")


def create_background_music(theme: str, output_base: str):
    output_file = f"{output_base}/background_music.wav"
    if os.path.exists(output_file):
        print("background music already exists, skipping")
        return
    _load_musicgen()

    inputs = processor(
        text=[
            f"Create cheerful, light-hearted background music suitable for a children's educational video about {theme}. "
            "The music should be upbeat and playful, featuring gentle instruments like xylophones, ukuleles, bells, "
            "and light percussion. It should maintain a moderate pace to allow clear voiceover narration in both "
            "English and Arabic. The tone should be friendly, engaging, and not too distracting—ideal for keeping "
            "young learners focused and entertained while learning new words."
        ],
        padding=True,
        return_tensors="pt",
    )

    sampling_rate = model.config.audio_encoder.sampling_rate
    audio_values = _generate(inputs, max_new_tokens=1500)
    scipy.io.wavfile.write(output_file, rate=sampling_rate, data=_to_wav_array(audio_values))
    print("background music generated")


def create_quiz_music(theme: str, output_base: str):
    output_file = f"{output_base}/quiz_music.wav"
    if os.path.exists(output_file):
        print("quiz music already exists, skipping")
        return
    _load_musicgen()

    inputs = processor(
        text=[
            f"Create playful, lightly suspenseful background music for a children's vocabulary quiz segment about {theme}. "
            "The music should have a steady rhythm and an upbeat yet focused tone, using instruments like light percussion, "
            "pizzicato strings, xylophone, and soft synths. It should maintain a sense of fun and curiosity, encouraging "
            "kids to think and participate without feeling pressured."
        ],
        padding=True,
        return_tensors="pt",
    )

    sampling_rate = model.config.audio_encoder.sampling_rate
    audio_values = _generate(inputs, max_new_tokens=1500)
    scipy.io.wavfile.write(output_file, rate=sampling_rate, data=_to_wav_array(audio_values))
    print("quiz music generated")
