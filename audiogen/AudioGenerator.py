import asyncio
import gc
import json
import os

import soundfile as sf
import torch
from pydub import AudioSegment

_qwen3tts_model = None
# Qwen3-TTS is used for English only (does not support Arabic).
# Arabic is routed through Microsoft Edge TTS (edge-tts).
_ARABIC_TTS_VOICE = "ar-SA-ZariyahNeural"   # female; swap to ar-SA-HamedNeural for male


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


def _get_dtype():
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def _load_qwen3tts_model():
    global _qwen3tts_model
    if _qwen3tts_model is None:
        from qwen_tts import Qwen3TTSModel
        device = _get_device()
        dtype = _get_dtype()
        print(f"Loading Qwen3TTS model on {device}...")
        _qwen3tts_model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            device_map=device,
            dtype=dtype,
        )
        print("Qwen3TTS model loaded.")


def _generate_english_audio(text: str, file_path: str):
    """Generate English speech using Qwen3-TTS."""
    _load_qwen3tts_model()
    wavs, sample_rate = _qwen3tts_model.generate_custom_voice(
        text=text,
        language="English",
        speaker="Ryan",
    )
    sf.write(file_path, wavs[0], sample_rate)


async def _edge_tts_to_wav(text: str, file_path: str):
    """Generate Arabic speech via Microsoft Edge TTS and save as WAV."""
    import edge_tts
    tmp_mp3 = file_path.replace(".wav", "_edgetts_tmp.mp3")
    communicate = edge_tts.Communicate(text, voice=_ARABIC_TTS_VOICE)
    await communicate.save(tmp_mp3)
    audio = AudioSegment.from_mp3(tmp_mp3)
    audio.export(file_path, format="wav")
    os.remove(tmp_mp3)


def _generate_arabic_audio(text: str, file_path: str):
    """Generate Arabic speech using Microsoft Edge TTS (ar-SA-ZariyahNeural)."""
    asyncio.run(_edge_tts_to_wav(text, file_path))


def _generate_audio(text: str, file_path: str, lang_code: str):
    if lang_code == "ar":
        _generate_arabic_audio(text, file_path)
    else:
        _generate_english_audio(text, file_path)


def create_audios(theme: str):
    prompts_path = os.path.join(".", "prompts", f"{theme}.json")
    output_base = os.path.join(".", "audiogen", "audios", theme)

    with open(prompts_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    print(f"Audio Generation Mode: Qwen3TTS (EN) + EdgeTTS (AR) on {_get_device()}")

    script = prompts.get("script", {})
    for lang in ["english", "arabic"]:
        lang_code = "en" if lang == "english" else "ar"
        for key in ["intro", "outro", "intro_quiz", "outro_quiz", "quiz_question", "quiz_delimiter"]:
            text = script.get(f"{key}_{lang}")
            if not text:
                continue
            os.makedirs(f"{output_base}/meta", exist_ok=True)
            file_path = f"{output_base}/meta/{key}_{lang_code}.wav"
            if os.path.exists(file_path):
                print(f"  - Skipping existing {key}_{lang_code}.wav")
                continue
            _generate_audio(text, file_path, lang_code)
            print(f"  ✓ Generated {key}_{lang_code}.wav")

    for subject, data in prompts.get(theme, {}).items():
        if subject == "script":
            continue

        eng_script = data.get("english_script", {})
        ar_script = data.get("arabic_script", {})
        output_dir = os.path.join(output_base, subject.lower())
        os.makedirs(output_dir, exist_ok=True)

        for key, text in eng_script.items():
            file_path = os.path.join(output_dir, f"{key}_en.wav")
            if os.path.exists(file_path):
                print(f"  - Skipping existing {subject}/{key}_en.wav")
                continue
            _generate_audio(text, file_path, "en")
            print(f"  ✓ Generated {subject}/{key}_en.wav")

        for key, text in ar_script.items():
            file_path = os.path.join(output_dir, f"{key}_ar.wav")
            if os.path.exists(file_path):
                print(f"  - Skipping existing {subject}/{key}_ar.wav")
                continue
            _generate_audio(text, file_path, "ar")
            print(f"  ✓ Generated {subject}/{key}_ar.wav")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print(f"Audio generation complete for theme: {theme}")
