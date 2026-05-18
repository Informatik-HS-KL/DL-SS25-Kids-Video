import os
import json
import torch
import soundfile as sf
import gc
from qwen_tts import Qwen3TTSModel

def sanitize_tts_text(text: str) -> str:
    """Rigorously cleans text to prevent auto-regressive TTS hallucinations."""
    if not text:
        return ""
    # Strip dangerous spaces before punctuation
    text = text.replace(" .", ".").replace(" !", "!").replace(" ?", "?").replace(" ,", ",")

    # Convert to comma for a natural pause
    text = text.replace("...", ",").replace("\n", " ")

    # Crush double spaces
    while "  " in text:
        text = text.replace("  ", " ")
    text = text.strip()

    # Force an end token if no punctuation exists
    if text and text[-1] not in [".", "!", "?"]:
        text += "."
    return text

def create_audios(theme: str):
    # Set paths
    prompts_path = os.path.join(".", "prompts", f"{theme}.json")
    output_base = os.path.join(".", "audiogen", "audios", theme)

    # Load JSON
    with open(prompts_path, 'r', encoding='utf-8') as f:
        prompts = json.load(f)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print("Loading Qwen3-TTS model...")
    tts_model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map=device,
        dtype=torch.bfloat16,
    )

    instruct = "Friendly, warm, and enthusiastic early childhood educator. Speaking clearly, with a slightly slower pace and encouraging tone."
    speaker_en = "Aiden"   # English-native speaker from Qwen3-TTS CustomVoice
    speaker_de = "Sohee"   # German-native speaker from Qwen3-TTS CustomVoice

    # Generate intro/outro
    script = prompts.get("script", {})
    for lang in ["english", "german"]:
        qwen_lang = "English" if lang == "english" else "German"
        lang_code = "en" if lang == "english" else "de"

        # Generate meta audio 
        for key in [
            "intro", "outro",
            "intro_quiz", "outro_quiz",
            "quiz_question", "quiz_delimiter",
            "jingle_intro", "jingle_quiz", "jingle_outro", 
        ]:
            text = script.get(f"{key}_{lang}")
            if text:
                text = sanitize_tts_text(text)
                os.makedirs(f"{output_base}/meta", exist_ok=True)
                file_path = f"{output_base}/meta/{key}_{lang_code}.wav"
                
                # Skip if already generated 
                if os.path.exists(file_path):
                    continue
                wavs, sr = tts_model.generate_custom_voice(
                    text=text,
                    language=qwen_lang,
                    speaker=speaker_en if lang == "english" else speaker_de,
                    instruct=instruct
                )
                sf.write(file_path, wavs[0], sr)

    # Generate scripts
    for subject, data in prompts.get(theme, {}).items():
        if subject == "script" or not isinstance(data, dict):
            continue

        eng_script = data.get("english_script", {})
        ger_script = data.get("german_script", {})

        for key, text in eng_script.items():
            text = sanitize_tts_text(text)
            output_dir = os.path.join(output_base, subject.lower())
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"{key}_en.wav")
            
            wavs, sr = tts_model.generate_custom_voice(
                text=text,
                language="English",
                speaker=speaker_en,
                instruct=instruct
            )
            sf.write(file_path, wavs[0], sr)

        for key, text in ger_script.items():
            text = sanitize_tts_text(text)
            output_dir = os.path.join(output_base, subject.lower())
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"{key}_de.wav")
            
            wavs, sr = tts_model.generate_custom_voice(
                text=text,
                language="German",
                speaker=speaker_de,
                instruct=instruct
            )
            sf.write(file_path, wavs[0], sr)
            
    del tts_model
    torch.cuda.empty_cache()
    gc.collect()
    print(f"Audio generation complete for theme: {theme}")

