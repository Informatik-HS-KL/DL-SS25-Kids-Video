import os
import json
import torch
import random
from TTS.api import TTS
import gc

def create_audios(theme: str):
    # Set paths
    prompts_path = os.path.join(".", "prompts", f"{theme}.json")
    output_base = os.path.join(".", "audiogen", "audios", theme)

    # Load JSON
    with open(prompts_path, 'r', encoding='utf-8') as f:
        prompts = json.load(f)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Generate intro/outro using same models as below
    script = prompts.get("script", {})
    for lang in ["english", "german"]:
        lang_code = "en" if lang == "english" else "de"
        # Init TTS per language
        if lang == "english":
            tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
            speaker = "Claribel Dervla"
        else:
            tts = TTS("tts_models/de/thorsten/vits").to(device)
            speaker = None  # No speaker selection for Thorsten/vits

        for key in ["intro", "outro", "intro_quiz", "outro_quiz", "quiz_question", "quiz_delimiter"]:
            text = script.get(f"{key}_{lang}")
            if text:
                os.makedirs(f"{output_base}/meta", exist_ok=True)
                file_path = f"{output_base}/meta/{key}_{lang_code}.wav"
                if lang == "english":
                    tts.tts_to_file(text=text, speaker=speaker, language=lang_code, file_path=file_path, emotion="happy")
                else:
                    tts.tts_to_file(text=text, file_path=file_path, emotion="happy")

    # Generate animal scripts
    for animal, data in prompts.get(theme, {}).items():
        eng_script = data.get("english_script", {})
        ger_script = data.get("german_script", {})

        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        print(f"English speaker: {tts.speakers}")
        for key, text in eng_script.items():
            output_dir = os.path.join(output_base, animal.lower())
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"{key}_en.wav")
            tts.tts_to_file(text=text, speaker="Claribel Dervla", language="en", file_path=file_path, emotion="happy")

        tts = TTS("tts_models/de/thorsten/vits").to(device)
        for key, text in ger_script.items():
            output_dir = os.path.join(output_base, animal.lower())
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"{key}_de.wav")
            tts.tts_to_file(text=text, file_path=file_path, emotion="happy")
            
    torch.cuda.empty_cache()
    gc.collect()
    print(f"Audio generation complete for theme: {theme}")

