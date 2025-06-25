import os
import scipy
from transformers import AutoProcessor, MusicgenForConditionalGeneration

processor = AutoProcessor.from_pretrained("facebook/musicgen-medium")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-medium")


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
    )

    sampling_rate = model.config.audio_encoder.sampling_rate

    audio_values = model.generate(**inputs, max_new_tokens=500)
    scipy.io.wavfile.write(f"{output_base}/intro_music.wav", rate=sampling_rate, data=audio_values[0, 0].numpy())
    print(f"intro music generated")

def create_background_music(theme: str, output_base: str):

    inputs = processor(
    text=[f"""Create cheerful, light-hearted background music suitable for a children's educational video about {theme}. 
          The music should be upbeat and playful, featuring gentle instruments like xylophones, ukuleles, bells, and light percussion. 
          It should maintain a moderate pace to allow clear voiceover narration in both English and German. The tone should be friendly, 
          engaging, and not too distracting—ideal for keeping young learners focused and entertained while learning new words."""],

    padding=True,
    return_tensors="pt",
    )

    sampling_rate = model.config.audio_encoder.sampling_rate

    audio_values = model.generate(**inputs, max_new_tokens=1500)
    scipy.io.wavfile.write(f"{output_base}/background_music.wav", rate=sampling_rate, data=audio_values[0, 0].numpy())
    print(f"backgorund music generated")

def create_quiz_music(theme: str, output_base: str):

    inputs = processor(
    text=[f"""Create playful, lightly suspenseful background music for a children's vocabulary quiz segment about {theme}.
    The music should have a steady rhythm and an upbeat yet focused tone, using instruments like light percussion, pizzicato strings, xylophone, and soft synths.
    It should maintain a sense of fun and curiosity, encouraging kids to think and participate without feeling pressured."""],
    padding=True,
    return_tensors="pt",
    )

    sampling_rate = model.config.audio_encoder.sampling_rate

    audio_values = model.generate(**inputs, max_new_tokens=1500)
    scipy.io.wavfile.write(f"{output_base}/quiz_music.wav", rate=sampling_rate, data=audio_values[0, 0].numpy())
    print(f"quiz music generated")