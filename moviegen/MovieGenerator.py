import os
import re
from moviepy.editor import VideoFileClip, ImageClip, CompositeVideoClip, concatenate_videoclips, AudioFileClip, CompositeAudioClip
from PIL import Image
if not hasattr(Image, 'ANTIALIAS'):
    Image.ANTIALIAS = Image.Resampling.LANCZOS
import numpy as np
from pydub import AudioSegment

OUTPUT_DIR = os.path.join(".", "moviegen", "videos")
LAYOUTS_DIR = os.path.join(".", "moviegen", "layouts")
AUDIO_DIR = os.path.join(".", "audiogen", "audios")
MUSIC_DIR = os.path.join(".", "musicgen", "music")
VIDEO_DIR = os.path.join(".", "videogen", "videos")
IMAGE_DIR = os.path.join(".", "videogen", "images")
# OUTPUT_VIDEO = "final_video.mp4"

# Video/Quiz-Platzhalterpositionen (in % vom Bild)
# VIDEO_BOX_REL = (0.2275, 0.12, 0.1, 0.1)  # x, y, w, h
IMAGE_BOX_REL = (0.223, 0.11635, 0.555, 0.555)
DURATION_DEFAULT = 3
DURATION_VIDEO = 3

QUIZ_COUNTER = 1

def extend_audio_with_silence(audio_path, prepend_ms=1000, append_ms=1000):
    """
    Extend the given audio by adding silence at the beginning and/or end.

    Args:
        audio_path (str): Path to the original WAV file.
        prepend_ms (int): Duration of silence to add at the beginning (in ms).
        append_ms (int): Duration of silence to add at the end (in ms).

    Returns:
        str: Path to the new audio file with silence added.
    """
    sound = AudioSegment.from_file(audio_path, format="wav")
    silence_start = AudioSegment.silent(duration=prepend_ms)
    silence_end = AudioSegment.silent(duration=append_ms)
    extended = silence_start + sound + silence_end

    extended_path = audio_path.replace(".wav", "_extended.wav")
    extended.export(extended_path, format="wav")
    return extended_path

def get_insert_area(img_path, box_type="video"):
    """Berechnet Pixel-Koordinaten des Boxbereichs."""
    img = Image.open(img_path)
    w, h = img.size

    
    rel = IMAGE_BOX_REL

    x = int(w * rel[0])
    y = int(h * rel[1])
    w_box = int(w * rel[2])
    h_box = int(h * rel[3])
    return x, y, x + w_box, y + h_box

def insert_media_on_image(base_image_path, media_path, duration, box_type="video"):
    background_img = Image.open(base_image_path).convert("RGB")
    bg_array = np.array(background_img)
    background = ImageClip(bg_array).set_duration(duration)

    x1, y1, x2, y2 = get_insert_area(base_image_path, box_type)
    box_w, box_h = x2 - x1, y2 - y1

    if media_path.endswith(".mp4"):
        video_clip = VideoFileClip(media_path)
        loop_count = int(np.ceil(duration / video_clip.duration))
        looped_video = concatenate_videoclips([video_clip] * loop_count).subclip(0, duration)
        media = looped_video.resize(newsize=(box_w, box_h))
    else:
        pil_img = Image.open(media_path).convert("RGB")
        aspect = pil_img.width / pil_img.height
        new_width = int(box_h * aspect)
        pil_img_resized = pil_img.resize((new_width, box_h), Image.LANCZOS)
        img_array = np.array(pil_img_resized)
        media = ImageClip(img_array).set_duration(duration)

    media = media.set_position((x1, y1))
    return CompositeVideoClip([background, media])


def make_clip(image_path, theme, max_quiz_number):
    global QUIZ_COUNTER
    filename = os.path.basename(image_path)
    print("Processing:", filename)

    audioclip_de = None
    audioclip_en = None

    def build_text_clip(audio_de, audio_en):
        duration_de = audio_de.duration
        duration_en = audio_en.duration
        base_clip = ImageClip(image_path).set_duration(duration_de)
        return concatenate_videoclips([
            base_clip.set_audio(audio_de),
            base_clip.set_duration(duration_en).set_audio(audio_en)
        ], method="compose")

    # Welcome / Outro handling
    if "welcome" in filename:
        audio_path_de = os.path.join(AUDIO_DIR, theme, "meta", "intro_de.wav")
        audio_path_en = os.path.join(AUDIO_DIR, theme, "meta", "intro_en.wav")
        audioclip_de = AudioFileClip(extend_audio_with_silence(audio_path_de))
        audioclip_en = AudioFileClip(extend_audio_with_silence(audio_path_en))    
        # audioclip_de = AudioFileClip(os.path.join(AUDIO_DIR, theme, "meta", "intro_de.wav"))
        # audioclip_en = AudioFileClip(os.path.join(AUDIO_DIR, theme, "meta", "intro_en.wav"))
        return build_text_clip(audioclip_de, audioclip_en)

    if "goodbye" in filename:
        audio_path_de = os.path.join(AUDIO_DIR, theme, "meta", "outro_de.wav")
        audio_path_en = os.path.join(AUDIO_DIR, theme, "meta", "outro_en.wav")
        audioclip_de = AudioFileClip(extend_audio_with_silence(audio_path_de))
        audioclip_en = AudioFileClip(extend_audio_with_silence(audio_path_en))  
        # audioclip_de = AudioFileClip(os.path.join(AUDIO_DIR, theme, "meta", "outro_de.wav"))
        # audioclip_en = AudioFileClip(os.path.join(AUDIO_DIR, theme, "meta", "outro_en.wav"))
        return build_text_clip(audioclip_de, audioclip_en)

    # Quiz intro/outro detection
    if filename.startswith("quiz_0"):
        audio_path_de = os.path.join(AUDIO_DIR, theme, "meta", "outro_quiz_de.wav")
        audio_path_en = os.path.join(AUDIO_DIR, theme, "meta", "outro_quiz_en.wav")
        audioclip_de = AudioFileClip(extend_audio_with_silence(audio_path_de))
        audioclip_en = AudioFileClip(extend_audio_with_silence(audio_path_en))  
        # audioclip_de = AudioFileClip(os.path.join(AUDIO_DIR, theme, "meta", "outro_quiz_de.wav"))
        # audioclip_en = AudioFileClip(os.path.join(AUDIO_DIR, theme, "meta", "outro_quiz_en.wav"))
        return build_text_clip(audioclip_de, audioclip_en)

    if filename.startswith(f"quiz_{max_quiz_number}"):
        audio_path_de = os.path.join(AUDIO_DIR, theme, "meta", "intro_quiz_de.wav")
        audio_path_en = os.path.join(AUDIO_DIR, theme, "meta", "intro_quiz_en.wav")
        audioclip_de = AudioFileClip(extend_audio_with_silence(audio_path_de))
        audioclip_en = AudioFileClip(extend_audio_with_silence(audio_path_en))
        return build_text_clip(audioclip_de, audioclip_en)

    # Video Slide
    if "video" in filename:
        key = filename.split("_")[1].split(".")[0].lower()
        video_path = os.path.join(VIDEO_DIR, theme, f"{key}.mp4")

        audio_path_de = os.path.join(AUDIO_DIR, theme, key, "here_you_see_de.wav")
        audio_path_en = os.path.join(AUDIO_DIR, theme, key, "here_you_see_en.wav")
        audioclip_de = AudioFileClip(extend_audio_with_silence(audio_path_de))
        audioclip_en = AudioFileClip(extend_audio_with_silence(audio_path_en))
        # audioclip_de = AudioFileClip(os.path.join(AUDIO_DIR, theme, key, "here_you_see_de.wav"))
        # audioclip_en = AudioFileClip(os.path.join(AUDIO_DIR, theme, key, "here_you_see_en.wav"))

        if os.path.exists(video_path):
            clip_de = insert_media_on_image(image_path, video_path, audioclip_de.duration).set_audio(audioclip_de)
            clip_en = insert_media_on_image(image_path, video_path, audioclip_en.duration).set_audio(audioclip_en)
            # clip_en = clip_en.fx(vfx.time_mirror).set_audio(audioclip_en)
            return concatenate_videoclips([clip_de, clip_en], method="compose")

    # Quiz Question
    if "quiz" in filename and "correct" not in filename:
        key = filename.split("_")[2].split(".")[0].lower()
        img_path = os.path.join(IMAGE_DIR, theme, f"{key}.png")

        # Parse distractor index from filename
        distractor_idx = int(filename.split("_")[3].split(".")[0])
        if distractor_idx not in (0, 1):
            raise ValueError(f"distractor_idx must be 0 or 1 (got {distractor_idx})")

        # Build audio paths
        audio_right_word_de      = os.path.join(AUDIO_DIR, theme, key, "word_de.wav")
        audio_right_word_en      = os.path.join(AUDIO_DIR, theme, key, "word_en.wav")
        audio_distractor_word_de = os.path.join(AUDIO_DIR, theme, key, "distractor_de.wav")
        audio_distractor_word_en = os.path.join(AUDIO_DIR, theme, key, "distractor_en.wav")

        # Arrange audio paths based on distractor index
        paths_de = [None, None]
        paths_en = [None, None]
        paths_de[distractor_idx] = audio_distractor_word_de
        paths_en[distractor_idx] = audio_distractor_word_en
        other_idx = 1 - distractor_idx
        paths_de[other_idx] = audio_right_word_de
        paths_en[other_idx] = audio_right_word_en

        # Load quiz question audio
        quiz_question_path_de = os.path.join(AUDIO_DIR, theme, "meta", "quiz_question_de.wav")
        quiz_question_path_en = os.path.join(AUDIO_DIR, theme, "meta", "quiz_question_en.wav")
        quiz_audio_de = AudioFileClip(extend_audio_with_silence(quiz_question_path_de, prepend_ms=250, append_ms=250))
        quiz_audio_en = AudioFileClip(extend_audio_with_silence(quiz_question_path_en, prepend_ms=250, append_ms=250))

        # Load delimiter audio
        delimiter_path_de = os.path.join(AUDIO_DIR, theme, "meta", "quiz_delimiter_de.wav")
        delimiter_path_en = os.path.join(AUDIO_DIR, theme, "meta", "quiz_delimiter_en.wav")
        delimiter_clip_de = AudioFileClip(delimiter_path_de)
        delimiter_clip_en = AudioFileClip(delimiter_path_en)

        # Main image clips (with question audio)
        quiz_clip_de = insert_media_on_image(image_path, img_path, quiz_audio_de.duration, "image").set_audio(quiz_audio_de)
        quiz_clip_en = insert_media_on_image(image_path, img_path, quiz_audio_en.duration, "image").set_audio(quiz_audio_en)

        # Word audio clips (DE + delimiter in between)
        word_clip_de_0 = AudioFileClip(extend_audio_with_silence(paths_de[0], prepend_ms=50, append_ms=50))
        word_clip_de_1 = AudioFileClip(extend_audio_with_silence(paths_de[1], prepend_ms=50, append_ms=50))
        word_clips_de = [
            insert_media_on_image(image_path, img_path, word_clip_de_0.duration, "image").set_audio(word_clip_de_0),
            insert_media_on_image(image_path, img_path, delimiter_clip_de.duration, "image").set_audio(delimiter_clip_de),
            insert_media_on_image(image_path, img_path, word_clip_de_1.duration, "image").set_audio(word_clip_de_1)
        ]

        # Word audio clips (EN + delimiter in between)
        word_clip_en_0 = AudioFileClip(extend_audio_with_silence(paths_en[0], prepend_ms=50, append_ms=50))
        word_clip_en_1 = AudioFileClip(extend_audio_with_silence(paths_en[1], prepend_ms=50, append_ms=50))
        word_clips_en = [
            insert_media_on_image(image_path, img_path, word_clip_en_0.duration, "image").set_audio(word_clip_en_0),
            insert_media_on_image(image_path, img_path, delimiter_clip_en.duration, "image").set_audio(delimiter_clip_en),
            insert_media_on_image(image_path, img_path, word_clip_en_1.duration, "image").set_audio(word_clip_en_1)
        ]

        # Build full quiz sequence
        quiz_sequence = [ quiz_clip_de, quiz_clip_en, *word_clips_en] #, *word_clips_de]

        # Check for "correct" image/audio
        correct_filename = filename.replace(".png", "_correct.png")
        correct_image_path = os.path.join(LAYOUTS_DIR, theme, correct_filename)

        if os.path.exists(correct_image_path):
            audio_path_de = os.path.join(AUDIO_DIR, theme, key, "it_is_a_de.wav")
            audio_path_en = os.path.join(AUDIO_DIR, theme, key, "it_is_a_en.wav")
            audioclip_de = AudioFileClip(extend_audio_with_silence(audio_path_de))
            audioclip_en = AudioFileClip(extend_audio_with_silence(audio_path_en))

            correct_clip_de = insert_media_on_image(correct_image_path, img_path, audioclip_de.duration, "image").set_audio(audioclip_de)
            correct_clip_en = insert_media_on_image(correct_image_path, img_path, audioclip_en.duration, "image").set_audio(audioclip_en)

            quiz_sequence.extend([correct_clip_de, correct_clip_en])

        return concatenate_videoclips(quiz_sequence, method="compose")



def find_max_quiz_number(layouts_dir: os.PathLike, theme: str) -> int | None:
    """
    Return the highest quiz number from filenames matching the pattern 'quiz_<number>'
    inside '<layouts_dir>/<theme>'.
    """
    path = os.path.join(layouts_dir, theme)
    try:
        names = os.listdir(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Directory {path!r} does not exist")

    max_number = None
    for fname in names:
        m = re.match(r"quiz_(\d+)", fname)
        if m:
            num = int(m.group(1))
            if max_number is None or num > max_number:
                max_number = num

    return max_number

def create_movie(theme):
    files = [f for f in os.listdir(os.path.join(LAYOUTS_DIR, theme)) 
             if f.endswith(".png") and "correct" not in f]

    def sort_key(fname):
        if fname == "welcome.png":
            return (0, "")
        elif fname.startswith("video_"):
            return (1, fname)
        elif fname.startswith("quiz_"):
            match = re.search(r"quiz_(\d+)", fname)
            if match:
                return (2, -int(match.group(1))) 
            return (2, 0)  # fallback
        elif fname == "goodbye.png":
            return (3, "")
        else:
            return (4, fname)  # catch-all for anything unexpected

    image_files = sorted(files, key=sort_key)

    # image_files = os.listdir(os.path.join(LAYOUTS_DIR, theme))

    max_quiz_number = find_max_quiz_number(LAYOUTS_DIR, theme)
    print(max_quiz_number)

    clips = [make_clip(os.path.join(LAYOUTS_DIR, theme, img_path), theme, max_quiz_number) for img_path in image_files]
    final = concatenate_videoclips(clips, method="compose")
    
    # Add background music
    background_music_path = os.path.join(MUSIC_DIR, theme, "background_music.wav")
    if os.path.exists(background_music_path):
        bg_music = AudioFileClip(background_music_path).volumex(0.15)  # volume between 0.0 and 1.0

        # Loop background music to match the video duration
        bg_music = bg_music.audio_loop(duration=final.duration)

        # Mix the original video audio with background music
        final = final.set_audio(CompositeAudioClip([final.audio, bg_music]))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    final.write_videofile(os.path.join(OUTPUT_DIR, f"{theme}.mp4"), fps=24)