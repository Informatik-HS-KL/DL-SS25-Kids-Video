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
JINGLE_DIR = os.path.join(".", "musicgen", "music")  # jingle_{intro|quiz|outro}.wav per theme
VIDEO_DIR = os.path.join(".", "videogen", "videos")
IMAGE_DIR = os.path.join(".", "videogen", "images")
# OUTPUT_VIDEO = "final_video.mp4"

# video/quiz placeholder positions (in % of image)
# VIDEO_BOX_REL = (0.2275, 0.12, 0.1, 0.1)  # x, y, w, h
IMAGE_BOX_REL = (0.223, 0.11635, 0.555, 0.555)
DURATION_DEFAULT = 3
DURATION_VIDEO = 3

QUIZ_COUNTER = 1


def make_jingle_clip(jingle_path: str, jingle_video_path: str | None = None, bg_image_path: str | None = None):
    """
    Creates a video clip for a jingle.
    The jingle video is embedded INSIDE the layout frame (same box as subject videos)
    using insert_media_on_image(). Falls back to a static layout image or black screen.
    Duration matches the jingle audio exactly.
    """
    audio    = AudioFileClip(jingle_path)
    duration = audio.duration

    if jingle_video_path and os.path.exists(jingle_video_path) \
            and bg_image_path and os.path.exists(bg_image_path):
        # Embed the jingle video inside the layout frame (like subject videos)
        clip = insert_media_on_image(bg_image_path, jingle_video_path, duration)
    elif bg_image_path and os.path.exists(bg_image_path):
        bg_array = np.array(Image.open(bg_image_path).convert("RGB"))
        clip = ImageClip(bg_array).set_duration(duration)
    else:
        # Fallback: plain black screen
        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        clip  = ImageClip(black).set_duration(duration)
    return clip.set_audio(audio)


def make_announcer_clip(de_path: str, en_path: str, bg_image_path: str | None = None):
    """
    Creates a short spoken announcement clip played BEFORE each jingle.
    Plays the German line first, then the English line, over the given background image.
    Falls back to a black screen if the background image is missing.
    """
    if not os.path.exists(de_path) or not os.path.exists(en_path):
        # No announcer audio available — return None so caller can skip
        return None

    audio_de = AudioFileClip(de_path)
    audio_en = AudioFileClip(en_path)

    if bg_image_path and os.path.exists(bg_image_path):
        bg_array = np.array(Image.open(bg_image_path).convert("RGB"))
    else:
        # Fallback: plain black screen
        bg_array = np.zeros((720, 1280, 3), dtype=np.uint8)

    clip_de = ImageClip(bg_array).set_duration(audio_de.duration).set_audio(audio_de)
    clip_en = ImageClip(bg_array).set_duration(audio_en.duration).set_audio(audio_en)
    return concatenate_videoclips([clip_de, clip_en], method="compose")



def _build_ducked_bg_music(
    music_path: str,
    total_duration: float,
    duck_ranges: list,
    normal_volume: float = 0.15,
    fade_s: float = 0.75,
) -> AudioFileClip | None:
    """
    Build a background music AudioFileClip that is silenced (ducked) during
    jingle segments.  duck_ranges is a list of (start_sec, end_sec) tuples.
    """
    import math
    if not os.path.exists(music_path):
        return None

    total_ms = int(total_duration * 1000) + 200
    fade_ms  = max(1, int(fade_s * 1000))

    # load + loop to cover full video
    bg = AudioSegment.from_file(music_path, format="wav")
    loops = (total_ms // max(1, len(bg))) + 2
    bg_full = (bg * loops)[:total_ms]

    # apply overall volume (linear → dB)
    db_adj = 20 * math.log10(max(normal_volume, 1e-9))
    bg_full = bg_full.apply_gain(db_adj)

    # duck each jingle window
    for (start_s, end_s) in duck_ranges:
        s = max(0, int(start_s * 1000))
        e = min(len(bg_full), int(end_s   * 1000))
        if s >= e:
            continue
        fo_start = max(0, s - fade_ms)          # fade-out begins
        fi_end   = min(len(bg_full), e + fade_ms)  # fade-in ends

        part_pre    = bg_full[:fo_start]
        part_fo     = bg_full[fo_start:s].fade_out(max(1, s - fo_start))
        part_silent = AudioSegment.silent(duration=e - s)
        part_fi     = bg_full[e:fi_end].fade_in(max(1, fi_end - e))
        part_post   = bg_full[fi_end:]
        bg_full = part_pre + part_fo + part_silent + part_fi + part_post

    tmp_path = os.path.join(os.path.dirname(music_path), "_bg_ducked_tmp.wav")
    bg_full.export(tmp_path, format="wav")
    return AudioFileClip(tmp_path)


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
    """Calculate pixel coordinates of the insert area (dynamically scaled to 5:3 ratio)."""
    img = Image.open(img_path)
    w, h = img.size

    h_box = int(h * 0.55)
    w_box = int(h_box * (960 / 576))  # 5:3 Ratio passend zur Video-Generierung
    
    x = (w - w_box) // 2
    y = int(h * 0.12)
    
    return x+2, y+2, x + w_box - 2, y + h_box - 2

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

    # skip jingle layouts and announcement images — they are just
    # background images for make_announcer_clip / make_jingle_clip, not independent clips.
    if filename.startswith("jingle_"):
        return None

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
        #key = filename.split("_")[1].split(".")[0].lower() #Änderung Emilio
        key = filename.replace("video_", "").replace(".png", "").replace("_", " ").lower()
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
       #key = filename.split("_")[2].split(".")[0].lower() #Änderung Emilio
        parts = filename.replace(".png", "").split("_")
        # parts looks like: ['quiz', '1', 'glue', 'stick', '0']
        key = " ".join(parts[2:-1]).lower()
        img_path = os.path.join(IMAGE_DIR, theme, f"{key}.png")

        # Parse distractor index from filename
        #distractor_idx = int(filename.split("_")[3].split(".")[0]) #Änderung Emilio
        distractor_idx = int(parts[-1])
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

    # Jingle file paths 
    jingle_intro_path = os.path.join(JINGLE_DIR, theme, "jingle_intro.wav")
    jingle_quiz_path  = os.path.join(JINGLE_DIR, theme, "jingle_quiz.wav")
    jingle_outro_path = os.path.join(JINGLE_DIR, theme, "jingle_outro.wav")
    goodbye_bg   = os.path.join(LAYOUTS_DIR, theme, "goodbye.png")

    # jingle layout: clean video frame without text
    jingle_layout_bg = os.path.join(LAYOUTS_DIR, theme, "jingle_layout.png")

    # jingle announcement images
    jingle_announce_bgs = {
        "intro": os.path.join(LAYOUTS_DIR, theme, "jingle_announce_intro.png"),
        "quiz":  os.path.join(LAYOUTS_DIR, theme, "jingle_announce_quiz.png"),
        "outro": os.path.join(LAYOUTS_DIR, theme, "jingle_announce_outro.png"),
    }

    clips        = []
    duck_ranges  = []   # (start_sec, end_sec) for each jingle used to duck bg music
    current_time = 0.0

    # Jingle video: one file per theme, looped during all 3 jingle clips
    jingle_video_path = os.path.join(VIDEO_DIR, theme, "jingle.mp4")

    # announcer audio paths (DE + EN)
    announcer_paths = {
        "intro": (
            os.path.join(AUDIO_DIR, theme, "meta", "jingle_intro_de.wav"),
            os.path.join(AUDIO_DIR, theme, "meta", "jingle_intro_en.wav"),
        ),
        "quiz": (
            os.path.join(AUDIO_DIR, theme, "meta", "jingle_quiz_de.wav"),
            os.path.join(AUDIO_DIR, theme, "meta", "jingle_quiz_en.wav"),
        ),
        "outro": (
            os.path.join(AUDIO_DIR, theme, "meta", "jingle_outro_de.wav"),
            os.path.join(AUDIO_DIR, theme, "meta", "jingle_outro_en.wav"),
        ),
    }

    for img_path in image_files:
        clip = make_clip(os.path.join(LAYOUTS_DIR, theme, img_path), theme, max_quiz_number)
        if clip is None:
            continue
        basename = img_path

        clips.append(clip)
        current_time += clip.duration

        # Jingle 1: right after Welcome 
        if basename == "welcome.png" and os.path.exists(jingle_intro_path):
            print("  → Inserting INTRO jingle after welcome.")
            # announcer clip with announcement image
            ann = make_announcer_clip(*announcer_paths["intro"], jingle_announce_bgs["intro"])
            duck_start = current_time
            if ann:
                clips.append(ann)
                current_time += ann.duration
            # jingle clip with video in clean layout frame
            jc = make_jingle_clip(jingle_intro_path, jingle_video_path, jingle_layout_bg)
            duck_ranges.append((duck_start, current_time + jc.duration))
            clips.append(jc)
            current_time += jc.duration

        # Jingle 2: right after Quiz-Intro 
        # order: quiz intro -> announcer -> quiz jingle -> quiz questions
        if max_quiz_number and basename == f"quiz_{max_quiz_number}.png" \
                and os.path.exists(jingle_quiz_path):
            print("  → Inserting QUIZ jingle after quiz intro.")
            # quiz intro is already in clips, append jingle
            # announcer clip with announcement image
            ann = make_announcer_clip(*announcer_paths["quiz"], jingle_announce_bgs["quiz"])
            duck_start = current_time
            if ann:
                clips.append(ann)
                current_time += ann.duration
            # jingle clip with video in clean layout frame
            jc = make_jingle_clip(jingle_quiz_path, jingle_video_path, jingle_layout_bg)
            duck_ranges.append((duck_start, current_time + jc.duration))
            clips.append(jc)
            current_time += jc.duration

        # Jingle 3: right BEFORE Goodbye
        if basename == "goodbye.png" and os.path.exists(jingle_outro_path):
            print("  → Inserting OUTRO jingle before goodbye.")
            # Pop the goodbye clip, insert jingle first, then re-add goodbye
            goodbye_clip = clips.pop()
            current_time -= goodbye_clip.duration
            # announcer clip with announcement image
            ann = make_announcer_clip(*announcer_paths["outro"], jingle_announce_bgs["outro"])
            duck_start = current_time
            if ann:
                clips.append(ann)
                current_time += ann.duration
            # jingle clip with video in clean layout frame
            jc = make_jingle_clip(jingle_outro_path, jingle_video_path, jingle_layout_bg)
            duck_ranges.append((duck_start, current_time + jc.duration))
            clips.append(jc)
            current_time += jc.duration
            # re-insert goodbye clip (now comes AFTER jingle)
            clips.append(goodbye_clip)
            current_time += goodbye_clip.duration

    final = concatenate_videoclips(clips, method="compose")

    # Background music with ducking during jingles 
    background_music_path = os.path.join(MUSIC_DIR, theme, "background_music.wav")
    if os.path.exists(background_music_path):
        print(f"  Adding background music (ducked during {len(duck_ranges)} jingle(s))...")
        bg_music = _build_ducked_bg_music(
            background_music_path,
            final.duration,
            duck_ranges,
            normal_volume=0.15,
            fade_s=0.75,
        )
        if bg_music:
            final = final.set_audio(CompositeAudioClip([final.audio, bg_music]))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    final.write_videofile(
        os.path.join(OUTPUT_DIR, f"{theme}.mp4"),
        fps=24, threads=8, preset="fast", logger="bar"
    )