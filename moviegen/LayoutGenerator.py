import random
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
import glob
import os
import json


def load_vocabulary(filepath):
    """Load vocabulary from JSON-file."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: vocabulary file '{filepath}' not found.")
        return None
    except json.JSONDecodeError:
        print(f"Error: invalid JSON format in '{filepath}'.")
        return None


def get_font(size):
    """Load font with standard fallback option"""
    FONT_PATH = os.path.join(".", "moviegen", "fonts", "Roboto-Black.ttf")
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except IOError:
        print(f"Font '{FONT_PATH}' not found, using default.")
        return ImageFont.load_default()


def draw_text_with_background(
    draw, text, position, font, text_color=(0, 0, 0), bg_color=(255, 255, 255)
):
    """Draw Textboxes for better readability"""
    text_bbox = draw.textbbox(position, text, font=font)
    draw.rounded_rectangle(text_bbox, fill=bg_color, radius=20)
    draw.text(position, text, fill=text_color, font=font)
    return text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]  # width, height


def get_dominant_color(image_path, num_colors=5):
    """Find the most dominant color of an image"""
    try:
        img = Image.open(image_path).convert("RGB")
        width, height = img.size
        pixels = list(img.getdata())


        color_counts = Counter(pixels)
        most_common = color_counts.most_common(num_colors)
        # return the most frequent color
        if most_common:
            return most_common[0][0]
        else:
            return (255, 255, 255)  # fallback
    except Exception as e:
        print(f"Error getting dominant color: {e}")
        return (255, 255, 255)  # fallback


def create_welcome_image(background_path, output_path, topic):
    """
    Create the "Welcome" Image for a given topic.

    Args:
        background_path (str): Background image path
        output_path (str): save the created image to the given path
        topic (str): topic name
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        # large title area centered
        title_box_width = int(width * 0.8)
        title_box_height = int(height * 0.3)
        title_box_x1 = (width - title_box_width) // 2
        title_box_y1 = (height - title_box_height) // 2
        title_box_x2 = title_box_x1 + title_box_width
        title_box_y2 = title_box_y1 + title_box_height

        box_color = get_dominant_color(background_path)
        draw.rounded_rectangle(
            [title_box_x1, title_box_y1, title_box_x2, title_box_y2], fill=box_color, radius=20
        )

        # welcome text at the top
        welcome_font = get_font(int(height * 0.06))
        welcome_text = "Herzlich Willkommen / Welcome"
        welcome_width, welcome_height = draw_text_with_background(
            draw,
            welcome_text,
            (
                title_box_x1
                + (title_box_width - draw.textlength(welcome_text, font=welcome_font))
                // 2,
                title_box_y1 - int(height * 0.1),
            ),
            welcome_font,
            bg_color=box_color,
        )

        # topic name centered
        topic_font = get_font(int(height * 0.08))
        topic_width = draw.textlength(topic.title(), font=topic_font)
        topic_x = title_box_x1 + (title_box_width - topic_width) // 2
        topic_y = title_box_y1 + (title_box_height - int(height * 0.08)) // 2
        draw.text((topic_x, topic_y), topic, fill=(0, 0, 0), font=topic_font)

        # subtitle
        subtitle_font = get_font(int(height * 0.04))
        subtitle_text = "Deutsch - Englisch Lernvideo"
        subtitle_width = draw.textlength(subtitle_text, font=subtitle_font)
        subtitle_x = title_box_x1 + (title_box_width - subtitle_width) // 2
        subtitle_y = title_box_y2 + int(height * 0.05)
        draw_text_with_background(
            draw, subtitle_text, (subtitle_x, subtitle_y), subtitle_font
        )

        background.save(output_path)
        print(f"Welcome image saved to: {output_path}")

    except Exception as e:
        print(f"Error creating welcome image: {e}")

def create_quiz_intro_outro(background_path, output_path, topic, done=False):
    """
    Create the "Intro and Outro" Image for a the quizzes.

    Args:
        background_path (str): Background image path
        output_path (str): save the created image to the given path
        topic (str): topic name
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        # large title area centered
        title_box_width = int(width * 0.8)
        title_box_height = int(height * 0.3)
        title_box_x1 = (width - title_box_width) // 2
        title_box_y1 = (height - title_box_height) // 2
        title_box_x2 = title_box_x1 + title_box_width
        title_box_y2 = title_box_y1 + title_box_height

        box_color = get_dominant_color(background_path)
        
        if done:
            box_color = (144, 238, 144)

        draw.rounded_rectangle(
            [title_box_x1, title_box_y1, title_box_x2, title_box_y2], fill=box_color, radius=20
        )

        # topic name centered
        topic_font = get_font(int(height * 0.08))
        topic_quiz_text = topic + " Quiz"
        topic_quiz_text_width = draw.textlength(topic_quiz_text, font=topic_font)
        topic_x = title_box_x1 + (title_box_width - topic_quiz_text_width) // 2
        topic_y = title_box_y1 + (title_box_height - int(height * 0.08)) // 2
        draw.text((topic_x, topic_y), topic_quiz_text, fill=(0, 0, 0), font=topic_font)

        # subtitle
        subtitle_font = get_font(int(height * 0.04))
        subtitle_text = "Now it's your turn! - Jetzt bist du dran!"
        if done:
            subtitle_text = "Well Done! - Gut gemacht!"
        subtitle_width = draw.textlength(subtitle_text, font=subtitle_font)
        subtitle_x = title_box_x1 + (title_box_width - subtitle_width) // 2
        subtitle_y = title_box_y2 + int(height * 0.05)
        draw_text_with_background(
            draw, subtitle_text, (subtitle_x, subtitle_y), subtitle_font
        )

        background.save(output_path)
        print(f"Quiz intro saved to: {output_path}")

    except Exception as e:
        print(f"Error creating quiz intro/outro image: {e}")


def create_video_image(background_path, flags_path, output_path, german_word, english_word):
    """
    Create a video layout image with video area and bilingual word labels.

    Args:
        background_path (str): background image path
        output_path (str): save path
        german_word (str): the German word
        english_word (str): the English word
    """
    try:
        GERMAN_FLAG_PATH = os.path.join(flags_path, "german_flag.png")
        ENGLISH_FLAG_PATH = os.path.join(flags_path, "english_flag.png")
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        # video content box (5:3 ratio / 960x576)
        content_box_height = int(height * 0.55)
        content_box_width = int(content_box_height * (960 / 576))
        content_box_x1 = (width - content_box_width) // 2
        content_box_y1 = int(height * 0.12)
        content_box_x2 = content_box_x1 + content_box_width
        content_box_y2 = content_box_y1 + content_box_height

        # decorative box behind the video frame
        padding = int(width * 0.02)
        video_box = [
            content_box_x1 - padding,
            content_box_y1 - padding,
            content_box_x2 + padding,
            content_box_y2 + padding,
        ]
        draw.rounded_rectangle(video_box, fill=box_color, radius=30)

        # video placeholder text
        placeholder_font = get_font(int(height * 0.05))
        placeholder_text = "Video"
        text_x = content_box_x1 + (content_box_width - draw.textlength(placeholder_text, font=placeholder_font)) // 2
        text_y = content_box_y1 + (content_box_height - int(height * 0.05)) // 2
        draw.text((text_x, text_y), placeholder_text, fill=(100, 100, 100), font=placeholder_font)

        # inner black outline for the video frame
        draw.rectangle(
            [content_box_x1, content_box_y1, content_box_x2, content_box_y2],
            outline=(0, 0, 0),
            width=4,
        )

        # text boxes for German and English
        word_box_width = int(width * 0.4)
        word_box_height = int(height * 0.15)
        word_box_y1 = content_box_y2 + int(height * 0.1)
        word_box_y2 = word_box_y1 + word_box_height

        # German box (left)
        german_box_x1 = int(width * 0.05)
        german_box_x2 = german_box_x1 + word_box_width

        draw.rounded_rectangle(
            [german_box_x1, word_box_y1, german_box_x2, word_box_y2], fill=box_color, radius=20
        )

        # English box (right)
        english_box_x1 = int(width * 0.55)
        english_box_x2 = english_box_x1 + word_box_width

        draw.rounded_rectangle(
            [english_box_x1, word_box_y1, english_box_x2, word_box_y2], fill=box_color, radius=20
        )

        # load and paste flags
        flag_size = int(height * 0.08)
        try:
            # German flag
            german_flag = Image.open(GERMAN_FLAG_PATH).convert("RGBA")
            german_flag = german_flag.resize((flag_size, flag_size))
            flag_x = german_box_x1 + int(word_box_width * 0.1)
            flag_y = word_box_y1 + (word_box_height - flag_size) // 2
            background.paste(german_flag, (flag_x, flag_y), german_flag)

            # English flag
            english_flag = Image.open(ENGLISH_FLAG_PATH).convert("RGBA")
            english_flag = english_flag.resize((flag_size, flag_size))
            flag_x = english_box_x1 + int(word_box_width * 0.1)
            flag_y = word_box_y1 + (word_box_height - flag_size) // 2
            background.paste(english_flag, (flag_x, flag_y), english_flag)
        except Exception as e:
            print(f"Warning: could not load flags: {e}")

        # word labels
        word_font = get_font(int(height * 0.06))

        # German word
        german_text_x = german_box_x1 + int(word_box_width * 0.33)
        german_text_y = word_box_y1 + (word_box_height - int(height * 0.06)) // 2
        draw.text(
            (german_text_x, german_text_y), german_word.title(), fill=(0, 0, 0), font=word_font
        )

        # English word
        english_text_x = english_box_x1 + int(word_box_width * 0.33)
        english_text_y = word_box_y1 + (word_box_height - int(height * 0.06)) // 2
        draw.text(
            (english_text_x, english_text_y),
            english_word.title(),
            fill=(0, 0, 0),
            font=word_font,
        )

        background.save(output_path)
        print(f"Video image saved to: {output_path}")

    except Exception as e:
        print(f"Error creating video image: {e}")


def create_jingle_layout(background_path, output_path):
    """
    Create a jingle layout: same video frame as create_video_image,
    but without word boxes, flags or text below.
    Used for jingle clips so the video sits cleanly inside the frame.
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        # video content box (5:3 ratio / 960x576) same as create_video_image
        content_box_height = int(height * 0.55)
        content_box_width = int(content_box_height * (960 / 576))
        content_box_x1 = (width - content_box_width) // 2
        content_box_y1 = int(height * 0.12)
        content_box_x2 = content_box_x1 + content_box_width
        content_box_y2 = content_box_y1 + content_box_height

        # decorative box behind the video frame
        padding = int(width * 0.02)
        video_box = [
            content_box_x1 - padding,
            content_box_y1 - padding,
            content_box_x2 + padding,
            content_box_y2 + padding,
        ]
        draw.rounded_rectangle(video_box, fill=box_color, radius=30)

        # inner black outline for the video frame
        draw.rectangle(
            [content_box_x1, content_box_y1, content_box_x2, content_box_y2],
            outline=(0, 0, 0),
            width=4,
        )

        # no text, no flags — just the clean frame for the jingle video

        background.save(output_path)
        print(f"Jingle layout saved to: {output_path}")

    except Exception as e:
        print(f"Error creating jingle layout: {e}")


def create_jingle_announce_image(background_path, output_path, topic, jingle_type="intro"):
    """
    Create a jingle announcement image in the style of the welcome screen.
    Shows bilingual text like "It's time for a song!".
    Displayed during the announcer voice BEFORE the jingle video starts.

    Args:
        background_path (str): background image path
        output_path (str): save path
        topic (str): topic name (e.g. "Flowers")
        jingle_type (str): "intro", "quiz" or "outro"
    """
    # bilingual texts per jingle type
    announce_texts = {
        "intro": {
            "title_de": "Zeit für ein Lied!",
            "title_en": "It's time for a song!",
            "subtitle": "🎵 Sing mit uns! / Sing along! 🎵",
        },
        "quiz": {
            "title_de": "Bevor es losgeht...",
            "title_en": "Before we start...",
            "subtitle": "🎵 Erst noch ein Lied! / First, a song! 🎵",
        },
        "outro": {
            "title_de": "Ein letztes Lied!",
            "title_en": "One last song!",
            "subtitle": "🎵 Du warst großartig! / You were amazing! 🎵",
        },
    }
    texts = announce_texts.get(jingle_type, announce_texts["intro"])

    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        # large title area centered (same as create_welcome_image)
        title_box_width = int(width * 0.8)
        title_box_height = int(height * 0.3)
        title_box_x1 = (width - title_box_width) // 2
        title_box_y1 = (height - title_box_height) // 2
        title_box_x2 = title_box_x1 + title_box_width
        title_box_y2 = title_box_y1 + title_box_height

        draw.rounded_rectangle(
            [title_box_x1, title_box_y1, title_box_x2, title_box_y2],
            fill=box_color, radius=20
        )

        # German title on top
        title_font = get_font(int(height * 0.07))
        de_text = texts["title_de"]
        de_width = draw.textlength(de_text, font=title_font)
        de_x = title_box_x1 + (title_box_width - de_width) // 2
        de_y = title_box_y1 + int(title_box_height * 0.15)
        draw.text((de_x, de_y), de_text, fill=(0, 0, 0), font=title_font)

        # English title below
        en_text = texts["title_en"]
        en_width = draw.textlength(en_text, font=title_font)
        en_x = title_box_x1 + (title_box_width - en_width) // 2
        en_y = title_box_y1 + int(title_box_height * 0.55)
        draw.text((en_x, en_y), en_text, fill=(0, 0, 0), font=title_font)

        # subtitle with emoji
        subtitle_font = get_font(int(height * 0.04))
        sub_text = texts["subtitle"]
        sub_width = draw.textlength(sub_text, font=subtitle_font)
        sub_x = title_box_x1 + (title_box_width - sub_width) // 2
        sub_y = title_box_y2 + int(height * 0.05)
        draw_text_with_background(draw, sub_text, (sub_x, sub_y), subtitle_font, bg_color=box_color)

        background.save(output_path)
        print(f"Jingle announcement image ({jingle_type}) saved to: {output_path}")

    except Exception as e:
        print(f"Error creating jingle announcement image: {e}")


def create_quiz_image(
    background_path,
    output_path,
    options,
    correct_index=None,
    output_path_correct=None
):
    """
    Create a quiz image with an image area and two answer options side by side.
    Optionally creates a second image with the correct answer highlighted in green.

    Args:
        background_path (str): background image path
        output_path (str): save path for the quiz image
        options (list): list of two words for the answer options
        correct_index (int, optional): index of the correct answer (0 or 1)
        output_path_correct (str, optional): save path for the correct-answer image
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        box_color = get_dominant_color(background_path)
        option_box_width = int(width * 0.4)
        option_box_height = int(height * 0.15)

        def draw_quiz_image(image, highlight_index=None):
            draw = ImageDraw.Draw(image)

            # inner image box (exactly 5:3 video ratio)
            img_box_height = int(height * 0.55)
            img_box_width = int(img_box_height * (960 / 576))
            img_box_x1 = (width - img_box_width) // 2
            img_box_y1 = int(height * 0.12)
            img_box_x2 = img_box_x1 + img_box_width
            img_box_y2 = img_box_y1 + img_box_height

            # outer rounded box
            padding = int(width * 0.02)
            draw.rounded_rectangle(
                [img_box_x1 - padding, img_box_y1 - padding, img_box_x2 + padding, img_box_y2 + padding],
                fill=box_color,
                radius=30,
            )

            # inner frame outline
            draw.rectangle(
                [img_box_x1, img_box_y1, img_box_x2, img_box_y2],
                outline=(0, 0, 0),
                width=4
            )

            # image placeholder text
            placeholder_font = get_font(int(height * 0.05))
            placeholder_text = "Bild / Image"
            text_x = img_box_x1 + (img_box_width - draw.textlength(placeholder_text, font=placeholder_font)) // 2
            text_y = img_box_y1 + (img_box_height - int(height * 0.1)) // 2
            draw.text((text_x, text_y), placeholder_text, fill=(100, 100, 100), font=placeholder_font)

    
            # answer options (2 side by side)
            option_y = img_box_y2 + int(height * 0.1)
            option_positions = [
                (int(width * 0.05), option_y),  # left
                (int(width * 0.55), option_y),  # right
            ]
            option_font = get_font(int(height * 0.06))

            for i, (x, y) in enumerate(option_positions):
                if i < len(options):
                    # green if highlighted (correct answer), otherwise default
                    fill_color = (144, 238, 144) if i == highlight_index else box_color

                    draw.rounded_rectangle(
                        [x, y, x + option_box_width, y + option_box_height],
                        fill=fill_color,
                        radius=20,
                    )

                    # option letter (A, B)
                    letter = chr(65 + i)  # A, B
                    letter_x = x + int(option_box_width * 0.06)
                    letter_y = y + (option_box_height - int(height * 0.06)) // 2
                    draw.text((letter_x, letter_y), f"{letter}:", fill=(0, 0, 0), font=option_font)

                    # option word
                    word_x = x + int(option_box_width * 0.2)
                    word_y = letter_y
                    draw.text((word_x, word_y), options[i].title(), fill=(0, 0, 0), font=option_font)

        # Normal quiz
        quiz_image = background.copy()
        draw_quiz_image(quiz_image)
        quiz_image.save(output_path)
        print(f"Quiz image saved to: {output_path}")

        # Paint right answer green
        if correct_index is not None and output_path_correct is not None:
            correct_image = background.copy()
            draw_quiz_image(correct_image, highlight_index=correct_index)
            correct_image.save(output_path_correct)
            print(f"Quiz image with correct answer saved to: {output_path_correct}")

    except Exception as e:
        print(f"Error creating quiz image: {e}")


def create_goodbye_image(background_path, output_path):
    """
    Create a goodbye image with bilingual thank-you text.

    Args:
        background_path (str): background image path
        output_path (str): save path
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        # large text area centered
        text_box_width = int(width * 0.8)
        text_box_height = int(height * 0.5)
        text_box_x1 = (width - text_box_width) // 2
        text_box_y1 = (height - text_box_height) // 2
        text_box_x2 = text_box_x1 + text_box_width
        text_box_y2 = text_box_y1 + text_box_height

        draw.rounded_rectangle(
            [text_box_x1, text_box_y1, text_box_x2, text_box_y2], fill=box_color, radius=20
        )

        # German thank-you text
        thanks_font = get_font(int(height * 0.07))
        german_text = "Vielen Dank fürs Mitmachen!"
        german_width = draw.textlength(german_text, font=thanks_font)
        german_x = text_box_x1 + (text_box_width - german_width) // 2
        german_y = text_box_y1 + int(text_box_height * 0.25)
        draw.text((german_x, german_y), german_text, fill=(0, 0, 0), font=thanks_font)

        # English thank-you text
        english_text = "Thank you for participating!"
        english_width = draw.textlength(english_text, font=thanks_font)
        english_x = text_box_x1 + (text_box_width - english_width) // 2
        english_y = text_box_y1 + int(text_box_height * 0.55)
        draw.text(
            (english_x, english_y), english_text, fill=(0, 0, 0), font=thanks_font
        )

        # Bis bald / See you soon
        bye_font = get_font(int(height * 0.05))
        bye_text = "Bis bald! / See you soon!"
        bye_width = draw.textlength(bye_text, font=bye_font)
        bye_x = text_box_x1 + (text_box_width - bye_width) // 2
        bye_y = text_box_y2 + int(height * 0.05)
        draw_text_with_background(draw, bye_text, (bye_x, bye_y), bye_font)

        background.save(output_path)
        print(f"Goodbye image saved to: {output_path}")

    except Exception as e:
        print(f"Error creating goodbye image: {e}")


def create_layouts(theme):
    """
    Generate all layout images for a given theme based on the JSON vocabulary file.
    """
    
    IMAGE_PATH = os.path.join(".", "moviegen", "img")
    FLAGS_PATH = os.path.join(IMAGE_PATH, "flags")
    VOCABULARY_FILE = os.path.join(".", "prompts", f"{theme}.json")
    OUTPUT_DIR = os.path.join(".", "moviegen", "layouts")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # look for theme-specific backgrounds first, then fall back to global ones
    theme_bg_path = os.path.join(IMAGE_PATH, "background", theme)
    global_bg_path = os.path.join(IMAGE_PATH, "background")
    theme_backgrounds = glob.glob(f"{theme_bg_path}/*.png") + glob.glob(f"{theme_bg_path}/*.jpg")
    global_backgrounds = glob.glob(f"{global_bg_path}/*.png") + glob.glob(f"{global_bg_path}/*.jpg")
    # theme-specific images take priority
    background_images = theme_backgrounds if theme_backgrounds else global_backgrounds

    print(f"Background images found: {len(background_images)} ({'theme-specific' if theme_backgrounds else 'global fallback'})")
    if not background_images:
        print("Error: no background images found.")
        return

    try:
        with open(VOCABULARY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: vocabulary file '{VOCABULARY_FILE}' not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: vocabulary file '{VOCABULARY_FILE}' contains invalid JSON.")
        return

    for topic, entries in data.items():
        # skip top-level keys that are not word-pair dicts
        # (e.g. "script", "background_prompt" are strings; "jingle_lyrics" contains
        #  song texts, not vocabulary pairs)
        if not isinstance(entries, dict):
            continue
        if topic in ("script", "jingle_lyrics", "background_prompt"):
            continue

        # only proceed if the first value is itself a dict (real word pairs)
        first_value = next(iter(entries.values()), None)
        if not isinstance(first_value, dict):
            continue

        if not entries:
            print(f"Warning: no entries found for topic '{topic}'.")
            continue

        # welcome image
        welcome_bg = random.choice(background_images)
        
        # create topic output dir
        os.makedirs(f"{OUTPUT_DIR}/{topic}", exist_ok=True)

        welcome_output = os.path.join(OUTPUT_DIR, topic, f"welcome.png")
        create_welcome_image(
            welcome_bg,
            welcome_output,
            topic.title()
        )

        # jingle layout (video frame without text — shared by all 3 jingle clips)
        jingle_bg = random.choice(background_images)
        jingle_output = os.path.join(OUTPUT_DIR, topic, "jingle_layout.png")
        create_jingle_layout(jingle_bg, jingle_output)

        # jingle announcement images (shown during announcer voice)
        for jtype in ("intro", "quiz", "outro"):
            ann_bg = random.choice(background_images)
            ann_output = os.path.join(OUTPUT_DIR, topic, f"jingle_announce_{jtype}.png")
            create_jingle_announce_image(ann_bg, ann_output, topic.title(), jtype)

        german_words = []
        all_english_words = []
        word_mappings = {}

        for english_word, info in entries.items():
            german = info.get("translation")
            if not german:
                continue

            german_words.append(german)
            all_english_words.append(english_word)
            word_mappings[german] = {
                "english": english_word,
                "image_prompt": info.get("image_prompt", ""),
                "german_script": info.get("german_script", {}),
                "english_script": info.get("english_script", {}),
                "distractor_idx": info.get("distractor_idx", {})
            }

            # video layout image
            layout_bg = random.choice(background_images)
            layout_output = os.path.join(
                OUTPUT_DIR,
                topic,
                f"video_{english_word.replace(' ', '_')}.png"
            )
            create_video_image(
                layout_bg,
                FLAGS_PATH,
                layout_output,
                german,
                english_word
            )

        used_english_words = set()  # Track correct answers already used

        # Shuffle to ensure randomness without repetition
        available_german_words = [w for w in german_words if word_mappings[w]["english"] not in used_english_words]
        random.shuffle(available_german_words)

        for i, quiz_german_word in enumerate(available_german_words):
            quiz_bg = random.choice(background_images)
            word_info = word_mappings[quiz_german_word]
            print(word_info)
            correct_english = word_info["english"]
            distractor_pos = word_info["distractor_idx"]
            distractor_text = word_info["english_script"].get("distractor", "No distractor available")

            if distractor_pos in (0, 1):
                quiz_options = [None, None]
                quiz_options[distractor_pos] = distractor_text
                quiz_options[1 - distractor_pos] = correct_english
            else:
                quiz_options = [correct_english, distractor_text]
                random.shuffle(quiz_options)

            correct_index = quiz_options.index(correct_english)

            quiz_filename = f"quiz_{i + 1}_{correct_english.replace(' ', '_').lower()}"
            quiz_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_filename}_{distractor_pos}.png")
            quiz_correct_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_filename}_{distractor_pos}_correct.png")

            create_quiz_image(
                background_path=quiz_bg,
                output_path=quiz_output,
                options=quiz_options,
                correct_index=correct_index,
                output_path_correct=quiz_correct_output,
            )

        quiz_intro_filename = f"quiz_{len(available_german_words)+1}"
        quiz_intro_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_intro_filename}.png")
        create_quiz_intro_outro(background_path=quiz_bg,output_path=quiz_intro_output, topic=topic.title(),)

        quiz_outro_filename = f"quiz_0"
        quiz_outro_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_outro_filename}.png")        
        create_quiz_intro_outro(background_path=quiz_bg,output_path=quiz_outro_output, topic=topic.title(), done=True)

        # goodbye image
        goodbye_bg = random.choice(background_images)
        goodbye_output = os.path.join(OUTPUT_DIR, topic,f"goodbye.png")
        create_goodbye_image(
            goodbye_bg,
            goodbye_output
        )

        print(f"\nLayouts for topic '{topic}' created!")


# if __name__ == "__main__":
#     vocabulary_data = load_vocabulary(VOCABULARY_FILE)
#     if vocabulary_data:
#         generate_all_templates(vocabulary_data)
