import random
from PIL import Image, ImageDraw, ImageFont
import glob
import os
import json

RTL = {"direction": "rtl", "language": "ar"}


def _center_text_y_in_box(draw, text, font, word_box_y1, word_box_height, rtl=False):
    """Vertical position for draw.text so the ink bbox is centered in the row."""
    kw = RTL if rtl else {}
    bb = draw.textbbox((0, 0), text, font=font, **kw)
    mid_y = word_box_y1 + word_box_height // 2
    return mid_y - (bb[1] + bb[3]) // 2


def load_vocabulary(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: vocabulary file '{filepath}' not found.")
        return None
    except json.JSONDecodeError:
        print(f"Error: invalid JSON in '{filepath}'.")
        return None


def get_font(size, arabic=False):
    """Load font — Noto Sans Arabic for Arabic text, Roboto-Black for Latin."""
    if arabic:
        font_path = os.path.join(".", "moviegen", "fonts", "NotoSansArabic-Bold.ttf")
    else:
        font_path = os.path.join(".", "moviegen", "fonts", "Roboto-Black.ttf")
    try:
        return ImageFont.truetype(font_path, size)
    except IOError:
        print(f"Font '{font_path}' not found. Using default font.")
        return ImageFont.load_default()


def draw_text_with_background(
    draw, text, position, font, text_color=(0, 0, 0), bg_color=(255, 255, 255)
):
    """Draw text with a rounded background box for readability."""
    text_bbox = draw.textbbox(position, text, font=font)
    draw.rounded_rectangle(text_bbox, fill=bg_color, radius=20)
    draw.text(position, text, fill=text_color, font=font)
    return text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]


def draw_bilingual(
    draw,
    latin_text,
    arabic_text,
    center_x,
    top_y,
    latin_font,
    arabic_font,
    text_color=(0, 0, 0),
    bg_color=None,
    line_gap=10,
):
    """
    Draw Latin text on line 1 and Arabic text on line 2, both centred at center_x.
    Arabic text is rendered RTL via Pillow+libraqm (direction='rtl', language='ar').
    Never mixes fonts — Latin uses latin_font, Arabic uses arabic_font.
    Returns the total height consumed (both lines + gap).
    """
    # Measure Latin line
    latin_w = int(draw.textlength(latin_text, font=latin_font))
    latin_bbox = draw.textbbox((0, 0), latin_text, font=latin_font)
    latin_h = latin_bbox[3] - latin_bbox[1]

    # Measure Arabic line (native RTL via libraqm)
    arabic_w = int(draw.textlength(arabic_text, font=arabic_font, **RTL))
    arabic_bbox = draw.textbbox((0, 0), arabic_text, font=arabic_font, **RTL)
    arabic_h = arabic_bbox[3] - arabic_bbox[1]

    arabic_y = top_y + latin_h + line_gap
    total_h = latin_h + line_gap + arabic_h

    if bg_color is not None:
        pad = 14
        full_w = max(latin_w, arabic_w)
        bg_x1 = center_x - full_w // 2 - pad
        bg_x2 = center_x + full_w // 2 + pad
        draw.rounded_rectangle(
            [bg_x1, top_y - pad, bg_x2, arabic_y + arabic_h + pad],
            fill=bg_color,
            radius=15,
        )

    draw.text((center_x - latin_w // 2, top_y), latin_text, fill=text_color, font=latin_font)
    draw.text((center_x - arabic_w // 2, arabic_y), arabic_text, fill=text_color, font=arabic_font, **RTL)

    return total_h


def get_dominant_color(image_path, num_colors=5):
    try:
        img = Image.open(image_path).convert("RGB")
        pixels = list(img.getdata())
        from collections import Counter
        color_counts = Counter(pixels)
        most_common = color_counts.most_common(num_colors)
        if most_common:
            return most_common[0][0]
        return (255, 255, 255)
    except Exception as e:
        print(f"Error getting dominant color: {e}")
        return (255, 255, 255)


def create_welcome_image(background_path, output_path, topic):
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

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

        # Welcome banner — two separate lines: "Welcome" (Latin) and "مرحباً" (Arabic)
        welcome_font_lat = get_font(int(height * 0.055))
        welcome_font_ar = get_font(int(height * 0.055), arabic=True)
        cx = width // 2
        banner_y = title_box_y1 - int(height * 0.14)
        draw_bilingual(
            draw,
            "Welcome",
            "مرحباً",
            cx,
            banner_y,
            welcome_font_lat,
            welcome_font_ar,
            bg_color=box_color,
        )

        # Topic name (Latin, centred inside box)
        topic_font = get_font(int(height * 0.08))
        topic_width = draw.textlength(topic, font=topic_font)
        topic_x = title_box_x1 + (title_box_width - topic_width) // 2
        topic_y = title_box_y1 + (title_box_height - int(height * 0.08)) // 2
        draw.text((topic_x, topic_y), topic, fill=(0, 0, 0), font=topic_font)

        # Subtitle below box — two separate lines: "Learn English" (Latin) + "تعلم الإنجليزية" (Arabic)
        subtitle_font_lat = get_font(int(height * 0.038))
        subtitle_font_ar = get_font(int(height * 0.038), arabic=True)
        subtitle_y = title_box_y2 + int(height * 0.04)
        draw_bilingual(
            draw,
            "Learn English",
            "تعلم الإنجليزية",
            cx,
            subtitle_y,
            subtitle_font_lat,
            subtitle_font_ar,
            bg_color=(255, 255, 255),
        )

        background.save(output_path)
        print(f"Welcome image saved: {output_path}")

    except Exception as e:
        print(f"Error creating welcome image: {e}")


def create_quiz_intro_outro(background_path, output_path, topic, done=False):
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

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

        # Topic + "Quiz" label (Latin only — always safe)
        topic_font = get_font(int(height * 0.08))
        topic_quiz_text = topic + " Quiz"
        topic_quiz_text_width = draw.textlength(topic_quiz_text, font=topic_font)
        topic_x = title_box_x1 + (title_box_width - topic_quiz_text_width) // 2
        topic_y = title_box_y1 + (title_box_height - int(height * 0.08)) // 2
        draw.text((topic_x, topic_y), topic_quiz_text, fill=(0, 0, 0), font=topic_font)

        # Subtitle — two separate lines (Latin + Arabic), never mixed
        subtitle_font_lat = get_font(int(height * 0.038))
        subtitle_font_ar = get_font(int(height * 0.038), arabic=True)
        if done:
            latin_sub = "Well Done!"
            arabic_sub = "!أحسنت"
        else:
            latin_sub = "Now it's your turn!"
            arabic_sub = "!حان دورك الآن"

        subtitle_y = title_box_y2 + int(height * 0.04)
        draw_bilingual(
            draw,
            latin_sub,
            arabic_sub,
            width // 2,
            subtitle_y,
            subtitle_font_lat,
            subtitle_font_ar,
            bg_color=(255, 255, 255),
        )

        background.save(output_path)
        print(f"Quiz intro/outro saved: {output_path}")

    except Exception as e:
        print(f"Error creating quiz intro/outro: {e}")


def create_video_image(background_path, flags_path, output_path, arabic_word, english_word):
    """
    Create a layout image with a video area and two word boxes:
    left = Arabic word (with Tunisia flag), right = English word (with English flag).
    """
    try:
        ARABIC_FLAG_PATH = os.path.join(flags_path, "tunisia_flag.png")
        ENGLISH_FLAG_PATH = os.path.join(flags_path, "english_flag.png")
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        # Video content box
        content_box_width = int(width * 0.55)
        content_box_height = int(height * 0.55)
        content_box_x1 = (width - content_box_width) // 2
        content_box_y1 = int(height * 0.12)
        content_box_x2 = content_box_x1 + content_box_width
        content_box_y2 = content_box_y1 + content_box_height

        # Outer decorative box
        padding = int(width * 0.02)
        video_box = [
            content_box_x1 - padding,
            content_box_y1 - padding,
            content_box_x2 + padding,
            content_box_y2 + padding,
        ]
        draw.rounded_rectangle(video_box, fill=box_color, radius=30)

        # Placeholder text (Latin only — safe)
        placeholder_font = get_font(int(height * 0.05))
        placeholder_text = "Video"
        text_x = content_box_x1 + (content_box_width - draw.textlength(placeholder_text, font=placeholder_font)) // 2
        text_y = content_box_y1 + (content_box_height - int(height * 0.05)) // 2
        draw.text((text_x, text_y), placeholder_text, fill=(100, 100, 100), font=placeholder_font)

        # Inner frame
        draw.rectangle(
            [content_box_x1, content_box_y1, content_box_x2, content_box_y2],
            outline=(0, 0, 0),
            width=4,
        )

        # Word boxes
        word_box_width = int(width * 0.4)
        word_box_height = int(height * 0.15)
        word_box_y1 = content_box_y2 + int(height * 0.1)
        word_box_y2 = word_box_y1 + word_box_height

        # Arabic box (left)
        arabic_box_x1 = int(width * 0.05)
        arabic_box_x2 = arabic_box_x1 + word_box_width
        draw.rounded_rectangle(
            [arabic_box_x1, word_box_y1, arabic_box_x2, word_box_y2], fill=box_color, radius=20
        )

        # English box (right)
        english_box_x1 = int(width * 0.55)
        english_box_x2 = english_box_x1 + word_box_width
        draw.rounded_rectangle(
            [english_box_x1, word_box_y1, english_box_x2, word_box_y2], fill=box_color, radius=20
        )

        # Flags
        flag_size = int(height * 0.08)
        try:
            arabic_flag = Image.open(ARABIC_FLAG_PATH).convert("RGBA")
            arabic_flag = arabic_flag.resize((flag_size, flag_size))
            flag_x = arabic_box_x1 + int(word_box_width * 0.05)
            flag_y = word_box_y1 + (word_box_height - flag_size) // 2
            background.paste(arabic_flag, (flag_x, flag_y), arabic_flag)

            english_flag = Image.open(ENGLISH_FLAG_PATH).convert("RGBA")
            english_flag = english_flag.resize((flag_size, flag_size))
            flag_x = english_box_x1 + int(word_box_width * 0.05)
            flag_y = word_box_y1 + (word_box_height - flag_size) // 2
            background.paste(english_flag, (flag_x, flag_y), english_flag)
        except Exception as e:
            print(f"Warning: could not load flags: {e}")

        # Arabic / English words — same vertical center using real ink bbox (fonts differ in metrics)
        arabic_font = get_font(int(height * 0.06), arabic=True)
        english_font = get_font(int(height * 0.06))
        english_display = english_word.title()

        arabic_text_width = draw.textlength(arabic_word, font=arabic_font, **RTL)
        arabic_text_x = arabic_box_x1 + (word_box_width - int(arabic_text_width)) // 2
        arabic_text_y = _center_text_y_in_box(
            draw, arabic_word, arabic_font, word_box_y1, word_box_height, rtl=True
        )
        draw.text((arabic_text_x, arabic_text_y), arabic_word, fill=(0, 0, 0), font=arabic_font, **RTL)

        english_text_width = draw.textlength(english_display, font=english_font)
        english_text_x = english_box_x1 + (word_box_width - int(english_text_width)) // 2
        english_text_y = _center_text_y_in_box(
            draw, english_display, english_font, word_box_y1, word_box_height, rtl=False
        )
        draw.text(
            (english_text_x, english_text_y),
            english_display,
            fill=(0, 0, 0),
            font=english_font,
        )

        background.save(output_path)
        print(f"Video layout image saved: {output_path}")

    except Exception as e:
        print(f"Error creating video layout image: {e}")


def create_quiz_image(
    background_path,
    output_path,
    options,
    correct_index=None,
    output_path_correct=None,
):
    """
    Create a quiz image showing two English word options side by side.
    Options are English words (the learning target).
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        box_color = get_dominant_color(background_path)
        option_box_width = int(width * 0.4)
        option_box_height = int(height * 0.15)

        def draw_quiz_image(image, highlight_index=None):
            draw = ImageDraw.Draw(image)

            img_box_width = int(width * 0.55)
            img_box_height = int(height * 0.55)
            img_box_x1 = (width - img_box_width) // 2
            img_box_y1 = int(height * 0.12)
            img_box_x2 = img_box_x1 + img_box_width
            img_box_y2 = img_box_y1 + img_box_height

            padding = int(width * 0.02)
            draw.rounded_rectangle(
                [img_box_x1 - padding, img_box_y1 - padding, img_box_x2 + padding, img_box_y2 + padding],
                fill=box_color,
                radius=30,
            )

            draw.rectangle(
                [img_box_x1, img_box_y1, img_box_x2, img_box_y2],
                outline=(0, 0, 0),
                width=4,
            )

            # Placeholder — two separate lines, each with the correct font
            ph_font_lat = get_font(int(height * 0.045))
            ph_font_ar = get_font(int(height * 0.045), arabic=True)
            ph_total_h = int(height * 0.045) * 2 + 10  # approximate
            ph_y = img_box_y1 + (img_box_height - ph_total_h) // 2
            draw_bilingual(
                draw,
                "Image",
                "صورة",
                img_box_x1 + img_box_width // 2,
                ph_y,
                ph_font_lat,
                ph_font_ar,
                text_color=(130, 130, 130),
            )

            # Answer options (pure English words, LTR with Latin font)
            option_y = img_box_y2 + int(height * 0.1)
            option_positions = [
                (int(width * 0.05), option_y),
                (int(width * 0.55), option_y),
            ]
            option_font_en = get_font(int(height * 0.06))
            letter_font = get_font(int(height * 0.06))

            for i, (x, y) in enumerate(option_positions):
                if i < len(options):
                    fill_color = (144, 238, 144) if i == highlight_index else box_color

                    draw.rounded_rectangle(
                        [x, y, x + option_box_width, y + option_box_height],
                        fill=fill_color,
                        radius=20,
                    )

                    # Letter label — Latin font only
                    letter = chr(65 + i)
                    letter_x = x + int(option_box_width * 0.06)
                    letter_y = y + (option_box_height - int(height * 0.06)) // 2
                    draw.text((letter_x, letter_y), f"{letter}:", fill=(0, 0, 0), font=letter_font)

                    # English word — Latin font, centred in each option box
                    option_text = options[i].title()
                    option_text_width = draw.textlength(option_text, font=option_font_en)
                    word_x = x + (option_box_width - option_text_width) // 2
                    word_y = letter_y
                    draw.text((word_x, word_y), option_text, fill=(0, 0, 0), font=option_font_en)

        quiz_image = background.copy()
        draw_quiz_image(quiz_image)
        quiz_image.save(output_path)
        print(f"Quiz image saved: {output_path}")

        if correct_index is not None and output_path_correct is not None:
            correct_image = background.copy()
            draw_quiz_image(correct_image, highlight_index=correct_index)
            correct_image.save(output_path_correct)
            print(f"Quiz correct image saved: {output_path_correct}")

    except Exception as e:
        print(f"Error creating quiz image: {e}")


def create_goodbye_image(background_path, output_path):
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        text_box_width = int(width * 0.8)
        text_box_height = int(height * 0.5)
        text_box_x1 = (width - text_box_width) // 2
        text_box_y1 = (height - text_box_height) // 2
        text_box_x2 = text_box_x1 + text_box_width
        text_box_y2 = text_box_y1 + text_box_height

        draw.rounded_rectangle(
            [text_box_x1, text_box_y1, text_box_x2, text_box_y2], fill=box_color, radius=20
        )

        cx = width // 2

        # Arabic thank-you — native RTL via libraqm
        thanks_font_ar = get_font(int(height * 0.07), arabic=True)
        arabic_text = "شكراً لمشاركتك!"
        arabic_width = draw.textlength(arabic_text, font=thanks_font_ar, **RTL)
        arabic_x = cx - arabic_width // 2
        arabic_y = text_box_y1 + int(text_box_height * 0.18)
        draw.text((arabic_x, arabic_y), arabic_text, fill=(0, 0, 0), font=thanks_font_ar, **RTL)

        # English thank-you — pure Latin, Latin font
        thanks_font = get_font(int(height * 0.07))
        english_text = "Thank you for participating!"
        english_width = draw.textlength(english_text, font=thanks_font)
        english_x = cx - english_width // 2
        english_y = text_box_y1 + int(text_box_height * 0.52)
        draw.text((english_x, english_y), english_text, fill=(0, 0, 0), font=thanks_font)

        # Goodbye line below box — "See you soon!" (Latin) + "إلى اللقاء" (Arabic) on two lines
        bye_font_lat = get_font(int(height * 0.045))
        bye_font_ar = get_font(int(height * 0.045), arabic=True)
        bye_y = text_box_y2 + int(height * 0.04)
        draw_bilingual(
            draw,
            "See you soon!",
            "إلى اللقاء",
            cx,
            bye_y,
            bye_font_lat,
            bye_font_ar,
            bg_color=(255, 255, 255),
        )

        background.save(output_path)
        print(f"Goodbye image saved: {output_path}")

    except Exception as e:
        print(f"Error creating goodbye image: {e}")


def create_layouts(theme):
    IMAGE_PATH = os.path.join(".", "moviegen", "img")
    FLAGS_PATH = os.path.join(IMAGE_PATH, "flags")
    LAYOUT_PATH = os.path.join(IMAGE_PATH, "background")
    VOCABULARY_FILE = os.path.join(".", "prompts", f"{theme}.json")
    OUTPUT_DIR = os.path.join(".", "moviegen", "layouts")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    background_images = glob.glob(f"{LAYOUT_PATH}/*.png") + glob.glob(f"{LAYOUT_PATH}/*.jpg")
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
        print(f"Error: invalid JSON in '{VOCABULARY_FILE}'.")
        return

    for topic, entries in data.items():
        if topic == "script":
            continue

        if not entries:
            print(f"Warning: no entries for topic '{topic}'.")
            continue

        # Welcome image
        welcome_bg = random.choice(background_images)
        os.makedirs(f"{OUTPUT_DIR}/{topic}", exist_ok=True)
        welcome_output = os.path.join(OUTPUT_DIR, topic, "welcome.png")
        create_welcome_image(welcome_bg, welcome_output, topic.title())

        arabic_words = []
        all_english_words = []
        word_mappings = {}

        for english_word, info in entries.items():
            arabic = info.get("translation")
            if not arabic:
                continue

            arabic_words.append(arabic)
            all_english_words.append(english_word)
            word_mappings[arabic] = {
                "english": english_word,
                "image_prompt": info.get("image_prompt", ""),
                "arabic_script": info.get("arabic_script", {}),
                "english_script": info.get("english_script", {}),
                "distractor_idx": info.get("distractor_idx", 0),
            }

            # Video layout image (Arabic word left, English word right)
            layout_bg = random.choice(background_images)
            layout_output = os.path.join(
                OUTPUT_DIR,
                topic,
                f"video_{english_word.replace(' ', '_')}.png",
            )
            create_video_image(layout_bg, FLAGS_PATH, layout_output, arabic, english_word)

        used_english_words = set()

        available_arabic_words = [
            w for w in arabic_words if word_mappings[w]["english"] not in used_english_words
        ]
        random.shuffle(available_arabic_words)

        for i, quiz_arabic_word in enumerate(available_arabic_words):
            quiz_bg = random.choice(background_images)
            word_info = word_mappings[quiz_arabic_word]
            correct_english = word_info["english"]
            correct_arabic = quiz_arabic_word
            distractor_pos = word_info["distractor_idx"]
            distractor_english = word_info["english_script"].get("distractor", "")

            if distractor_pos in (0, 1):
                quiz_options = [None, None]
                quiz_options[distractor_pos] = distractor_english
                quiz_options[1 - distractor_pos] = correct_english
            else:
                quiz_options = [correct_english, distractor_english]
                random.shuffle(quiz_options)

            correct_index = quiz_options.index(correct_english)

            quiz_filename = f"quiz_{i + 1}_{correct_english.replace(' ', '_').lower()}"
            quiz_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_filename}_{distractor_pos}.png")
            quiz_correct_output = os.path.join(
                OUTPUT_DIR, topic, f"{quiz_filename}_{distractor_pos}_correct.png"
            )

            create_quiz_image(
                background_path=quiz_bg,
                output_path=quiz_output,
                options=quiz_options,
                correct_index=correct_index,
                output_path_correct=quiz_correct_output,
            )

        quiz_intro_filename = f"quiz_{len(available_arabic_words) + 1}"
        quiz_intro_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_intro_filename}.png")
        create_quiz_intro_outro(
            background_path=quiz_bg, output_path=quiz_intro_output, topic=topic.title()
        )

        quiz_outro_filename = "quiz_0"
        quiz_outro_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_outro_filename}.png")
        create_quiz_intro_outro(
            background_path=quiz_bg, output_path=quiz_outro_output, topic=topic.title(), done=True
        )

        # Goodbye image
        goodbye_bg = random.choice(background_images)
        goodbye_output = os.path.join(OUTPUT_DIR, topic, "goodbye.png")
        create_goodbye_image(goodbye_bg, goodbye_output)

        print(f"\nLayouts for topic '{topic}' created!")
