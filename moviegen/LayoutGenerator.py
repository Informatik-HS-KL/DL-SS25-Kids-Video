import random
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
        print(f"Fehler: Vokabeldatei '{filepath}' nicht gefunden.")
        return None
    except json.JSONDecodeError:
        print(f"Fehler: Ungültiges JSON-Format in '{filepath}'.")
        return None


def get_font(size):
    """Load font with standard fallback option"""
    FONT_PATH = os.path.join(".", "moviegen", "fonts", "Roboto-Black.ttf")
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except IOError:
        print(f"Schriftart '{FONT_PATH}' nicht gefunden. Verwende Standardschriftart.")
        return ImageFont.load_default()


def draw_text_with_background(
    draw, text, position, font, text_color=(0, 0, 0), bg_color=(255, 255, 255)
):
    """Draw Textboxes for better readability"""
    text_bbox = draw.textbbox(position, text, font=font)
    draw.rounded_rectangle(text_bbox, fill=bg_color, radius=20)
    draw.text(position, text, fill=text_color, font=font)
    return text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]  # Breite, Höhe


def get_dominant_color(image_path, num_colors=5):
    """Find the most dominant color of an image"""
    try:
        img = Image.open(image_path).convert("RGB")
        width, height = img.size
        pixels = list(img.getdata())
        from collections import Counter

        color_counts = Counter(pixels)
        most_common = color_counts.most_common(num_colors)
        # Gib die erste (häufigste) Farbe mit etwas Transparenz zurück
        if most_common:
            return most_common[0][0]
        else:
            return (255, 255, 255)  # Fallback
    except Exception as e:
        print(f"Fehler beim Ermitteln der dominanten Farbe: {e}")
        return (255, 255, 255)  # Fallback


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

        # Großer Titelbereich in der Mitte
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

        # Begrüßungstext oben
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

        # Thema in der Mitte
        topic_font = get_font(int(height * 0.08))
        topic_width = draw.textlength(topic, font=topic_font)
        topic_x = title_box_x1 + (title_box_width - topic_width) // 2
        topic_y = title_box_y1 + (title_box_height - int(height * 0.08)) // 2
        draw.text((topic_x, topic_y), topic, fill=(0, 0, 0), font=topic_font)

        # Untertitel
        subtitle_font = get_font(int(height * 0.04))
        subtitle_text = "Deutsch - Englisch Lernvideo"
        subtitle_width = draw.textlength(subtitle_text, font=subtitle_font)
        subtitle_x = title_box_x1 + (title_box_width - subtitle_width) // 2
        subtitle_y = title_box_y2 + int(height * 0.05)
        draw_text_with_background(
            draw, subtitle_text, (subtitle_x, subtitle_y), subtitle_font
        )

        background.save(output_path)
        print(f"Begrüßungsbild gespeichert unter: {output_path}")

    except Exception as e:
        print(f"Fehler beim Erstellen des Begrüßungsbildes: {e}")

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

        # Großer Titelbereich in der Mitte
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

        # Thema in der Mitte
        topic_font = get_font(int(height * 0.08))
        topic_quiz_text = topic + " Quiz"
        topic_quiz_text_width = draw.textlength(topic_quiz_text, font=topic_font)
        topic_x = title_box_x1 + (title_box_width - topic_quiz_text_width) // 2
        topic_y = title_box_y1 + (title_box_height - int(height * 0.08)) // 2
        draw.text((topic_x, topic_y), topic_quiz_text, fill=(0, 0, 0), font=topic_font)

        # Untertitel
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
        print(f"Quizintro gespeichert unter: {output_path}")

    except Exception as e:
        print(f"Fehler beim Erstellen des Begrüßungsbildes: {e}")


def create_video_image(background_path, flags_path, output_path, german_word, english_word):
    """
    Erstellt ein Bild mit Videobereich und Übersetzungen mit übernommener Hintergrundfarbe.

    Args:
        background_path (str): Pfad zum Hintergrundbild
        output_path (str): Pfad zum Speichern des Bildes
        german_word (str): Das deutsche Wort
        english_word (str): Das englische Wort
    """
    try:
        GERMAN_FLAG_PATH = os.path.join(flags_path, "german_flag.png")
        ENGLISH_FLAG_PATH = os.path.join(flags_path, "english_flag.png")
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        # Video-Inhaltsbox (kleinere Box)
        content_box_width = int(width * 0.55)
        content_box_height = int(height * 0.55)
        content_box_x1 = (width - content_box_width) // 2
        content_box_y1 = int(height * 0.12)
        content_box_x2 = content_box_x1 + content_box_width
        content_box_y2 = content_box_y1 + content_box_height

        # Größere dekorative Box als Hintergrund
        padding = int(width * 0.02)
        video_box = [
            content_box_x1 - padding,
            content_box_y1 - padding,
            content_box_x2 + padding,
            content_box_y2 + padding,
        ]
        draw.rounded_rectangle(video_box, fill=box_color, radius=30)

        # Video-Platzhaltertext
        placeholder_font = get_font(int(height * 0.05))
        placeholder_text = "Video"
        text_x = content_box_x1 + (content_box_width - draw.textlength(placeholder_text, font=placeholder_font)) // 2
        text_y = content_box_y1 + (content_box_height - int(height * 0.05)) // 2
        draw.text((text_x, text_y), placeholder_text, fill=(100, 100, 100), font=placeholder_font)

        # Innere schwarze Box als eigentlicher "Video-Frame"
        draw.rectangle(
            [content_box_x1, content_box_y1, content_box_x2, content_box_y2],
            outline=(0, 0, 0),
            width=4,
        )

        # draw.rounded_rectangle(
        #     [video_box_x1, video_box_y1, video_box_x2, video_box_y2], fill=box_color, radius=20
        # )

        # Textboxen für Deutsch und Englisch
        word_box_width = int(width * 0.4)
        word_box_height = int(height * 0.15)
        word_box_y1 = content_box_y2 + int(height * 0.1)
        word_box_y2 = word_box_y1 + word_box_height

        # Deutsche Box (links)
        german_box_x1 = int(width * 0.05)
        german_box_x2 = german_box_x1 + word_box_width

        draw.rounded_rectangle(
            [german_box_x1, word_box_y1, german_box_x2, word_box_y2], fill=box_color, radius=20
        )

        # Englische Box (rechts)
        english_box_x1 = int(width * 0.55)
        english_box_x2 = english_box_x1 + word_box_width

        draw.rounded_rectangle(
            [english_box_x1, word_box_y1, english_box_x2, word_box_y2], fill=box_color, radius=20
        )

        # Flaggen laden und einfügen (falls vorhanden)
        flag_size = int(height * 0.08)
        try:
            # Deutsche Flagge
            german_flag = Image.open(GERMAN_FLAG_PATH).convert("RGBA")
            german_flag = german_flag.resize((flag_size, flag_size))
            flag_x = german_box_x1 + int(word_box_width * 0.1)
            flag_y = word_box_y1 + (word_box_height - flag_size) // 2
            background.paste(german_flag, (flag_x, flag_y), german_flag)

            # Englische Flagge
            english_flag = Image.open(ENGLISH_FLAG_PATH).convert("RGBA")
            english_flag = english_flag.resize((flag_size, flag_size))
            flag_x = english_box_x1 + int(word_box_width * 0.1)
            flag_y = word_box_y1 + (word_box_height - flag_size) // 2
            background.paste(english_flag, (flag_x, flag_y), english_flag)
        except Exception as e:
            print(f"Warnung: Konnte Flaggen nicht laden: {e}")

        # Text für die Wörter
        word_font = get_font(int(height * 0.06))

        # Deutsches Wort
        german_text_x = german_box_x1 + int(word_box_width * 0.33)
        german_text_y = word_box_y1 + (word_box_height - int(height * 0.06)) // 2
        draw.text(
            (german_text_x, german_text_y), german_word.capitalize(), fill=(0, 0, 0), font=word_font
        )

        # Englisches Wort
        english_text_x = english_box_x1 + int(word_box_width * 0.33)
        english_text_y = word_box_y1 + (word_box_height - int(height * 0.06)) // 2
        draw.text(
            (english_text_x, english_text_y),
            english_word.capitalize(),
            fill=(0, 0, 0),
            font=word_font,
        )

        background.save(output_path)
        print(f"Videobild gespeichert unter: {output_path}")

    except Exception as e:
        print(f"Fehler beim Erstellen des Videobildes: {e}")


def create_quiz_image(
    background_path,
    output_path,
    options,
    correct_index=None,
    output_path_correct=None
):
    """
    Erstellt ein Quiz-Bild mit Bildbereich (wie bei Video-Seite) und zwei
    Auswahlmöglichkeiten nebeneinander mit gleichen Maßen wie bei der Video-Seite.
    Optional: Erstellt ein weiteres Bild mit der richtigen Antwort grün markiert.

    Args:
        background_path (str): Pfad zum Hintergrundbild
        output_path (str): Pfad zum Speichern des normalen Quizbildes
        options (list): Liste mit zwei Wörtern für die Auswahlmöglichkeiten
        correct_index (int, optional): Index der richtigen Antwort (0 oder 1)
        output_path_correct (str, optional): Pfad zum Speichern des Bildes mit korrekter Antwort
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        box_color = get_dominant_color(background_path)
        option_box_width = int(width * 0.4)
        option_box_height = int(height * 0.15)

        def draw_quiz_image(image, highlight_index=None):
            draw = ImageDraw.Draw(image)

            # Titel
            # title_font = get_font(int(height * 0.06))
            # title_text = "Wähle das richtige Wort / Choose the correct word"
            # title_width = draw.textlength(title_text, font=title_font)
            # title_x = (width - title_width) // 2
            # title_y = int(height * 0.025)
            # draw_text_with_background(draw, title_text, (title_x, title_y), title_font)

            # Innere Bildbox
            img_box_width = int(width * 0.55)
            img_box_height = int(height * 0.55)
            img_box_x1 = (width - img_box_width) // 2
            img_box_y1 = int(height * 0.12)
            img_box_x2 = img_box_x1 + img_box_width
            img_box_y2 = img_box_y1 + img_box_height

            # Äußere runde Box
            padding = int(width * 0.02)
            draw.rounded_rectangle(
                [img_box_x1 - padding, img_box_y1 - padding, img_box_x2 + padding, img_box_y2 + padding],
                fill=box_color,
                radius=30,
            )

            # Innenrahmen für das Bild selbst
            draw.rectangle(
                [img_box_x1, img_box_y1, img_box_x2, img_box_y2],
                outline=(0, 0, 0),
                width=4
            )

            # Bild-Platzhaltertext
            placeholder_font = get_font(int(height * 0.05))
            placeholder_text = "Bild / Image"
            text_x = img_box_x1 + (img_box_width - draw.textlength(placeholder_text, font=placeholder_font)) // 2
            text_y = img_box_y1 + (img_box_height - int(height * 0.1)) // 2
            draw.text((text_x, text_y), placeholder_text, fill=(100, 100, 100), font=placeholder_font)

    
            # Antwortmöglichkeiten (2 nebeneinander)
            option_y = img_box_y2 + int(height * 0.1)
            option_positions = [
                (int(width * 0.05), option_y),  # links
                (int(width * 0.55), option_y),  # rechts
            ]
            option_font = get_font(int(height * 0.06))

            for i, (x, y) in enumerate(option_positions):
                if i < len(options):
                    # Boxfarbe: grün, wenn hervorgehoben (richtige Antwort), sonst normal
                    fill_color = (144, 238, 144) if i == highlight_index else box_color  # hellgrün

                    draw.rounded_rectangle(
                        [x, y, x + option_box_width, y + option_box_height],
                        fill=fill_color,
                        radius=20,
                    )

                    # Buchstabe für die Option
                    letter = chr(65 + i)  # A, B
                    letter_x = x + int(option_box_width * 0.06)
                    letter_y = y + (option_box_height - int(height * 0.06)) // 2
                    draw.text((letter_x, letter_y), f"{letter}:", fill=(0, 0, 0), font=option_font)

                    # Wort für die Option
                    word_x = x + int(option_box_width * 0.2)
                    word_y = letter_y
                    draw.text((word_x, word_y), options[i].capitalize(), fill=(0, 0, 0), font=option_font)

        # Normal quiz
        quiz_image = background.copy()
        draw_quiz_image(quiz_image)
        quiz_image.save(output_path)
        print(f"Quizbild gespeichert unter: {output_path}")

        # Paint right answer green
        if correct_index is not None and output_path_correct is not None:
            correct_image = background.copy()
            draw_quiz_image(correct_image, highlight_index=correct_index)
            correct_image.save(output_path_correct)
            print(f"Quizbild mit richtiger Antwort gespeichert unter: {output_path_correct}")

    except Exception as e:
        print(f"Fehler beim Erstellen des Quizbildes: {e}")


def create_goodbye_image(background_path, output_path):
    """
    Erstellt ein Verabschiedungsbild mit zweisprachigem Dankestext und übernommener Hintergrundfarbe.

    Args:
        background_path (str): Pfad zum Hintergrundbild
        output_path (str): Pfad zum Speichern des Bildes
    """
    try:
        background = Image.open(background_path).convert("RGBA")
        width, height = background.size
        draw = ImageDraw.Draw(background)

        box_color = get_dominant_color(background_path)

        # Großer Textbereich in der Mitte
        text_box_width = int(width * 0.8)
        text_box_height = int(height * 0.5)
        text_box_x1 = (width - text_box_width) // 2
        text_box_y1 = (height - text_box_height) // 2
        text_box_x2 = text_box_x1 + text_box_width
        text_box_y2 = text_box_y1 + text_box_height

        draw.rounded_rectangle(
            [text_box_x1, text_box_y1, text_box_x2, text_box_y2], fill=box_color, radius=20
        )

        # Deutscher Dankestext
        thanks_font = get_font(int(height * 0.07))
        german_text = "Vielen Dank fürs Mitmachen!"
        german_width = draw.textlength(german_text, font=thanks_font)
        german_x = text_box_x1 + (text_box_width - german_width) // 2
        german_y = text_box_y1 + int(text_box_height * 0.25)
        draw.text((german_x, german_y), german_text, fill=(0, 0, 0), font=thanks_font)

        # Englischer Dankestext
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
        print(f"Verabschiedungsbild gespeichert unter: {output_path}")

    except Exception as e:
        print(f"Fehler beim Erstellen des Verabschiedungsbildes: {e}")


def create_layouts(theme):
    """
    Generiert alle vier Bildtypen basierend auf dem neuen JSON-Format des geladenen Themas.
    """
    
    IMAGE_PATH = os.path.join(".", "moviegen", "img")
    FLAGS_PATH = os.path.join(IMAGE_PATH, "flags")
    LAYOUT_PATH = os.path.join(IMAGE_PATH, "background")
    VOCABULARY_FILE = os.path.join(".", "prompts", f"{theme}.json")
    OUTPUT_DIR = os.path.join(".", "moviegen", "layouts")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    background_images = glob.glob(f"{LAYOUT_PATH}/*.png") + glob.glob(f"{LAYOUT_PATH}/*.jpg")
    print(LAYOUT_PATH)
    print(glob.glob(f"{LAYOUT_PATH}/*.png") + glob.glob(f"{LAYOUT_PATH}/*.jpg"))
    if not background_images:
        print("Fehler: Keine Hintergrundbilder im Verzeichnis gefunden.")
        return

    try:
        with open(VOCABULARY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Fehler: Vokabular-Datei '{VOCABULARY_FILE}' nicht gefunden.")
        return
    except json.JSONDecodeError:
        print(f"Fehler: Vokabular-Datei '{VOCABULARY_FILE}' enthält ungültiges JSON.")
        return

    # script_data = data.get("script", {})

    for topic, entries in data.items():
        if topic == "script":
            continue

        if not entries:
            print(f"Warnung: Keine Einträge für das Thema '{topic}' gefunden.")
            continue

        # topic_safe = "".join(c if c.isalnum() else "_" for c in topic.split("/")[0].rstrip())

        # Willkommensbild
        welcome_bg = random.choice(background_images)
        
        # create topic output dir
        os.makedirs(f"{OUTPUT_DIR}/{topic}", exist_ok=True)

        welcome_output = os.path.join(OUTPUT_DIR, topic, f"welcome.png")
        create_welcome_image(
            welcome_bg,
            welcome_output,
            topic
        )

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
                "english_script": info.get("english_script", {})
            }

            # Video-Bild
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
        available_german_words = [w.capitalize() for w in german_words if word_mappings[w]["english"] not in used_english_words]
        random.shuffle(available_german_words)

        for i in range(len(available_german_words)):
            quiz_bg = random.choice(background_images)

            quiz_german_word = available_german_words[i]
            correct_english = word_mappings[quiz_german_word]["english"]
            used_english_words.add(correct_english)

            # Exclude the correct answer and previously used distractors
            remaining_distractors = [w for w in all_english_words if w != correct_english and w not in used_english_words]
            
            # Fallback: if not enough unique distractors, reuse others (but still different from correct)
            if not remaining_distractors:
                remaining_distractors = [w for w in all_english_words if w != correct_english]

            distractor = random.choice(remaining_distractors)

            quiz_options = [correct_english, distractor]
            random.shuffle(quiz_options)
            correct_index = quiz_options.index(correct_english)

            quiz_filename = f"quiz_{i + 1}_{correct_english.replace(' ', '_').lower()}"
            quiz_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_filename}.png")
            quiz_correct_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_filename}_correct.png")

            create_quiz_image(
                background_path=quiz_bg,
                output_path=quiz_output,
                options=quiz_options,
                correct_index=correct_index,
                output_path_correct=quiz_correct_output,
            )

        quiz_intro_filename = f"quiz_{len(available_german_words)+1}"
        quiz_intro_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_intro_filename}.png")
        create_quiz_intro_outro(background_path=quiz_bg,output_path=quiz_intro_output, topic=topic,)

        quiz_outro_filename = f"quiz_0"
        quiz_outro_output = os.path.join(OUTPUT_DIR, topic, f"{quiz_outro_filename}.png")        
        create_quiz_intro_outro(background_path=quiz_bg,output_path=quiz_outro_output, topic=topic, done=True)

        # Abschiedsbild
        goodbye_bg = random.choice(background_images)
        goodbye_output = os.path.join(OUTPUT_DIR, topic,f"goodbye.png")
        create_goodbye_image(
            goodbye_bg,
            goodbye_output
        )

        print(f"\nVorlagen für Thema '{topic}' wurden erstellt!")


# if __name__ == "__main__":
#     vocabulary_data = load_vocabulary(VOCABULARY_FILE)
#     if vocabulary_data:
#         generate_all_templates(vocabulary_data)
