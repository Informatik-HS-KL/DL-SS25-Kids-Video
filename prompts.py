from openai import OpenAI
from typing import Dict
from dotenv import load_dotenv
import json
import os

class PromptFactory:
    def __init__(self):
        load_dotenv()
        self._client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    def _get_fetch_prompts_prompt(self, category: str) -> str:
        return f"""
        Task: Based on the category {category}, create the following:
        1. Word Pairs (10 Total):
            - Think of exact 10 simple, preschool-friendly words.
            - Each word should have a German translation.
            - You MUST generate 10 simple word pairs (German + English translation)!
            - If fewer than 10 are provided, you MUST retry until the count is correct!  
            - Ensure the words are basic and appropriate for preschool children.
            - For the quiz questions, ensure each word has a distractor (a word from your list, that is not the correct answer).
            - Add a "distractor_idx" field to each word pair, indicating the position of the distractor in the quiz options (random number 0 or 1).

        2. Image Generation Prompts
        For each of the ten word pairs, create a detailed image prompt with these strict guideline:
            - First at all, the sructure of the image generation prompt should ALWAYS be like this AND NOT MORE!: ppstyle, an adorable character object of this [DEFINED_OBJECT] (show the whole [DEFINED_OBJECT]) with an integrated anthropomorphic face (large friendly cartoon eyes and a wide smile), set in a pastel environment and rendered in 3D.

        3. Video Generation Prompts
        For each of the ten word pairs, create a short video motion prompt that describes exactly how the character in the image moves.
            - Example: "The cute 3D character smiles and breathes softly. Very slow, minimal static idle motion. Static camera."
            - CRITICAL: Do NOT describe fast actions like bouncing, jumping, twirling, or swinging. Keep the movement strictly to extremely slow, barely noticeable idle animations (like soft breathing, subtle wiggling, or slight blinking). The camera must remain completely static.

        4. Vocabulary Learning Video Scripts (Per Word Pair)
        For each word pair, write two short scripts (German + English) with:
            - 1st Sentence: "Here you see a..." (vary phrasing, e.g., "This is a...", "Look, a...")
            - 2nd Sentence: "It is a..." (vary phrasing, e.g., "This is the...", "That’s a...") 

            - Rules:
                - No adjectives (only simple nouns).
                - Always name the subject clearly.
                - Keep sentences short and simple (preschool level).
                - Vary sentence structure slightly for each word pair.

        Example (English):
            "Look, a cat!"

        Example (German):
            "Hier siehst du eine Katze!"

        5. Full Video Script (Category-Level)
        Write a simple, engaging script for the entire category, including:
            - Intro: Friendly greeting ("Hello kids! Today we will learn something about {category}!")
            - Outro: Encouraging closing ("Great job! You did so well! See you next time!")
            - Quiz Intro/Outro:
                - Intro example: "Let’s play a game! Can you name these {category}?"
                - Outro example: "Well done! You are so clever!"
            - Quiz Question:
                - Question example: "Which is the right English word?"
            - Rules:
                - Use extremely simple language (preschool level).
                - Keep it short, cheerful, and repetitive.
                
        6. Background Image Prompt
        Create ONE single image generation prompt for a thematic background image for the entire video.
            - The background should visually represent the category (e.g. a sunny farm for vegetables, a colorful market for fruits, a jungle for animals).
            - Style: soft, pastel, child-friendly illustrated environment. No characters, no text, no objects with faces.
            - The background must be wide, panoramic and suitable as a 16:9 video background.
            - Example: "A soft pastel farm scene with rolling green hills, a red barn, wooden fences and fluffy white clouds, illustrated in a gentle children's book style, wide panoramic background, no characters."

        7. Jingle Lyrics (3 Short Singalong Songs)
        Write 3 short, simple, rhyming children's song lyrics specifically about the category {category}.
        Each jingle has a different mood but all must clearly reference the topic.
            - intro_jingle: Welcoming, happy. 1 Verse (4 lines) + 1 Chorus (4 lines) + 1 Outro (2 lines).
            - quiz_jingle:  Curious, encouraging. 1 Verse (4 lines) + 1 Chorus (4 lines) + 1 Outro (2 lines).
            - outro_jingle: Triumphant, warm. 1 Verse (4 lines) + 1 Chorus (4 lines) + 1 Outro (2 lines).
        Rules:
            - The song must fit within 32 seconds of audio. Do NOT add a Bridge.
            - Each [Verse] and [Chorus] MUST have exactly 4 lines. Each [Outro] MUST have exactly 2 lines.
            - You MUST include an [Outro] section so the song can wind down naturally.
            - Do NOT use repetitive filler (e.g. do not end every line with the same word like "yay").
            - Each line must be unique and meaningful, not just a variation of the previous line.
            - Use ONLY simple words a preschool child understands.
            - Each line must rhyme (AABB or ABAB pattern).
            - Always name or reference the category {category} directly in the lyrics.
            - Do NOT use complex vocabulary, metaphors, or abstract concepts.
            - Use the ACE-Step format: [Verse], [Chorus], [Outro] sections.
        Example for category "fruits":
            "[Verse]\nApples, bananas, what do you see?\nOranges and grapes hanging from a tree.\nStrawberries are red and lemons are sour,\nLet's learn about fruits for half an hour!\n\n[Chorus]\nClap your hands and spin around,\nFruity fun is what we found!\nSing along and dance with me,\nFruits are fun as fun can be!\n\n[Outro]\nLa la la we had such fun,\nFruity learning time is done!"

        8. Jingle Video Prompt
        Create ONE motion prompt for a short loop-friendly animated jingle video.
            - Shows multiple {category} objects moving joyfully together.
            - Style: soft, pastel, 3D animated, lively and celebratory.
            - May bounce, sway, spin — more movement than subject videos.
            - No text, no faces on objects, no camera movement.

        9. Jingle Announcer Texts (3 pairs DE + EN)
        Short enthusiastic lines a friendly educator says BEFORE each jingle.
            - jingle_intro: Announces the intro song, reference {category}.
            - jingle_quiz: Builds excitement before the quiz jingle.
            - jingle_outro: Celebrates learning in the outro jingle.
        Rules: max 2 sentences, warm preschool-level language.

        Respond only with a JSON object containing exactly 10 word pairs (10 english words! using the following structure:
        "{category}" : {{
            "english_word": {{
                "translation": "german translation",
                "distractor_idx": 0 or 1 (randomly chosen),),
                "image_prompt": "prompt for image generation",
                "video_prompt": "prompt for video motion generation", 
                "english_script": {{
                    "here_you_see": "english here you see a ...",
                    "it_is_a": "english right it is a ...",
                    "word": "english_word",
                    "distractor": "another english_word"
                }},
                "german_script": {{
                    "here_you_see": "german here you see a ...",
                    "it_is_a": "german right it is a ...",
                    "word": "german_word",
                    "distractor": "another german_word"
                }}
            }},
            "
        }},
        "script": {{
            "intro_english": "intro to the video in english",
            "intro_german": "Intro zum Video auf Deutsch",
            "outro_english": "outro to the video in english",
            "outro_german": "Outro zum Video auf Deutsch",
            "intro_quiz_english": "intro to the quiz in english",
            "intro_quiz_german": "Intro zum Quiz auf Deutsch",
            "outro_quiz_english": "outro to the quiz in english",
            "outro_quiz_german": "Outro zum Quiz auf Deutsch",
            "quiz_question_english": "which is the right english word?",
            "quiz_question_german": "Welches ist das richtige englische Wort?",
            "quiz_delimiter_english": "or...",
            "quiz_delimiter_german": "oder...",
            "jingle_intro_english": "Time for a song about {category}! Let's sing together!",
            "jingle_intro_german": "Jetzt kommt ein Lied über {category}! Sing mit uns!",
            "jingle_quiz_english": "Before the quiz — let's sing a fun song!",
            "jingle_quiz_german": "Bevor das Quiz startet — ein Lied für euch!",
            "jingle_outro_english": "One last song — you were amazing today!",
            "jingle_outro_german": "Noch ein letztes Lied — du warst heute wundervoll!"
        }},
        "background_prompt": "a wide panoramic pastel background scene representing [category], illustrated in a children's book style, no characters, no faces, no text",
        "jingle_lyrics": {{
            "intro_jingle": "[Verse]\nSing along lyrics here...",
            "quiz_jingle": "[Verse]\nQuiz jingle lyrics here...",
            "outro_jingle": "[Verse]\nOutro jingle lyrics here..."
        }},
        "jingle_video_prompt": "A group of colorful 3D animated {category} objects bouncing and dancing joyfully together on a soft pastel stage, loop-friendly, bright cheerful lighting, no text"
        """

    def generate_prompts(self, category: str) -> Dict:
        try:
            output_dir = os.path.join('.', 'prompts')
            os.makedirs(output_dir, exist_ok=True)

            save_path = os.path.join(output_dir, f'{category}.json')

            if os.path.exists(save_path):
                print("File already exists. Loading from folder.")
                with open(save_path, 'r', encoding='utf-8') as file:
                    return json.load(file)

            fetch_prompts_prompt = self._get_fetch_prompts_prompt(category)

            response = self._client.chat.completions.create(
                model="gpt-5",
                messages=[{"role": "user", "content": fetch_prompts_prompt}],
                response_format={"type": "json_object"},
            )

            response_content = response.choices[0].message.content
            if not response_content:
                raise ValueError("Empty response from model")

            json_response = json.loads(response_content)

            with open(save_path, 'w', encoding="utf-8") as f:
                json.dump(json_response, f, indent=2, ensure_ascii=False)

            print(f"Prompts saved successfully to {save_path}")
            return json_response
        except Exception as e:
            raise RuntimeError(f"Failed to load or generate prompts for '{category}': {e}") from e

    def get_background_prompt(self, category: str) -> str:
        """Extract the background image prompt from already-generated prompts."""
        save_path = os.path.join('.', 'prompts', f'{category}.json')
        if not os.path.exists(save_path):
            raise RuntimeError(f"Prompts for '{category}' not found. Run generate_prompts first.")
        with open(save_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("background_prompt", f"A soft pastel wide background scene for a children's video about {category}, illustrated style, no characters, no text.")

    def get_jingle_lyrics(self, category: str) -> dict:
        """Extract the GPT-5 generated jingle lyrics from the cached prompts JSON."""
        save_path = os.path.join('.', 'prompts', f'{category}.json')
        if not os.path.exists(save_path):
            raise RuntimeError(f"Prompts for '{category}' not found. Run generate_prompts first.")
        with open(save_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        fallback = {
            "intro_jingle": (
                f"[Verse]\nWake up friends, it's time to learn,\n"
                f"So many {category} things to earn!\nLet's discover them today,\nSing along and shout hooray!\n\n"
                f"[Chorus]\nClap your hands and spin around,\nMake a happy joyful sound!\n"
                f"Learning {category}, me and you,\nUnderneath the sky so blue!"
            ),
            "quiz_jingle": (
                f"[Verse]\nIt's quiz time now, let's play a game,\n"
                f"Can you tell me the {category} name?\nLook and think and take a guess,\nYou can do it, you're the best!\n\n"
                f"[Chorus]\nPoint it out and shout it loud,\nYour answer makes us oh so proud!\n"
                f"Name the {category} that you see,\nYou're a star, just wait and see!"
            ),
            "outro_jingle": (
                f"[Verse]\nWe learned so much about {category} today,\n"
                f"You did so well in every way!\nRemember all the things you know,\nWatch your {category} knowledge grow!\n\n"
                f"[Chorus]\nClap your hands, hip hip hooray,\nWe learned {category} names today!\n"
                f"Come back soon and we will see,\nMore {category} for you and me!"
            ),
        }
        return data.get("jingle_lyrics", fallback)

    def get_jingle_video_prompt(self, category: str) -> str:
        """Extract the GPT-5 generated jingle video motion prompt from the cached prompts JSON."""
        save_path = os.path.join('.', 'prompts', f'{category}.json')
        if not os.path.exists(save_path):
            raise RuntimeError(f"Prompts for '{category}' not found. Run generate_prompts first.")
        with open(save_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # Fallback: generic dancing objects if GPT-5 didn't generate the field yet
        fallback = (
            f"The group of cute 3D {category} characters smile and dance joyfully together. "
            f"Soft, slow, loop-friendly celebratory motion. Static camera."
        )
        return data.get("jingle_video_prompt", fallback)
