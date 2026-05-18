from openai import OpenAI
from typing import Dict
from dotenv import load_dotenv
import json
import os

# ---------------------------------------------------------------------------
# Shared style constants used by ImageGenerator and VideoGenerator
# ---------------------------------------------------------------------------

IMAGE_STYLE_ANCHOR = (
    "flat 2D cartoon illustration, bold clean outlines, soft cel shading, "
    "pastel palette, storybook style, friendly rounded forms, even soft lighting, 4k"
)

IMAGE_NEGATIVE_PROMPT = (
    "photorealistic, 3d render, realistic photograph, text, letters, watermark, logo, "
    "grainy, noisy, harsh shadows, deformed, extra limbs, multiple subjects, "
    "empty background, abstract background, gradient background, plain background"
)

VIDEO_NEGATIVE_PROMPT = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, "
    "moving camera, camera shake, zoom, pan, cut, scene change, morphing, warping, "
    "identity change, new objects appearing, flickering, extra limbs, "
    "background change, background replacement, new background, different background, "
    "shifting background, regenerated background, background morph, "
    "appearing clouds, appearing leaves, appearing particles, moving scenery, "
    "parallax, environment change, text, watermark, logo"
)

# Per-category scene context used by build_image_prompt to ground backgrounds.
# Backgrounds use crisp, well-defined details with the same bold-outline cartoon
# style as the subject so LTX 2.3 treats them as fixed composition, not empty
# space to regenerate.
_CATEGORY_SCENE: dict[str, str] = {
    "fruits":     (
        "on a clearly drawn rustic wooden market stall with visible wood-grain planks, "
        "crisply outlined wooden crates and a few boldly drawn secondary fruits beside it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "vegetables": (
        "inside a clearly drawn wicker garden basket with visible weave lines, "
        "placed on sharply outlined green grass with a few boldly drawn leaves and small flowers behind it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "animals":    (
        "standing on clearly drawn grass with sharply outlined trees, bushes or rocks "
        "appropriate to its natural habitat behind it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "food":       (
        "presented on a clearly drawn wooden kitchen table with visible wood grain, "
        "sharply outlined kitchen items such as plates, a pot, or a cup beside it, "
        "a boldly drawn cartoon kitchen wall and shelf visible behind, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "vehicles":   (
        "on a clearly drawn cartoon road with visible lane markings, "
        "sharply outlined trees, houses, and lamp posts lining the road behind it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "colors":     (
        "shown as a large bold shape with clearly drawn smaller matching-color objects around it "
        "on a light pastel background with sharply outlined geometric decorations, "
        "flat 2D cartoon style with bold outlines on every element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "numbers":    (
        "as a large bold numeral with clearly drawn counting objects around it "
        "matching the number, sharply outlined on a light background with boldly drawn star or dot decorations, "
        "flat 2D cartoon style with bold outlines on every element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "shapes":     (
        "as a large bold cartoon shape with clearly drawn smaller matching shapes arranged around it, "
        "on a light background with sharply outlined decorative dots and lines, "
        "flat 2D cartoon style with bold outlines on every element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "clothing":   (
        "displayed on a clearly drawn colorful wooden hanger inside a boldly outlined cartoon wardrobe, "
        "visible wardrobe shelves and a few sharply drawn folded garments beside it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "body":       (
        "illustrated as a friendly rounded cartoon body part on a clearly drawn warm-colored background, "
        "with a few sharply outlined simple decorative elements such as stars or small hearts around it, "
        "flat 2D cartoon style with bold outlines on every element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "weather":    (
        "filling a clearly drawn cartoon sky scene with boldly outlined matching weather elements "
        "such as clouds, raindrops, snowflakes, or sun rays drawn with full visible detail, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "sports":     (
        "on a clearly drawn cartoon sports field with visible field markings and lines, "
        "boldly outlined crowd figures and simple spectator stands behind it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "music":      (
        "in a clearly drawn colorful music room with boldly outlined musical notes, "
        "a sharply drawn staff lines background and small cartoon instruments beside it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "space":      (
        "floating in a clearly drawn cartoon starry space scene with boldly outlined "
        "rounded planets, stars, and a cartoon rocket or moon visible behind it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "ocean":      (
        "in a clearly drawn bright cartoon underwater scene with boldly outlined coral, "
        "seaweed, small fish, and visible water-surface ripple lines behind it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "insects":    (
        "perched on a clearly drawn green leaf or flower with visible veins and petal outlines, "
        "sharply drawn grass blades and a few small boldly outlined flowers in the background, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "tools":      (
        "resting on a clearly drawn cartoon workbench with visible wood planks, "
        "boldly outlined tools such as a hammer, screwdriver, and ruler arranged beside it, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "alphabet":   (
        "on a clearly drawn friendly cartoon chalkboard or learning poster with sharply outlined "
        "stars, pencils, and books at the edges, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
    "letters":    (
        "on a clearly drawn friendly cartoon chalkboard or learning poster with sharply outlined "
        "stars, pencils, and books at the edges, "
        "flat 2D cartoon style with bold outlines on every background element, "
        "no blur, every element fully visible and sharply defined"
    ),
}


def normalize_prompt_bundle(data: dict, category: str) -> dict:
    """
    Force vocabulary under the exact CLI topic key and keep only `script` alongside it.
    Prevents picking the wrong top-level key (e.g. ordering bugs with `script`).
    """
    if not isinstance(data, dict):
        raise TypeError("OpenAI response must decode to a JSON object")
    script = data.get("script")
    if not isinstance(script, dict):
        raise ValueError("Model JSON must include a top-level 'script' object")

    object_keys = [k for k, v in data.items() if k != "script" and isinstance(v, dict)]
    vocab = None

    if category in data and isinstance(data[category], dict):
        vocab = data[category]
    else:
        same_ci = [k for k in object_keys if k.lower() == category.lower()]
        if len(same_ci) == 1:
            vocab = data[same_ci[0]]
        elif len(object_keys) == 1:
            vocab = data[object_keys[0]]
        else:
            raise ValueError(
                "Could not map vocabulary to the requested topic "
                f"{category!r}. Expected one vocabulary object (plus 'script'); "
                f"got object keys {object_keys!r}."
            )

    return {category: vocab, "script": script}


class PromptFactory:
    _VIDEO_PROMPT_TEMPLATE = (
        "A {subject}. "
        "{subject_cap} performs only a very subtle idle animation — a tiny breathing-like "
        "bob or a slight rhythmic pulse, at most a few pixels of movement. "
        "The background is completely static and unchanged — a still painting, "
        "identical in every frame from start to finish. "
        "No background motion, no parallax, no new background elements whatsoever. "
        "Locked-off camera, no zoom, no pan, no shake, no cuts, no scene transitions. "
        "Same subject, same colors, same shapes, same background composition in every frame. "
        "No new objects, no text, no logos, no watermarks."
    )

    def __init__(self):
        load_dotenv()
        self._client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    def _get_fetch_prompts_prompt(self, category: str) -> str:
        return f"""
        Task: Based on the category {category}, create the following.

        CRITICAL — topic fidelity (non-negotiable):
        - The user chose this learning topic EXACTLY: "{category}". All 10 English words MUST belong
          strictly to this topic only. Do not mix in vocabulary from unrelated lessons
          (for example: if the topic is the alphabet, do NOT output fruits, animals, or vehicles).
        - If the topic is "alphabet", "letters", or similar: use 10 letter-related items
          (for example the letters A through J as separate entries, or ten clearly different letters /
          letter-sounds appropriate for preschool). Each image_prompt must depict that letter clearly
          without spelling words with visible text in the image (no captions in-frame).
        - If the topic is "numbers" or "counting": use ten distinct small numbers or number-concepts
          appropriate to preschool.
        - For any other topic, choose the narrowest sensible preschool interpretation of "{category}"
          and use ten concrete nouns (or topic-appropriate items) that a teacher would list under ONLY
          that topic.
        - Each image_prompt must show ONLY its English word's meaning for this topic; backgrounds must
          match the topic mood but must not introduce a second unrelated lesson.

        JSON structure (critical):
        - Put all word entries under a single top-level object whose key is EXACTLY this string
          (same spelling and casing as the user topic): {category!r}
        - Also include a top-level key "script" as specified below.
        - Do NOT place vocabulary inside "script". Do NOT invent a different top-level name for words.

        1. Word Pairs (10 Total):
            - Think of 10(!) simple, preschool-friendly words (or topic-appropriate items) under the topic above.
            - Each English word should have an Arabic translation.
            - You MUST generate 10 simple word pairs (Arabic + English)!
            - If fewer than 10 are provided, you MUST retry until the count is correct!
            - Ensure the words are basic and appropriate for preschool children.
            - For the quiz questions, ensure each word has a distractor (a word from your list, that is not the correct answer).
            - Add a "distractor_idx" field to each word pair, indicating the position of the distractor in the quiz options (random number 0 or 1).

        2. Image Generation Prompts
        For each of the ten word pairs, create a detailed image prompt with these strict guidelines:
            - Style: "Very joyful, happy, bright colors, simple shapes, flat 2D cartoon illustration style, storybook children's illustration."
            - Composition:
                - The whole subject is centered and fully visible.
                - The background MUST be a simple but context-appropriate themed scene for the category "{category}".
                  For example: fruits → a wooden market stall or kitchen counter; animals → natural habitat; food → a cozy kitchen table.
                  Do NOT use plain solid-color backgrounds or empty/abstract backdrops.
                - Keep the background simple and uncluttered — it should add charm without distracting from the subject.
                - Keep the main subject identity explicit and consistent (clear color/shape cues) so the same subject can be animated later.

            - Do NOT:
                - Use phrases like "create an image" or "generate a picture."
                - Describe movement (e.g., "the dog is running"). Only describe static visuals.
                - Include letters, labels, captions, logos, or watermark-like details.

        Example Format:
            "A red apple with a green leaf, very joyful, happy, bright colors and simple shapes, flat 2D cartoon illustration style. The apple is centered on a rustic wooden market stall with other colorful fruits softly blurred in the background."

        3. Vocabulary Learning Video Scripts (Per Word Pair)
        For each word pair, write two short scripts (Arabic + English) with:
            - 1st Sentence: "Here you see a..." (vary phrasing, e.g., "This is a...", "Look, a...")
            - 2nd Sentence: "It is a..." (vary phrasing, e.g., "This is the...", "That's a...")

            - Rules:
                - No adjectives (only simple nouns).
                - Always name the subject clearly.
                - Keep sentences short and simple (preschool level).
                - Vary sentence structure slightly for each word pair.
                - Leave a space before and after every punctuation mark.

        Example (English):
            "Look, a cat ! It is a cat ."

        Example (Arabic):
            "انظر ، قطة ! هذه قطة ."

        4. Full Video Script (Category-Level)
        Write a simple, engaging script for the entire category, including:
            - Intro: Friendly greeting (e.g., "Hello kids! Today we'll learn about {category}!")
            - Outro: Encouraging closing (e.g., "Great job learning! See you next time!")
            - Quiz Intro/Outro:
                - Intro example: "Let's play a game ! Can you name these {category} in English ?"
                - Outro example: "Well done ! You're so clever !"
            - Quiz Question:
                - Question example: "Which is the right English word ?"
            - Rules:
                - Use extremely simple language (preschool level).
                - Keep it short, cheerful, and repetitive.
                - Leave a space before and after every punctuation mark.

        Respond only with a JSON object containing exactly 10 word pairs (10 english words!), using the following structure:
        "{category}" : {{
            "english_word": {{
                "translation": "arabic translation of english_word",
                "distractor_idx": 0 or 1 (randomly chosen),
                "image_prompt": "prompt for image generation",
                "english_script": {{
                    "here_you_see": "english here you see a ...",
                    "it_is_a": "english right it is a ...",
                    "word": "english_word",
                    "distractor": "another english_word from the list"
                }},
                "arabic_script": {{
                    "here_you_see": "arabic here you see a ... (in arabic)",
                    "it_is_a": "arabic right it is a ... (in arabic)",
                    "word": "arabic_word",
                    "distractor": "another arabic_word from the list (the arabic translation of the english distractor)"
                }}
            }},
            "
        }},
        "script": {{
            "intro_english": "intro to the video in english",
            "intro_arabic": "intro to the video in arabic",
            "outro_english": "outro to the video in english",
            "outro_arabic": "outro to the video in arabic",
            "intro_quiz_english": "intro to the quiz in english",
            "intro_quiz_arabic": "intro to the quiz in arabic",
            "outro_quiz_english": "outro to the quiz in english",
            "outro_quiz_arabic": "outro to the quiz in arabic",
            "quiz_question_english": "Which is the right English word ?",
            "quiz_question_arabic": "ما هي الكلمة الإنجليزية الصحيحة ؟",
            "quiz_delimiter_english": "Or ?",
            "quiz_delimiter_arabic": "أم ؟"
        }}
        """

    def generate_prompts(self, category: str, *, reuse_cached: bool = False) -> Dict:
        output_dir = os.path.join('.', 'prompts')
        os.makedirs(output_dir, exist_ok=True)

        save_path = os.path.join(output_dir, f'{category}.json')

        if reuse_cached and os.path.exists(save_path):
            print(f"Loading cached prompts from {save_path} (--reuse-prompts).")
            with open(save_path, 'r', encoding='utf-8') as fh:
                cached = json.load(fh)
            return normalize_prompt_bundle(cached, category)

        fetch_prompts_prompt = self._get_fetch_prompts_prompt(category)

        try:
            response = self._client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": fetch_prompts_prompt}],
                response_format={"type": "json_object"},
            )

            response_content = response.choices[0].message.content
            # Strip markdown code fences if present
            if "```" in response_content:
                import re as _re
                m = _re.search(r"```(?:json)?\s*([\s\S]*?)```", response_content)
                if m:
                    response_content = m.group(1).strip()
            # Try direct parse; fall back to extracting between first { and last }
            try:
                json_response = json.loads(response_content)
            except json.JSONDecodeError:
                start = response_content.find("{")
                end = response_content.rfind("}") + 1
                json_response = json.loads(response_content[start:end])

            json_response = normalize_prompt_bundle(json_response, category)

            with open(save_path, 'w', encoding="utf-8") as f:
                json.dump(json_response, f, indent=2, ensure_ascii=False)

            print(f"Prompts saved successfully to {save_path}")
            return json_response
        except Exception as e:
            print(f"An error occurred: {e}")
            return None

    def build_image_prompt(self, subject: str, raw_image_prompt: str, category: str = "") -> str:
        """Wrap a raw GPT-4 image prompt with the shared cartoon style anchor and a
        category-appropriate scene context so FLUX always renders in the right style."""
        clean_subject = subject.replace("_", " ").strip().lower()
        clean_raw = raw_image_prompt.strip().rstrip(".")
        scene = _CATEGORY_SCENE.get(
            category.lower(),
            f"in a simple, cheerful, context-appropriate cartoon scene for {category or 'the topic'}",
        )
        return (
            f"{IMAGE_STYLE_ANCHOR}. "
            f"{clean_raw}. "
            f"{clean_subject} {scene}."
        )

    def build_video_prompt(self, subject: str, image_prompt: str) -> str:
        """Derive a motion-safe video prompt from the static image prompt."""
        clean_subject = subject.replace("_", " ").strip().lower()
        clean_image_prompt = image_prompt.strip().rstrip(".")
        return self._VIDEO_PROMPT_TEMPLATE.format(
            subject=clean_subject,
            subject_cap=clean_subject.capitalize(),
            image_prompt=clean_image_prompt,
        )
