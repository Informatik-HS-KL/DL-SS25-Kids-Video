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
            - Think of 10(!) simple, preschool-friendly words.
            - Each word should have a German translation.
            - You MUST generate 10 simple word pairs (German + English translation)!
            - If fewer than 10 are provided, you MUST retry until the count is correct!  
            - Ensure the words are basic and appropriate for preschool children.
            - For the quiz questions, ensure each word has a distractor (a word from your list, that is not the correct answer).
            - Add a "distractor_idx" field to each word pair, indicating the position of the distractor in the quiz options (random number 0 or 1).
            
        2. Image Generation Prompts
        For each of the ten word pairs, create a detailed image prompt with these strict guidelines:
            - Style: "Very joyful, happy, bright colors, simple shapes, in the style of preschool children's cartoons."
            - Composition:
                - The whole subject is centered and fully visible.
                - A simple, contrasting background that makes the subject stand out, but fitting for the category.

            - Do NOT:
                - Use phrases like "create an image" or "generate a picture."
                - Describe movement (e.g., "the dog is running"). Only describe static visuals.

        Example Format:
            "A red apple with a green leaf, very joyful, happy, bright colors and simple shapes, in the style of preschool children's cartoons. The apple is centered with a tree in the background and a bright blue sky."

        3. Vocabulary Learning Video Scripts (Per Word Pair)
        For each word pair, write two short scripts (German + English) with:
            - 1st Sentence: "Here you see a..." (vary phrasing, e.g., "This is a...", "Look, a...")
            - 2nd Sentence: "It is a..." (vary phrasing, e.g., "This is the...", "That’s a...")

            - Rules:
                - No adjectives (only simple nouns).
                - Always name the subject clearly.
                - Keep sentences short and simple (preschool level).
                - Vary sentence structure slightly for each word pair.
                - Leave a space before and after every punctuation mark.

        Example (English):
            "Look, a cat! It is a cat ."
            
        Example (German):
            "Hier siehst du eine Katze ! Das ist eine Katze ."

        4. Full Video Script (Category-Level)
        Write a simple, engaging script for the entire category, including:
            - Intro: Friendly greeting (e.g., "Hello kids! Today we’ll learn about {category}!")
            - Outro: Encouraging closing (e.g., "Great job learning! See you next time!")
            - Quiz Intro/Outro:
                - Intro example: "Let’s play a game ! Can you name these {category} ?"
                - Outro example: "Well done ! You’re so clever !"
            - Quiz Question:
                - "Which is the right English word for the object in the image ?"
            - Rules:
                - Use extremely simple language (preschool level).
                - Keep it short, cheerful, and repetitive.
                - Leave a space before and after every punctuation mark.
        
        Respond only with a JSON object containing exactly 10 word pairs (10 english words!), using the following structure:
        "{category}" : {{
            "english_word": {{
                "translation": "german translation",
                "distractor_idx": 0 or 1 (randomly chosen),
                "image_prompt": "prompt for image generation",
                "english_script": {{
                    "here_you_see": "english here you see a ...",
                    "it_is_a": "english right it is a ...",
                    "word": "english_word .",
                    "distractor": "another english_word ."
                }},
                "german_script": {{
                    "here_you_see": "german here you see a ...",
                    "it_is_a": "german right it is a ...",
                    "word": "german_word .",
                    "distractor": "another german_word ."
                }}
            }},
            "
        }},
        "script": {{
            "intro_english": "intro to the video in english",
            "intro_german": "intro to the video in german",
            "outro_english": "outro to the video in english",
            "outro_german": "outro to the video in german",
            "intro_quiz_english": "intro to the quiz in english",
            "intro_quiz_german": "intro to the quiz in german",
            "outro_quiz_english": "outro to the quiz in english",
            "outro_quiz_german": "outro to the quiz in german",
            "quiz_question_english": "which is the right english word (ask in english)",
            "quiz_question_german": "which is the right english(!) word (ask in german)",
            "quiz_delimiter_english": "Or ?",
            "quiz_delimiter_german": "Oder ?"    
        }}
        """

    def generate_prompts(self, category: str) -> Dict:
        
        output_dir = os.path.join('.', 'prompts')
        os.makedirs(output_dir, exist_ok=True)
        
        save_path = os.path.join(output_dir, f'{category}.json')
        
        if os.path.exists(save_path):
            print("File already exists. Loading from folder.")
            return json.load(open(save_path, 'r'))
        
        fetch_prompts_prompt = self._get_fetch_prompts_prompt(category)
        
        try:
            response = self._client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": fetch_prompts_prompt}],
            )
            
            response_content = response.choices[0].message.content
            
            json_response = json.loads(response_content)
            
            with open(save_path, 'w', encoding="utf-8") as f:
                json.dump(json_response, f, indent=2, ensure_ascii=False)
            
            print(f"Prompts saved successfully to {save_path}")
            return json_response
        except Exception as e:
            print(f"An error occurred: {e}")
            return None

