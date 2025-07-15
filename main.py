import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HOME"] = os.path.join(".", ".hugging_cache")
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from huggingface_hub import login
login(token=os.getenv('HF_TOKEN'))

from prompts import PromptFactory
from videogen.ImageGenerator import create_image, cleanup_image_pipeline
from videogen.VideoGenerator import create_video, cleanup_video_pipelines
from audiogen.AudioGenerator import create_audios
from moviegen.LayoutGenerator import create_layouts
from musicgen.MusicGenerator import create_music
from moviegen.MovieGenerator import create_movie

import argparse
import sys
import gc
import torch

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="KI-ndervideos",
        description="This is the KI-ndervideos tool for generating language learning videos for children",
    )
    parser.add_argument(
        "topics",
        nargs='+',
        type=str,
        help="The topic(s) for which a video is to be created. Can be a single string or a list of strings.\n"
         "Examples:\n"
         "  fruits\n"
         "  fruits animals vegetables"
    )

    return parser.parse_args()

def main() -> int:
    args = _parse_args()
    
    for topic in args.topics:
        print(topic)
        promptFactory = PromptFactory()
        json = promptFactory.generate_prompts(topic)
        
        theme = list(json.keys())[0]
        
        # Generate background music
        create_music(theme)

        # Generate audio files for the theme
        create_audios(theme)

        # Generate images and videos for each subject in the theme
        for subject, details in json[theme].items():
            image = create_image(details['image_prompt'], subject, theme)
            create_video(details['image_prompt'], subject, theme, image)
        
        # Cleanup image and video pipelines
        cleanup_image_pipeline()
        cleanup_video_pipelines()

        create_layouts(theme)

        create_movie(theme)
    
if __name__ == "__main__":
    sys.exit(main())
        