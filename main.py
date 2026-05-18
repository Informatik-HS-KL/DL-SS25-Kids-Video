import os
import sys
import argparse
from dotenv import load_dotenv

load_dotenv()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # uses GPU 0 for main script (Audio, Music, Images)
os.environ["HF_HOME"] = os.path.abspath(os.path.join(".", ".hugging_cache"))
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# project local tmp directory
tmp_dir = os.path.abspath(os.path.join(".", "tmp"))
os.makedirs(tmp_dir, exist_ok=True)
os.environ["TMPDIR"] = tmp_dir

from huggingface_hub import login

login(token=os.getenv('HF_TOKEN'))

from prompts import PromptFactory
from videogen.ImageGenerator import create_image, create_background_image, cleanup_image_pipeline
from videogen.VideoGenerator import create_video, create_jingle_video, cleanup_video_pipelines
from audiogen.AudioGenerator import create_audios
from moviegen.LayoutGenerator import create_layouts
from musicgen.MusicGenerator import create_music, create_jingles
from moviegen.MovieGenerator import create_movie



def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="KI-ndervideos",
        description="Automatic generation of bilingual educational videos for kids",
    )
    parser.add_argument(
        "topics",
        nargs='*',
        type=str,
        help="Topic(s) for the videos (e.g. fruits animals). If empty: interactive mode."
    )
    parser.add_argument(
        "--count",
        type=int,
        choices=[1, 5, 10],
        default=None,
        help="Number of videos (1, 5 or 10). Only relevant in interactive mode."
    )
    return parser.parse_args()


def _interactive_topic_input(count: int) -> list[str]:
    """Prompts user interactively for topics."""
    print(f"\n{'='*50}")
    print(f"  Interactive mode: generating {count} video(s)")
    print(f"{'='*50}")
    topics = []
    for i in range(1, count + 1):
        while True:
            topic = input(f"  Topic for video {i}/{count} (e.g. fruits, animals, colors): ").strip().lower()
            if topic:
                topics.append(topic)
                break
            print("  Please enter a valid topic!")
    print(f"\n  Topics: {', '.join(topics)}")
    print(f"{'='*50}\n")
    return topics


def _run_topic(topic: str, prompt_factory: PromptFactory) -> int:
    """Generate complete video for topic. Returns 0 on success, 1 on error."""
    print(f"\n{'='*50}")
    print(f"  Generating video for topic: '{topic}'")
    print(f"{'='*50}")

    try:
        prompts_data = prompt_factory.generate_prompts(topic)
    except Exception as e:
        print(f"[ERROR] Prompt generation failed for '{topic}': {e}")
        return 1

    if not isinstance(prompts_data, dict):
        print(f"[ERROR] Unexpected format for '{topic}': {type(prompts_data).__name__}")
        return 1

    theme = topic
    theme_data = prompts_data.get(theme)
    if not isinstance(theme_data, dict):
        print(f"[ERROR] No theme section '{theme}' found in JSON.")
        return 1

    # generate dynamic background matching the theme
    background_prompt = prompt_factory.get_background_prompt(theme)
    print(f"Generating thematic background for '{theme}'...")
    create_background_image(background_prompt, theme)

    # generate background music and jingles
    create_music(theme)
    jingle_lyrics = prompt_factory.get_jingle_lyrics(theme)
    create_jingles(theme, jingle_lyrics)

    # generate audio files
    create_audios(theme)

    # phase 1: generate all images
    images = {}
    for subject, details in theme_data.items():
        image = create_image(details['image_prompt'], subject, theme)
        images[subject] = image

    # generate jingle image (shows all objects together)
    jingle_image_prompt = prompt_factory.get_jingle_video_prompt(theme)
    jingle_img_path = os.path.join(".", "videogen", "images", theme, "jingle.png")
    if not os.path.exists(jingle_img_path):
        # fallback image prompt if no jingle_video_prompt exists
        fallback_img_prompt = (
            f"ppstyle, an adorable character group of colorful {theme} (show the whole group) "
            f"with integrated anthropomorphic faces (large friendly cartoon eyes and a wide smile), "
            f"set in a pastel environment and rendered in 3D."
        )
        create_image(fallback_img_prompt, "jingle", theme)

    # cleanup image pipeline before loading video pipeline
    cleanup_image_pipeline()

    # phase 2: generate all videos
    for subject, details in theme_data.items():
        video_prompt = details.get('video_prompt', details['image_prompt'])
        create_video(video_prompt, subject, theme, images[subject])

    # generate jingle video (1x per theme, image to video, looped 9x in MovieGenerator)
    jingle_video_prompt = (
        f"The group of cute 3D {theme} characters smile and dance joyfully together. "
        f"Soft, slow, loop-friendly celebratory motion. Static camera."
    )
    create_jingle_video(jingle_video_prompt, theme, jingle_img_path)

    # cleanup video pipeline
    cleanup_video_pipelines()

    create_layouts(theme)
    create_movie(theme)

    print(f"\n  Video for '{topic}' successfully generated!")
    return 0


def main() -> int:
    args = _parse_args()

    # determine topics: CLI args or interactive mode
    if args.topics:
        topics = args.topics
    else:
        # interactive mode: ask for count
        if args.count is None:
            print("\nHow many videos do you want to generate?")
            print("  [1]  1 Video")
            print("  [5]  5 videos")
            print("  [10] 10 videos")
            while True:
                choice = input("Your choice (1/5/10): ").strip()
                if choice in ("1", "5", "10"):
                    count = int(choice)
                    break
                print("Please enter 1, 5, or 10.")
        else:
            count = args.count
        topics = _interactive_topic_input(count)

    prompt_factory = PromptFactory()
    errors = []

    for i, topic in enumerate(topics, 1):
        print(f"\n[{i}/{len(topics)}] Starting generation for: '{topic}'")
        result = _run_topic(topic, prompt_factory)
        if result != 0:
            errors.append(topic)

    # final summary
    print(f"\n{'='*50}")
    print(f"  Done! {len(topics) - len(errors)}/{len(topics)} videos successfully generated.")
    if errors:
        print(f"  Failed: {', '.join(errors)}")
    print(f"{'='*50}\n")

    return 1 if errors else 0

if __name__ == "__main__":
    sys.exit(main())
