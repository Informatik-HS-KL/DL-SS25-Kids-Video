import os
from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HOME"] = os.path.join(".", ".hugging_cache")
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from huggingface_hub import login
login(token=os.getenv('HF_TOKEN'))

import argparse
import sys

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
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=int(os.getenv("GENERATION_CUDA_DEVICE", "0")),
        help="CUDA device index used by single-GPU generators (default: env GENERATION_CUDA_DEVICE or 0).",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        type=str,
        default=os.getenv("CUDA_VISIBLE_DEVICES"),
        help="Optional CUDA_VISIBLE_DEVICES override (e.g. '0,1,2,3').",
    )
    parser.add_argument(
        "--ltx-device-map",
        choices=["offload", "auto", "balanced"],
        default=os.getenv("LTX_DEVICE_MAP", "offload"),
        help="LTX placement mode: offload (single selected GPU), auto or balanced (multi-GPU sharding).",
    )
    parser.add_argument(
        "--quality-preset",
        choices=["fast", "balanced", "high"],
        default=os.getenv("GEN_QUALITY_PRESET", "balanced"),
        help="Global quality preset for image/video generation (default: balanced).",
    )
    parser.add_argument(
        "--image-quality-preset",
        choices=["fast", "balanced", "high"],
        default=os.getenv("IMAGE_QUALITY_PRESET"),
        help="Optional override for image quality preset.",
    )
    parser.add_argument(
        "--video-quality-preset",
        choices=["fast", "balanced", "high"],
        default=os.getenv("VIDEO_QUALITY_PRESET"),
        help="Optional override for video quality preset.",
    )
    parser.add_argument(
        "--seed-mode",
        choices=["deterministic", "random"],
        default=os.getenv("GENERATION_SEED_MODE", "random"),
        help="Seed mode for image/video generation (default: random so each full run looks different).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=int(os.getenv("GENERATION_BASE_SEED", "0")),
        help="Base seed used in deterministic mode.",
    )
    parser.add_argument(
        "--reuse-prompts",
        action="store_true",
        help="If prompts/<topic>.json exists, load it instead of calling the API (saves cost; may be stale).",
    )
    parser.add_argument(
        "--reuse-media",
        action="store_true",
        help="Skip FLUX/LTX when image/video files already exist for that subject (old cache behavior).",
    )

    return parser.parse_args()

def main() -> int:
    args = _parse_args()

    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    os.environ["GENERATION_CUDA_DEVICE"] = str(args.cuda_device)
    os.environ["LTX_DEVICE_MAP"] = args.ltx_device_map
    os.environ["GEN_QUALITY_PRESET"] = args.quality_preset
    os.environ["IMAGE_QUALITY_PRESET"] = args.image_quality_preset or args.quality_preset
    os.environ["VIDEO_QUALITY_PRESET"] = args.video_quality_preset or args.quality_preset
    os.environ["GENERATION_SEED_MODE"] = args.seed_mode
    os.environ["GENERATION_BASE_SEED"] = str(args.base_seed)

    import prompts as _prompts_module
    from prompts import PromptFactory
    from videogen.ImageGenerator import create_image, cleanup_image_pipeline
    from videogen.VideoGenerator import create_video, cleanup_video_pipelines
    from audiogen.AudioGenerator import create_audios
    from moviegen.LayoutGenerator import create_layouts
    from musicgen.MusicGenerator import create_music
    from moviegen.MovieGenerator import create_movie

    print(
        "Generation settings: "
        f"quality={os.environ['GEN_QUALITY_PRESET']}, "
        f"image_quality={os.environ['IMAGE_QUALITY_PRESET']}, "
        f"video_quality={os.environ['VIDEO_QUALITY_PRESET']}, "
        f"seed_mode={os.environ['GENERATION_SEED_MODE']}, "
        f"base_seed={os.environ['GENERATION_BASE_SEED']}, "
        f"ltx_device_map={os.environ['LTX_DEVICE_MAP']}, "
        f"cuda_device={os.environ['GENERATION_CUDA_DEVICE']}, "
        f"reuse_prompts={args.reuse_prompts}, "
        f"reuse_media={args.reuse_media}"
    )
    
    for topic in args.topics:
        promptFactory = PromptFactory()
        json = promptFactory.generate_prompts(topic, reuse_cached=args.reuse_prompts)
        if not json:
            print(f"Skipping topic {topic!r} because prompt generation failed.")
            continue

        theme = topic
        if theme not in json:
            print(f"Skipping topic {topic!r}: normalized JSON missing vocabulary key.")
            continue

        # Generate background music
        create_music(theme)

        # Generate audio files for the theme
        create_audios(theme)

        # Pass 1: generate all images with FLUX on the selected CUDA device.
        images = {}
        for subject, details in json[theme].items():
            image_prompt = promptFactory.build_image_prompt(
                subject, details["image_prompt"], category=theme
            )
            images[subject] = create_image(
                image_prompt,
                subject,
                theme,
                _prompts_module.IMAGE_NEGATIVE_PROMPT,
                reuse_existing=args.reuse_media,
            )

        # Unload FLUX before loading LTX 2.3 so memory is fully available.
        cleanup_image_pipeline()

        # Pass 2: generate videos with LTX 2.3 (offload/auto/balanced mode).
        for subject, details in json[theme].items():
            video_prompt = promptFactory.build_video_prompt(subject, details["image_prompt"])
            create_video(
                video_prompt,
                subject,
                theme,
                images[subject],
                reuse_existing=args.reuse_media,
            )

        cleanup_video_pipelines()

        create_layouts(theme)

        create_movie(theme)
    
if __name__ == "__main__":
    sys.exit(main())
