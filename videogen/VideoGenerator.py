import os
import subprocess
import sys
import torch
import gc
from huggingface_hub import hf_hub_download, snapshot_download

# Cached model paths (lightweight, no GPU memory)
_model_paths = None


def cleanup_video_pipelines():
    """Nothing to clean up — each video runs in its own subprocess."""
    torch.cuda.empty_cache()
    gc.collect()


def _resolve_model_paths():
    """Resolve all model paths from HF cache (no GPU memory used)."""
    global _model_paths
    if _model_paths is not None:
        return _model_paths

    print("Resolving LTX-2.3 model paths...")

    checkpoint_path = hf_hub_download(
        repo_id="Lightricks/LTX-2.3",
        filename="ltx-2.3-22b-dev.safetensors"
    )
    spatial_upsampler_path = hf_hub_download(
        repo_id="Lightricks/LTX-2.3",
        filename="ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
    )
    distilled_lora_path = hf_hub_download(
        repo_id="Lightricks/LTX-2.3",
        filename="ltx-2.3-22b-distilled-lora-384.safetensors"
    )
    gemma_root = snapshot_download(repo_id="google/gemma-3-12b-it")

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Upsampler: {spatial_upsampler_path}")
    print(f"LoRA: {distilled_lora_path}")
    print(f"Gemma: {gemma_root}")

    _model_paths = {
        "checkpoint": checkpoint_path,
        "upsampler": spatial_upsampler_path,
        "lora": distilled_lora_path,
        "gemma": gemma_root,
    }
    return _model_paths


def load_pipelines():
    """Pre-resolve model paths (no GPU memory used)."""
    _resolve_model_paths()
    print("LTX-2.3 model paths resolved.")


def create_video(prompt: str, subject: str, theme: str, image=None):
    paths = _resolve_model_paths()

    output_dir = os.path.join(".", "videogen", "videos", theme)
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.abspath(os.path.join(output_dir, f"{subject.lower()}.mp4"))

    print(f'Generating LTX-2.3 video for subject=[{subject}] via subprocess...')

    # prepare image conditioning file
    img_path = None
    if image is not None:
        img_dir = os.path.join(".", "videogen", "images", theme)
        img_path = os.path.abspath(os.path.join(img_dir, f"{subject.lower()}.png"))
        if not os.path.exists(img_path):
            os.makedirs(img_dir, exist_ok=True)
            image.save(img_path)

    # build CLI command
    cmd = [
        sys.executable, "-m", "ltx_pipelines.ti2vid_two_stages",
        "--checkpoint-path", paths["checkpoint"],
        "--gemma-root", paths["gemma"],
        "--spatial-upsampler-path", paths["upsampler"],
        "--distilled-lora", paths["lora"], "0.6",
        "--prompt", prompt,
        # Negative prompt as guardrails for LTX-Video
        "--negative-prompt", "worst quality, inconsistent motion, blurry, jittery, distorted, watermarks, logo, fast motion, sudden movements, chaotic, ugly",
        "--output-path", save_path,
        "--seed", "42",
        "--height", "576",
        "--width", "960",
        "--num-frames", "121", #78
        "--frame-rate", "24.0",
        "--num-inference-steps", "20", #15
        "--streaming-prefetch-count", "2",
    ]

    # add image conditioning
    if img_path is not None:
        cmd.extend(["--image", img_path, "0", "1.0"])

    # run subprocess on dedicated GPU
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "2"  # GPU 2 exclusively for video rendering
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    print(f"Running: {' '.join(cmd[:6])}...")
    result = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"STDERR: {result.stderr}")
        raise RuntimeError(
            f"Video generation failed for subject={subject}:\n{result.stderr[-500:]}"
        )

    # print stdout for debugging
    if result.stdout:
        print(result.stdout[-300:])

    print(f'Video saved to {save_path}')
    return save_path


def create_jingle_video(video_prompt: str, theme: str, image_path: str) -> str:
    """
    Generate ONE short (5s) loop-friendly video for a theme's jingle clips.
    Uses image-to-video: takes the Flux-generated jingle image as conditioning
    so the resulting video matches the project's ChibiCuddle visual style.

    The video is saved once per theme and looped 9× in MovieGenerator to fill 45s.
    Skip-logic: if the file already exists, generation is skipped.
    """
    paths = _resolve_model_paths()

    output_dir = os.path.join(".", "videogen", "videos", theme)
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.abspath(os.path.join(output_dir, "jingle.mp4"))

    # Skip if jingle video was already generated for this theme
    if os.path.exists(save_path):
        print(f"Jingle video for theme=[{theme}] already exists, skipping generation.")
        return save_path

    print(f"Generating jingle video for theme=[{theme}] via subprocess...")
    print(f"  Image conditioning: {image_path}")

    # build CLI command (image-to-video with image conditioning)
    cmd = [
        sys.executable, "-m", "ltx_pipelines.ti2vid_two_stages",
        "--checkpoint-path", paths["checkpoint"],
        "--gemma-root", paths["gemma"],
        "--spatial-upsampler-path", paths["upsampler"],
        "--distilled-lora", paths["lora"], "0.6",
        "--prompt", video_prompt,
        #"--negative-prompt", "worst quality, blurry, distorted, ugly",
        "--negative-prompt", "fast motion, sudden movements, blur, blurry motion, jumping, walking, running, chaotic, distorted, worst quality, ugly",
        "--output-path", save_path,
        "--seed", "42",
        "--height", "576",
        "--width", "960",
        "--num-frames", "121",   # ~5s at 24fps — looped 9x for 45s
        "--frame-rate", "24.0",
        "--num-inference-steps", "20",
        "--streaming-prefetch-count", "2",
        "--image", os.path.abspath(image_path), "0", "1.0",
    ]

    # run subprocess on dedicated GPU
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "2"  # GPU 2 exclusively for video rendering
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    print(f"Running: {' '.join(cmd[:6])}...")
    result = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"STDERR: {result.stderr}")
        raise RuntimeError(
            f"Jingle video generation failed for theme={theme}:\n{result.stderr[-500:]}"
        )

    # print stdout for debugging
    if result.stdout:
        print(result.stdout[-300:])

    print(f"Jingle video saved to {save_path}")
    return save_path