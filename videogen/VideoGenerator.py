import gc
import os
import sys

import torch
from diffusers import LTXConditionPipeline, LTXLatentUpsamplePipeline
from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
from diffusers.utils import export_to_video

from videogen.inference_seed import stream_inference_seed

# Global variables to hold the pipeline instances once loaded
_pipe = None
_pipe_upsample = None
_device = None

def cleanup_video_pipelines():
    """Cleanup the video generation pipelines to free up memory."""
    global _pipe, _pipe_upsample
    if _pipe is not None:
        del _pipe
        _pipe = None
    if _pipe_upsample is not None:
        del _pipe_upsample
        _pipe_upsample = None
    torch.cuda.empty_cache()
    gc.collect()

def load_pipelines():
    """Load the video generation pipelines if they are not already loaded."""
    global _pipe, _pipe_upsample, _device
    if _pipe is None or _pipe_upsample is None:
        print("Loading video generation pipelines...")
        sys.stdout.flush()
        
        # Detect available GPU
        num_gpus = torch.cuda.device_count()
        print(f"DEBUG: Detected {num_gpus} GPUs")
        sys.stdout.flush()
        
        if num_gpus >= 2:
            print(f"Found {num_gpus} GPUs, using cuda:1")
            device = "cuda:1"
            dtype = torch.bfloat16
        elif num_gpus == 1:
            print("Only 1 GPU found, using cuda:0")
            device = "cuda:0"
            dtype = torch.bfloat16
        else:
            print("⚠ No CUDA GPU found, using CPU")
            device = "cpu"
            dtype = torch.float32
        
        _device = device
        
        print(f"DEBUG: Loading LTX-Video pipeline on {device} with dtype {dtype}")
        sys.stdout.flush()
        
        _pipe = LTXConditionPipeline.from_pretrained(
            "Lightricks/LTX-Video-0.9.7-dev", torch_dtype=dtype
        ).to(device)
        _pipe.vae.enable_tiling()
        
        print("DEBUG: LTX-Video pipeline loaded, loading upsampler...")
        sys.stdout.flush()

        _pipe_upsample = LTXLatentUpsamplePipeline.from_pretrained(
            "Lightricks/ltxv-spatial-upscaler-0.9.7",
            vae=_pipe.vae,
            torch_dtype=dtype
        ).to(device)
        print(f"DEBUG: All pipelines loaded on {device}")
        sys.stdout.flush()

def round_to_nearest_resolution_acceptable_by_vae(height, width, pipe):
    height -= height % pipe.vae_temporal_compression_ratio
    width -= width % pipe.vae_temporal_compression_ratio
    return height, width

def create_video(
    prompt: str,
    subject: str,
    theme: str,
    image,
    *,
    reuse_existing: bool = False,
):
    global _pipe, _pipe_upsample, _device

    output_path = os.path.join(".", "videogen", "videos", theme)
    os.makedirs(output_path, exist_ok=True)
    save_path = os.path.join(output_path, f"{subject.lower()}.mp4")

    if reuse_existing and os.path.exists(save_path):
        print(f"Video for subject=[{subject}] already exists, skipping (--reuse-media).")
        sys.stdout.flush()
        return

    if _pipe is None or _pipe_upsample is None:
        load_pipelines()

    print(f"Generating video for subject=[{subject}] on {_device}")
    sys.stdout.flush()

    seed = stream_inference_seed(subject=subject, theme=theme)
    gen_main = torch.Generator(device=_device)
    gen_main.manual_seed(seed)
    gen_denoise = torch.Generator(device=_device)
    gen_denoise.manual_seed((seed + 977) % (2**31))

    # Adjust inference steps based on device
    inference_steps_main = 4 if _device == "cpu" else 50
    inference_steps_denoise = 2 if _device == "cpu" else 10

    video = [image]
    condition1 = LTXVideoCondition(video=video, frame_index=0)

    negative_prompt = "worst quality, inconsistent motion, blurry, jittery, distorted, moving camera, moving background."
    expected_height, expected_width = 864, 1536
    downscale_factor = 2 / 3
    num_frames = 120

    # Part 1. Generate video at smaller resolution
    downscaled_height, downscaled_width = int(expected_height * downscale_factor), int(expected_width * downscale_factor)
    downscaled_height, downscaled_width = round_to_nearest_resolution_acceptable_by_vae(downscaled_height, downscaled_width, _pipe)

    print(f"DEBUG: Starting inference with {inference_steps_main} steps")
    sys.stdout.flush()
    
    latents = _pipe(
        conditions=[condition1],
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=downscaled_width,
        height=downscaled_height,
        num_frames=num_frames,
        num_inference_steps=inference_steps_main,
        generator=gen_main,
        output_type="latent",
    ).frames

    print(f"DEBUG: Got latents, upsampling...")
    sys.stdout.flush()
    
    # Part 2. Upscale generated video using latent upsampler with fewer inference steps
    # The available latent upsampler upscales the height/width by 2x
    upscaled_height, upscaled_width = downscaled_height * 2, downscaled_width * 2
    upscaled_latents = _pipe_upsample(
        latents=latents,
        output_type="latent"
    ).frames

    print(f"DEBUG: Got upscaled latents, denoising...")
    sys.stdout.flush()
    
    # Part 3. Denoise the upscaled video with few steps to improve texture (optional, but recommended)
    video = _pipe(
        conditions=[condition1],
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=upscaled_width,
        height=upscaled_height,
        num_frames=num_frames,
        denoise_strength=0.4,
        num_inference_steps=inference_steps_denoise,
        latents=upscaled_latents,
        decode_timestep=0.05,
        image_cond_noise_scale=0.025,
        generator=gen_denoise,
        output_type="pil",
    ).frames[0]

    # Part 4. Downscale the video to the expected resolution
    video = [frame.resize((expected_width, expected_height)) for frame in video]

    print(f"DEBUG: Exporting video to {save_path}")
    sys.stdout.flush()
    
    export_to_video(video, save_path, fps=24)

    print(f'Video for subject=[{subject}] generated and saved to {save_path}')
    sys.stdout.flush()
