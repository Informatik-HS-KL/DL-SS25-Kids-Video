import gc
import os

import torch
from diffusers import FluxPipeline
from PIL import Image

from videogen.inference_seed import stream_inference_seed

_flux_pipe = None  # global variable to cache the pipeline
_device = None  # Track which device we're using

def cleanup_image_pipeline():
    """Cleanup the image generation pipeline to free up memory."""
    global _flux_pipe
    if _flux_pipe is not None:
        del _flux_pipe
        _flux_pipe = None
    torch.cuda.empty_cache()
    gc.collect()

def load_pipeline():
    """Load the image generation pipeline if it is not already loaded."""
    global _flux_pipe, _device
    if _flux_pipe is None:
        print("Loading image generation pipeline...")
        
        # Try CUDA first, fall back to CPU on error
        try:
            dtype = torch.bfloat16
            _flux_pipe = FluxPipeline.from_pretrained(
                "black-forest-labs/FLUX.1-schnell",
                torch_dtype=dtype
            )
            _flux_pipe = _flux_pipe.to("cuda:0")
            _device = "cuda:0"
            print("Image pipeline loaded on CUDA:0")
        except RuntimeError as e:
            if "CUDA" in str(e) or "driver" in str(e).lower():
                print(f"⚠ CUDA initialization failed: {str(e)[:100]}...")
                print("Falling back to CPU mode...")
                
                dtype = torch.float32
                _flux_pipe = FluxPipeline.from_pretrained(
                    "black-forest-labs/FLUX.1-schnell",
                    torch_dtype=dtype
                )
                _device = "cpu"
                print("Image pipeline loaded on CPU (this will be slower)")
            else:
                raise

def create_image(
    prompt: str,
    subject: str,
    theme: str,
    negative_prompt: str = None,
    *,
    reuse_existing: bool = False,
):
    global _flux_pipe, _device

    output_path = os.path.join(".", "videogen", "images", theme)
    os.makedirs(output_path, exist_ok=True)
    save_path = os.path.join(output_path, f"{subject.lower()}.png")

    if reuse_existing and os.path.exists(save_path):
        print(f"Image for subject=[{subject}] already exists, skipping (--reuse-media).")
        return Image.open(save_path)

    if _flux_pipe is None:
        load_pipeline()

    print(f"Generating image for subject=[{subject}] on {_device}")

    seed = stream_inference_seed(subject=subject, theme=theme)
    gen = torch.Generator(device=_device)
    gen.manual_seed(seed)

    image = _flux_pipe(
        prompt,
        guidance_scale=0.0,
        num_inference_steps=4,  # Reduced from 50 for faster inference on older hardware
        max_sequence_length=256,
        width=1536,
        height=864,
        generator=gen,
    ).images[0]

    image.save(save_path)

    print(f'Image for subject=[{subject}] generated and saved to {save_path}')

    return image
