import torch
from diffusers import FluxPipeline
import os
import torch
import gc

_flux_pipe = None  # global variable to cache the pipeline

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
    global _flux_pipe
    if _flux_pipe is None:
        print("Loading image generation pipeline...")
        _flux_pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-schnell",
            torch_dtype=torch.bfloat16
        ).to("cuda:0")
        print("Image pipeline loaded.")

def create_image(prompt: str, subject: str, theme: str):
    global _flux_pipe
    if _flux_pipe is None:
        load_pipeline()

    print(f'Generating image for subject=[{subject}]')

    image = _flux_pipe(
        prompt,
        guidance_scale=0.0,
        num_inference_steps=50,
        max_sequence_length=256,
        width=1536,
        height=864,
        generator=torch.Generator("cuda:0")
    ).images[0]

    output_path = os.path.join(".", "videogen", "images", theme)
    os.makedirs(output_path, exist_ok=True)

    save_path = os.path.join(output_path, f"{subject.lower()}.png")
    image.save(save_path)

    print(f'Image for subject=[{subject}] generated and saved to {save_path}')

    return image
