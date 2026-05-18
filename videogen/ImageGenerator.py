import torch
from diffusers import Flux2KleinPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import os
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
        _flux_pipe = Flux2KleinPipeline.from_pretrained(
            "black-forest-labs/FLUX.2-klein-9B",
            torch_dtype=torch.bfloat16
        ).to("cuda:0")

        # load ChibiCuddle LoRA (Soft 3D Children Style)
        lora_path = hf_hub_download("EmilioVullo/ChibiCuddle", "ChibiCuddle.safetensors")
        state_dict = load_file(lora_path)
        
        peft_dict = {}
        for k, v in state_dict.items():
            # .alpha keys are intentionally dropped because they lack "lora" in their name and Diffusers would throw a TypeError ("Invalid LoRA checkpoint") otherwise.
            if k.endswith(".lora_down.weight"):
                peft_dict[k.replace(".lora_down.weight", ".lora_A.weight")] = v
            elif k.endswith(".lora_up.weight"):
                peft_dict[k.replace(".lora_up.weight", ".lora_B.weight")] = v
                
        _flux_pipe.load_lora_weights(peft_dict)
        _flux_pipe.fuse_lora(lora_scale=0.85)
        print("Image pipeline loaded (with ChibiCuddle LoRA).")

def create_image(prompt: str, subject: str, theme: str):
    global _flux_pipe
    if _flux_pipe is None:
        load_pipeline()

    print(f'Generating image for subject=[{subject}]')

    image = _flux_pipe(
        prompt=prompt,
        guidance_scale=1.0,        # ComfyUI: CFGGuider = 5
        num_inference_steps=20,    # ComfyUI: Flux2Scheduler = 20 (4 is for Fast-Models, here we use the base model!)
        max_sequence_length=256,
        width=960,                 # Match Video Pipeline Resolution
        height=576,                # Match Video Pipeline Resolution
        generator=torch.Generator("cuda:0").manual_seed(0)
    ).images[0]

    output_path = os.path.join(".", "videogen", "images", theme)
    os.makedirs(output_path, exist_ok=True)

    save_path = os.path.join(output_path, f"{subject.lower()}.png")
    image.save(save_path)

    print(f'Image for subject=[{subject}] generated and saved to {save_path}')

    return image


def create_background_image(prompt: str, theme: str) -> str:
    """
    Generate a thematic background image for the layout.
    Called once per theme and saved to moviegen/img/background/{theme}/.
    Skipped if the file already exists.
    """
    output_path = os.path.join(".", "moviegen", "img", "background", theme)
    os.makedirs(output_path, exist_ok=True)
    save_path = os.path.join(output_path, "background.png")

    if os.path.exists(save_path):
        print(f"Background for theme=[{theme}] already exists, skipping generation.")
        return save_path

    # make sure pipeline is loaded
    global _flux_pipe
    if _flux_pipe is None:
        load_pipeline()

    print(f'Generating background image for theme=[{theme}]...')

    # background without ChibiCuddle style: no face trigger, no ppstyle = pure environment
    bg_image = _flux_pipe(
        prompt=prompt,
        guidance_scale=1.0,
        num_inference_steps=20,
        max_sequence_length=256,
        width=1280,   # wider than subject images (16:9 for full background)
        height=720,
        generator=torch.Generator("cuda:0").manual_seed(42)
    ).images[0]

    bg_image.save(save_path)
    print(f'Background image for theme=[{theme}] saved to {save_path}')
    return save_path
