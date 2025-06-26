import torch
from diffusers import FluxPipeline
import os

def create_image(prompt: str, subject: str, theme: str):
    print(f'Generating image for subject=[{subject}]')
    
    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()

    image = pipe(
        prompt,
        guidance_scale=0.0,
        num_inference_steps=50,
        max_sequence_length=256,
        width=1536,
        height=864,
        generator=torch.Generator("cuda")
    ).images[0]
    
    output_path = os.path.join(".", "videogen", "images", theme)
    os.makedirs(output_path, exist_ok=True)
    
    save_path = os.path.join(output_path, f"{subject.lower()}.png")
    image.save(save_path)
    
    print(f'Image for subject=[{subject}] generated and saved to {save_path}')
    
    return image