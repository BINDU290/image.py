# install dependencies first:
# pip install diffusers transformers accelerate safetensors torch

import torch
from diffusers import StableDiffusionPipeline

def generate_image(prompt, output_path="generated.png"):
    # Load Stable Diffusion model from Hugging Face (no API key required for public models)
    model_id = "runwayml/stable-diffusion-v1-5"

    # use GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load pipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device=="cuda" else torch.float32
    )
    pipe = pipe.to(device)

    # Generate image
    image = pipe(prompt).images[0]

    # Save image
    image.save(output_path)
    print(f"Image saved as {output_path}")

# Example usage
generate_image("Water fall from the mountains")
