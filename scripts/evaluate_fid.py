import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from tqdm import tqdm

# Import our custom modules
from models.dit import RoutedDiT
from models.text_encoder import TextEncoder
from core.guidance_wrapper import SparseGuidanceWrapper
from core.euler_sampler import euler_sample_sg
from data.dataset import HFImageTextDataset

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📊 Initializing FID Evaluation on {device}...")

    # 1. Initialize FID Metric (runs on InceptionV3 features)
    fid = FrechetInceptionDistance(feature=2048).to(device)

    # 2. Load Models (Assuming you have trained weights now)
    print("Loading models...")
    text_encoder = TextEncoder(device=device)
    base_dit = RoutedDiT(in_channels=4, hidden_size=768, depth=12, num_heads=12).to(device)
    
    # NOTE: Uncomment this in production to load your trained weights
    # base_dit.load_state_dict(torch.load("checkpoints/routed_dit_epoch_100.pth"))
    
    sg_model = SparseGuidanceWrapper(base_dit).to(device)

    # 3. Load Dataset (Real Images)
    print("Loading Real Validation Data...")
    dataset = HFImageTextDataset(dataset_name="lambdalabs/pokemon-blip-captions", resolution=64)
    # Just evaluating on 64 images for a quick MVP test
    subset_indices = list(range(64)) 
    
    real_images_batch = []
    prompts = []
    for idx in subset_indices:
        img, txt = dataset[idx]
        # FID expects uint8 images in [0, 255]
        img_uint8 = ((img * 0.5 + 0.5) * 255).to(torch.uint8)
        real_images_batch.append(img_uint8)
        prompts.append(txt)

    real_images_tensor = torch.stack(real_images_batch).to(device)
    
    # Add real images to the FID calculator
    fid.update(real_images_tensor, real=True)

    # 4. Generate Fake Images using Sparse Guidance
    print("Generating Fake Images with Sparse Guidance...")
    fake_images_batch = []
    
    # Process in smaller chunks to avoid Out-Of-Memory errors
    chunk_size = 16
    for i in tqdm(range(0, len(prompts), chunk_size), desc="Generating Chunks"):
        chunk_prompts = prompts[i:i+chunk_size]
        B = len(chunk_prompts)
        
        with torch.no_grad():
            c = text_encoder.encode(chunk_prompts)
            z = torch.randn(B, 4, 32, 32, device=device) # Latent size
            
            # 🚀 THE MAGIC: Generate with Sparse Guidance
            generated_latents = euler_sample_sg(
                model_wrapper=sg_model,
                z=z, c=c, num_steps=40, 
                gamma_strong=0.0, gamma_weak=0.7, omega=1.5
            )
            
            # NOTE: In a full pipeline, you would decode the latents through a VAE here.
            # For this MVP, we will directly upscale the latents to simulate image output
            fake_images = torch.nn.functional.interpolate(generated_latents, size=(64, 64), mode='bilinear')
            
            # Convert to uint8 for FID
            fake_uint8 = ((fake_images * 0.5 + 0.5) * 255).to(torch.uint8)
            fake_images_batch.append(fake_uint8)

    fake_images_tensor = torch.cat(fake_images_batch, dim=0).to(device)
    
    # Add fake images to the FID calculator
    fid.update(fake_images_tensor, real=False)

    # 5. Compute and Output the final score
    print("🧮 Calculating final FID Score...")
    fid_score = fid.compute()
    print(f"========================================")
    print(f"🏆 Final FID Score: {fid_score.item():.4f}")
    print(f"========================================")

if __name__ == "__main__":
    main()