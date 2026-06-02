import os
import argparse
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from data.dataset import HFImageTextDataset
# Import our custom modules
from models.dit import RoutedDiT
from models.text_encoder import TextEncoder
from core.sparse_utils import generate_sparsity_mask

# Note: We will create the dataset loader in the next file.
# ==========================================
    # 2. Setup Data Loader
    # ==========================================
print("Initializing Hugging Face Data Stream...")
    # Using 64x64 resolution for rapid MVP testing on the latent space
dataset = HFImageTextDataset(dataset_name="lambdalabs/pokemon-blip-captions", resolution=64)
    
    # num_workers=4 speeds up data loading by utilizing CPU cores
dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)       
# from data.dataset import ImageTextDataset

def compute_flow_matching_loss(model, x_data, text_embeds, gamma_train=0.5):
    """
    Computes the Flow Matching loss with Train-Time Token Routing.
    Equation 1 & 2 from the paper: v_target = x - z
    """
    B = x_data.shape[0]
    device = x_data.device
    
    # 1. Sample pure noise (z) from N(0, I)
    z = torch.randn_like(x_data)
    
    # 2. Sample continuous timesteps t from Uniform(0, 1)
    t = torch.rand((B,), device=device)
    
    # Reshape t for broadcasting over images [B, 1, 1, 1]
    t_expanded = t.view(B, 1, 1, 1)
    
    # 3. Create the intermediate interpolated image (x_t)
    # x_t = (1 - t) * z + t * x_data
    x_t = (1.0 - t_expanded) * z + t_expanded * x_data
    
    # 4. Calculate the target velocity vector (v_target)
    # v_target = dx_t / dt = x_data - z
    v_target = x_data - z
    
    # 5. Generate the Train-Time Sparsity Mask
    # The paper trains with a fixed dropout rate (e.g., 50% or gamma=0.5)
    num_tokens = (x_data.shape[2] // 2) * (x_data.shape[3] // 2) # Assuming patch_size=2
    sparsity_mask = generate_sparsity_mask(B, num_tokens, gamma_train, device)
    
    # 6. Predict velocity using the Routed Backbone
    v_pred = model(x=x_t, t=t, text_embeds=text_embeds, sparsity_mask=sparsity_mask)
    
    # 7. Compute Mean Squared Error Loss
    loss = F.mse_loss(v_pred, v_target)
    
    return loss

def main():
    parser = argparse.ArgumentParser(description="Train a Routed DiT with Flow Matching")
    parser.add_argument("--batch_size", type=int, default=16, help="GPU batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (AdamW)")
    parser.add_argument("--gamma_train", type=float, default=0.5, help="Train-time sparsity rate (0.5 = 50% dropped)")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save weights")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"🔥 Initializing Sparse Training on {device}...")
    print(f"Batch Size: {args.batch_size} | LR: {args.lr} | Train Sparsity (γ): {args.gamma_train}")

    # ==========================================
    # 1. Initialize Models & Optimizers
    # ==========================================
    # We keep the text encoder frozen during training to save GPU memory
    text_encoder = TextEncoder(device=device)
    text_encoder.eval()
    
    # Initialize the core Routed DiT
    model = RoutedDiT(in_channels=4, hidden_size=768, depth=12, num_heads=12).to(device)
    model.train()
    
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # ==========================================
    # 2. Setup Data Loader (Placeholder for next step)
    # ==========================================
    # dataset = ImageTextDataset("path/to/data")
    # dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    
    # Simulated Dataloader for immediate structural testing
    print("Initializing simulated data stream...")
    def simulated_dataloader():
        for _ in range(50): # 50 batches per epoch
            # Simulating a batch of 64x64 latent images and string prompts
            yield torch.randn(args.batch_size, 4, 64, 64), ["A photo of a cat"] * args.batch_size
    dataloader = simulated_dataloader()

    # ==========================================
    # 3. The Training Loop
    # ==========================================
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        
        # Using tqdm for a clean, real-time progress bar
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        
        for batch_idx, (images, prompts) in enumerate(progress_bar):
            images = images.to(device)
            
            # Extract text embeddings contextually (no gradients needed here)
            with torch.no_grad():
                text_embeds = text_encoder.encode(prompts)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass & Flow Matching Loss calculation
            loss = compute_flow_matching_loss(model, images, text_embeds, gamma_train=args.gamma_train)
            
            # Backpropagation
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients in Transformers
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update weights
            optimizer.step()
            
            # Update logging metrics
            epoch_loss += loss.item()
            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
        # Calculate average loss for the epoch
        avg_loss = epoch_loss / 50 # (replace 50 with len(dataloader) in production)
        print(f"📈 Epoch {epoch} Complete | Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            ckpt_path = os.path.join(args.save_dir, f"routed_dit_epoch_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"💾 Checkpoint saved to {ckpt_path}")

if __name__ == "__main__":
    main()
