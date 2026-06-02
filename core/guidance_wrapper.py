import torch
import torch.nn as nn
from .sparse_utils import generate_sparsity_mask

class SparseGuidanceWrapper(nn.Module):
    """
    Wraps a Sparsity-Aware Diffusion Transformer for Sparse Guidance inference.
    It handles the batch duplication, mask generation, and the final 
    vector extrapolation (Equation 7 from the paper).
    """
    def __init__(self, model, patch_size=2):
        super().__init__()
        self.model = model
        self.patch_size = patch_size

    def forward(self, x_t, t, c, gamma_strong=0.0, gamma_weak=0.7, omega=1.5):
        """
        Executes the dual-branch forward pass and computes the guided velocity/noise.
        
        Args:
            x_t: Latent image tensor at timestep t. Shape: [B, C, H, W]
            t: Timestep tensor. Shape: [B]
            c: Text conditioning embeddings. Shape: [B, D]
            gamma_strong: Sparsity for the strong branch (usually 0.0 for 100% tokens).
            gamma_weak: Sparsity for the weak branch (e.g., 0.7 to drop 70% of tokens).
            omega: The Sparse Guidance scale multiplier.
            
        Returns:
            torch.Tensor: The steered velocity prediction.
        """
        B, C, H, W = x_t.shape
        
        # Calculate total number of sequence tokens based on the latent spatial dimensions
        num_tokens = (H // self.patch_size) * (W // self.patch_size)
        
        # ==========================================
        # 1. Duplicate Inputs for Parallel GPU Processing
        # ==========================================
        # We concatenate along the batch dimension so the GPU computes both 
        # the strong and weak passes simultaneously in one highly-optimized sweep.
        x_in = torch.cat([x_t, x_t], dim=0)
        t_in = torch.cat([t, t], dim=0)
        c_in = torch.cat([c, c], dim=0)
        
        # ==========================================
        # 2. Generate the Sparsity Masks
        # ==========================================
        # Generate two separate boolean masks
        mask_strong = generate_sparsity_mask(B, num_tokens, gamma_strong, x_t.device)
        mask_weak = generate_sparsity_mask(B, num_tokens, gamma_weak, x_t.device)
        
        # Combine them to match the concatenated inputs [2B, Num_Tokens]
        batched_masks = torch.cat([mask_strong, mask_weak], dim=0)
        
        # ==========================================
        # 3. Backbone Forward Pass
        # ==========================================
        # Feed everything into the RoutedDiT. 
        # The routing attention layers will automatically drop the tokens where the mask is False.
        predictions = self.model(x_in, t_in, c_in, sparsity_mask=batched_masks)
        
        # ==========================================
        # 4. Extrapolate (The SG Equation)
        # ==========================================
        # Split predictions back into strong and weak tensors
        pred_strong, pred_weak = predictions.chunk(2, dim=0)
        
        # Apply the Sparse Guidance Extrapolation Formula (Equation 7)
        # D_SG(c) = omega * D_strong(c) + (1 - omega) * D_weak(c)
        pred_guided = (omega * pred_strong) + ((1.0 - omega) * pred_weak)
        
        return pred_guided