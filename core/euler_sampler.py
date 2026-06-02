import torch
from tqdm import tqdm

def euler_sample_sg(model_wrapper, z, c, num_steps=40, gamma_strong=0.0, gamma_weak=0.7, omega=1.5):
    """
    Euler sampler for Flow Matching with Sparse Guidance.
    
    Args:
        model_wrapper: An instance of SparseGuidanceWrapper.
        z: Initial pure noise tensor of shape [B, C, H, W] or [B, T, D] drawn from N(0, I).
        c: Text conditioning embeddings.
        num_steps: Number of integration steps (Paper uses 40 for ImageNet).
        gamma_strong: Sparsity rate for the strong branch.
        gamma_weak: Sparsity rate for the weak branch.
        omega: The Sparse Guidance scale (analogous to CFG scale).
        
    Returns:
        torch.Tensor: The final generated latent image.
    """
    x_t = z
    device = x_t.device
    
    # In Flow Matching (straight path), t goes from 0 (noise) to 1 (data)
    # The step size (dt) is constant.
    dt = 1.0 / num_steps
    timesteps = torch.linspace(0.0, 1.0 - dt, num_steps, device=device)
    
    model_wrapper.eval()
    with torch.no_grad():
        for t_val in tqdm(timesteps, desc="SG Euler Sampling"):
            # Create a batch of current timesteps
            t_tensor = torch.full((x_t.shape[0],), t_val, device=device)
            
            # Predict the velocity field using the SG Wrapper
            v_pred = model_wrapper(
                x_t=x_t, 
                t=t_tensor, 
                c=c, 
                gamma_strong=gamma_strong, 
                gamma_weak=gamma_weak, 
                omega=omega
            )
            
            # Euler Integration Step: x_{new} = x_{old} + v * dt
            x_t = x_t + v_pred * dt
            
    return x_t