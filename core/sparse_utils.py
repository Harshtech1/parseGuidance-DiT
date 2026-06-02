import torch

def generate_sparsity_mask(batch_size, num_tokens, gamma, device="cuda"):
    """
    Generates a boolean sparsity mask where True represents keeping a token 
    and False represents dropping it.
    
    Args:
        batch_size (int): Number of items in the current batch.
        num_tokens (int): Total sequence length (number of patches in the DiT).
        gamma (float): Sparsity rate between 0.0 and 1.0. 
                       (e.g., 0.7 means drop 70% of tokens, keep 30%).
        device (str/torch.device): Device to allocate the mask tensor on.
        
    Returns:
        torch.Tensor: A boolean mask of shape [batch_size, num_tokens]
    """
    # If gamma is 0, we keep 100% of the tokens (Fully Dense pass)
    if gamma <= 0.0:
        return torch.ones((batch_size, num_tokens), dtype=torch.bool, device=device)
        
    # If gamma is 1, we drop all tokens (Extreme boundary condition)
    if gamma >= 1.0:
        return torch.zeros((batch_size, num_tokens), dtype=torch.bool, device=device)

    # Calculate exactly how many tokens must be kept
    num_keep = int(num_tokens * (1.0 - gamma))
    # Ensure we keep at least one token to prevent matrix multiplication crashes
    num_keep = max(1, min(num_keep, num_tokens))

    # Generate random scores for every token across the batch
    # This simulates a uniform token-dropout pattern across the spatial dimension
    scores = torch.rand(batch_size, num_tokens, device=device)
    
    # Find the threshold score value at the cutoff rank
    # torch.topk returns values sorted from largest to smallest
    threshold_values, _ = torch.topk(scores, k=num_keep, dim=1)
    
    # The minimum value in the top-K is our threshold for each batch item
    cutoff = threshold_values[:, -1].unsqueeze(1)
    
    # Any token with a score greater than or equal to the cutoff is kept (True)
    sparsity_mask = scores >= cutoff
    
    return sparsity_mask

def apply_mask_to_sequence(x, mask):
    """
    A helper function to compress a 3D sequence tensor based on a 2D boolean mask.
    Useful if you want to inspect shapes during debugging.
    
    Args:
        x (torch.Tensor): Sequence tensor of shape [B, T, D]
        mask (torch.Tensor): Boolean mask of shape [B, T]
        
    Returns:
        List of torch.Tensor: Compressed tensors for each batch element.
    """
    B, T, D = x.shape
    return [x[b, mask[b]] for b in range(B)]