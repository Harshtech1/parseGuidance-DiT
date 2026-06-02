import torch
import torch.nn as nn
import torch.nn.functional as F

class RoutedSelfAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, sparsity_mask=None):
        """
        x: Input sequence [Batch, Seq_Len, Dim]
        sparsity_mask: Boolean mask [Batch, Seq_Len] where True means keep, False means drop.
        """
        B, N, D = x.shape
        
        # If there's no mask, do a standard dense forward pass
        if sparsity_mask is None or sparsity_mask.all():
            qkv = self.qkv(x)
            qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn_output = F.scaled_dot_product_attention(q, k, v)
            attn_output = attn_output.transpose(1, 2).reshape(B, N, D)
            return self.proj(attn_output)

        # === THE ROUTING LOGIC ===
        
        # We need to process each item in the batch individually because 
        # different images might drop different amounts of tokens.
        # (In highly optimized CUDA code, you would use FlashAttention with var-len sequences,
        # but a list comprehension is conceptually accurate for PyTorch).
        
        output = torch.zeros_like(x) # Prepare output tensor with original shape
        
        for b in range(B):
            # Extract only the tokens we are keeping for this specific batch item
            keep_idx = sparsity_mask[b].nonzero(as_tuple=True)[0]
            
            # If everything was dropped (extreme case), just return zeros for this item
            if len(keep_idx) == 0:
                continue 
                
            # SLICE the tensor: It is now [Kept_Tokens, Dim]
            x_routed = x[b, keep_idx]
            
            # Calculate QKV only on the smaller, routed tensor! (THIS SAVES FLOPs)
            qkv = self.qkv(x_routed)
            qkv = qkv.reshape(len(keep_idx), 3, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]
            
            # Attention on the smaller tensor
            # Note: We add a batch dimension of 1 for scaled_dot_product_attention
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0) 
            attn_out = F.scaled_dot_product_attention(q, k, v).squeeze(0)
            
            attn_out = attn_out.transpose(0, 1).reshape(len(keep_idx), D)
            proj_out = self.proj(attn_out)
            
            # RE-INSERTION: Put the computed tokens back into their original spatial positions
            output[b, keep_idx] = proj_out
            
        return output