import torch
import torch.nn as nn
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

class TextEncoder(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cuda"):
        super().__init__()
        self.device = device
        print(f"Loading Text Encoder: {model_name}...")
        
        # Load standard CLIP tokenizer and text model
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.model = CLIPTextModelWithProjection.from_pretrained(model_name).to(device)
        
        # Freeze the text encoder (we don't train CLIP, we only train the DiT)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode(self, text_prompt):
        """
        Takes a string prompt (or list of strings) and returns the pooled text embedding.
        
        Args:
            text_prompt (str or list): The text to guide the image generation.
            
        Returns:
            torch.Tensor: Pooled text embedding of shape [Batch, 768]
        """
        # Ensure input is a list for the tokenizer
        if isinstance(text_prompt, str):
            text_prompt = [text_prompt]

        # Tokenize the text
        inputs = self.tokenizer(
            text_prompt, 
            padding="max_length", 
            max_length=77, 
            truncation=True, 
            return_tensors="pt"
        ).to(self.device)
        
        # Extract embeddings
        outputs = self.model(**inputs)
        
        # Get the pooled output (CLIP's global text representation)
        # For clip-vit-base-patch32, this is a 512-dimensional vector
        text_embeds = outputs.text_embeds 
        
        # Pad from 512 to 768 to match the text_embed_proj layer in our RoutedDiT skeleton
        B = text_embeds.shape[0]
        padding = torch.zeros(B, 768 - text_embeds.shape[1], device=self.device)
        text_embeds = torch.cat([text_embeds, padding], dim=1)
        
        return text_embeds