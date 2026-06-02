import torch
from torch.utils.data import Dataset
from torchvision import transforms
from datasets import load_dataset

class HFImageTextDataset(Dataset):
    """
    A PyTorch Dataset that automatically downloads and streams text-to-image 
    data from the Hugging Face Hub for rapid MVP testing.
    """
    def __init__(self, dataset_name="lambdalabs/pokemon-blip-captions", resolution=64):
        """
        Args:
            dataset_name (str): The Hugging Face dataset repository.
            resolution (int): Resolution to resize and crop the images to.
        """
        self.resolution = resolution
        
        print(f"🌐 Fetching dataset '{dataset_name}' from the internet...")
        # Automatically downloads and caches the dataset
        self.dataset = load_dataset(dataset_name, split="train")
        print(f"✅ Successfully loaded {len(self.dataset)} image-text pairs!")

        # Standard transformations for Diffusion Models
        self.transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # Fetch the item from the Hugging Face cache
        item = self.dataset[idx]
        
        # Extract image and text
        # The 'image' key holds a PIL Image object, 'text' holds the prompt
        image = item['image'].convert("RGB")
        text_prompt = item['text']
        
        # Apply visual transformations
        image_tensor = self.transform(image)
        
        return image_tensor, text_prompt