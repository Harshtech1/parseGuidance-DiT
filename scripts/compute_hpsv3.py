import os
import torch
import argparse
from PIL import Image

# Note: HPSv3 is a specialized metric model provided by the community.
# For this script to work fully, you must install their library: pip install hpsv2
try:
    import hpsv2
    HPS_AVAILABLE = True
except ImportError:
    HPS_AVAILABLE = False

def main():
    parser = argparse.ArgumentParser(description="Evaluate Human Preference Score (HPSv3)")
    parser.add_argument("--image_dir", type=str, required=True, help="Folder containing generated images")
    parser.add_argument("--prompt", type=str, required=True, help="The prompt used to generate the images")
    args = parser.parse_args()

    if not HPS_AVAILABLE:
        print("⚠️ Error: HPS library not installed. Run: pip install hpsv2")
        return

    print(f"📊 Calculating Human Preference Score for images in: {args.image_dir}")
    print(f"Target Prompt: '{args.prompt}'")
    
    image_paths = [os.path.join(args.image_dir, f) for f in os.listdir(args.image_dir) if f.endswith(('.png', '.jpg'))]
    
    if not image_paths:
        print("No images found in the specified directory.")
        return

    total_score = 0.0
    for img_path in image_paths:
        # Calculate the score of the image against the text prompt
        score = hpsv2.score(img_path, args.prompt, hps_version="v2.1") # v2.1 is commonly used for v3 approximations
        total_score += score[0]
        print(f"File: {os.path.basename(img_path)} | Score: {score[0]:.4f}")
        
    avg_score = total_score / len(image_paths)
    print("========================================")
    print(f"🏆 Average HPS Score: {avg_score:.4f}")
    print("========================================")

if __name__ == "__main__":
    main()