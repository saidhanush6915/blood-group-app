import os
from PIL import Image, ImageDraw, ImageFont
import random

groups = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
splits = ["train", "val"]

def create_image(text, filepath):
    # Create an image with random background color
    bg_color = (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200))
    img = Image.new('RGB', (224, 224), color=bg_color)
    d = ImageDraw.Draw(img)
    
    # Try to load a font, otherwise use default
    try:
        font = ImageFont.truetype("arial.ttf", 60)
    except IOError:
        font = ImageFont.load_default()
        
    # Add random lines to simulate complex patterns
    for _ in range(10):
        start = (random.randint(0, 224), random.randint(0, 224))
        end = (random.randint(0, 224), random.randint(0, 224))
        d.line([start, end], fill=(255, 255, 255), width=3)
        
    # Draw text in the middle
    # Use textbbox if available (Pillow 8.0+)
    try:
        bbox = d.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    except AttributeError:
        # Fallback for older Pillow
        text_width, text_height = d.textsize(text, font=font)

    x = (224 - text_width) / 2
    y = (224 - text_height) / 2
    
    # Draw text shadow for better visibility
    d.text((x+2, y+2), text, fill="black", font=font)
    d.text((x, y), text, fill="white", font=font)
    
    img.save(filepath)

def main():
    base_dir = "dataset"
    os.makedirs(base_dir, exist_ok=True)
    
    for split in splits:
        split_dir = os.path.join(base_dir, split)
        
        for bg in groups:
            bg_dir = os.path.join(split_dir, bg)
            os.makedirs(bg_dir, exist_ok=True)
            
            # Generate 15 images for train, 5 for val
            num_images = 15 if split == "train" else 5
            
            for i in range(num_images):
                filename = f"{bg.replace('+', 'pos').replace('-', 'neg')}_{i}.jpg"
                filepath = os.path.join(bg_dir, filename)
                create_image(bg, filepath)
                
            print(f"Created {num_images} dummy images for {split}/{bg}")

if __name__ == "__main__":
    main()
