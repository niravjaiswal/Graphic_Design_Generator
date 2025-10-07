import os
import csv
from PIL import Image
from tqdm import tqdm
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

# === CONFIGURATION ===
IMAGE_FOLDER = "./2024 Projects"  # folder containing PNGs
OUTPUT_CSV = "style_captions.csv"
STYLE_TAG = "sports-promo style"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Use a small BLIP model that works well on M4
MODEL_NAME = "Salesforce/blip-image-captioning-base"

# === LOAD MODEL ===
print(f"🔹 Loading BLIP model ({MODEL_NAME}) on {DEVICE} ...")
processor = BlipProcessor.from_pretrained(MODEL_NAME)
model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
model.to(DEVICE)

# === STYLE-AWARE PROMPT ===
STYLE_PROMPT = (
    "Describe this image as a sports marketing poster, "
    "including background colors, textures or gradients, typography, text placement, "
    "lighting, and composition. Use concise, professional language suitable for design training."
)

# === CAPTION LOOP ===
images = sorted([f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(".png")])
rows = []

for img_name in tqdm(images, desc="Generating style-aware captions"):
    img_path = os.path.join(IMAGE_FOLDER, img_name)
    try:
        image = Image.open(img_path).convert("RGB")
        # Combine image + style prompt
        inputs = processor(images=image, text=STYLE_PROMPT, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=100)
        caption = processor.decode(output[0], skip_special_tokens=True)
        rows.append({"filename": img_name, "caption": f"{STYLE_TAG}, {caption}"})
    except Exception as e:
        print(f"❌ Error processing {img_name}: {e}")

# === SAVE TO CSV ===
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "caption"])
    writer.writeheader()
    writer.writerows(rows)

print(f"✅ Done! {len(rows)} captions saved to '{OUTPUT_CSV}'")