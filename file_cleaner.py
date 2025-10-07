import os
from PIL import Image
import imagehash
from tqdm import tqdm
import shutil

# === CONFIGURATION ===
FOLDER = "./2024 Projects"         # Folder to scan
MOVE_DELETED = True                # Move to folder instead of delete
HASH_SIZE = 8                      # Lower = more forgiving of differences (8–16 typical)
DUPLICATE_THRESHOLD = 20            # Higher = more forgiving (0–64 typical, 5-10 good for similar images)
# =====================

def ensure_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)

def is_image_file(filename):
    return any(filename.lower().endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"])

def get_image_hash(image_path):
    try:
        with Image.open(image_path) as img:
            # Use multiple hash types for better similarity detection
            # Average hash is more forgiving of color/exposure changes
            ahash = imagehash.average_hash(img, hash_size=HASH_SIZE)
            # Perceptual hash is good for structural similarities
            phash = imagehash.phash(img, hash_size=HASH_SIZE)
            # Difference hash is good for edge detection
            dhash = imagehash.dhash(img, hash_size=HASH_SIZE)
            return {'ahash': ahash, 'phash': phash, 'dhash': dhash}
    except Exception as e:
        print(f"❌ Error hashing {image_path}: {e}")
        return None

def are_images_similar(hash1, hash2, threshold):
    """Check if two images are similar using multiple hash comparisons"""
    if hash1 is None or hash2 is None:
        return False
    
    # Check similarity using all three hash types
    ahash_diff = abs(hash1['ahash'] - hash2['ahash'])
    phash_diff = abs(hash1['phash'] - hash2['phash'])
    dhash_diff = abs(hash1['dhash'] - hash2['dhash'])
    
    # Consider images similar if at least 2 out of 3 hashes are within threshold
    similar_count = sum([
        ahash_diff <= threshold,
        phash_diff <= threshold,
        dhash_diff <= threshold
    ])
    
    return similar_count >= 2

def get_file_priority(filename):
    """Assign priority to files based on naming conventions. Higher = keep"""
    filename_lower = filename.lower()
    
    # Highest priority: files with "revised" or "final"
    if any(word in filename_lower for word in ["revised", "final", "new", "v2", "v3"]):
        return 3
    # Medium priority: files with "copy"
    elif "copy" in filename_lower:
        return 2
    # Lowest priority: original files
    else:
        return 1

def move_or_delete(file_path, dest_folder):
    if MOVE_DELETED:
        ensure_folder(dest_folder)
        shutil.move(file_path, os.path.join(dest_folder, os.path.basename(file_path)))
    else:
        os.remove(file_path)

def main():
    print("🔍 Scanning folder:", FOLDER)
    all_files = [
        os.path.join(FOLDER, f)
        for f in os.listdir(FOLDER)
        if os.path.isfile(os.path.join(FOLDER, f))
    ]

    # Step 1: Remove non-PNGs
    for file in tqdm(all_files, desc="Filtering non-PNGs"):
        if not file.lower().endswith(".png"):
            move_or_delete(file, os.path.join(FOLDER, "non_png_removed"))
    # Refresh file list
    all_files = [
        os.path.join(FOLDER, f)
        for f in os.listdir(FOLDER)
        if f.lower().endswith(".png")
    ]

    # Step 2: Compute hashes and find near-duplicates
    hashes = {}
    duplicates_to_remove = []

    print("\n🔢 Computing perceptual hashes...")
    for file in tqdm(all_files):
        h = get_image_hash(file)
        if h is None:
            continue

        duplicate_found = False
        for existing_path, existing_hash in hashes.items():
            if are_images_similar(h, existing_hash, DUPLICATE_THRESHOLD):
                # Near duplicate found
                duplicate_found = True

                # Decide which one to keep based on priority
                file_basename = os.path.basename(file).lower()
                existing_basename = os.path.basename(existing_path).lower()
                
                # Priority: revised > final > copy > original
                file_priority = get_file_priority(file_basename)
                existing_priority = get_file_priority(existing_basename)

                if file_priority > existing_priority:
                    # Keep current file, mark existing for removal
                    duplicates_to_remove.append(existing_path)
                    del hashes[existing_path]
                    hashes[file] = h
                else:
                    # Keep existing, mark current for removal
                    duplicates_to_remove.append(file)
                break

        if not duplicate_found:
            hashes[file] = h

    # Remove duplicates
    print(f"\n🗑️ Removing {len(duplicates_to_remove)} duplicate/similar images...")
    for duplicate in tqdm(duplicates_to_remove):
        if os.path.exists(duplicate):  # Check if file still exists
            move_or_delete(duplicate, os.path.join(FOLDER, "duplicates_removed"))

    print("\n✅ Cleaning complete.")
    print(f"Remaining PNG images: {len(hashes)}")
    print("Removed non-PNGs → moved to ./non_png_removed/")
    print("Removed duplicates → moved to ./duplicates_removed/")

if __name__ == "__main__":
    main()