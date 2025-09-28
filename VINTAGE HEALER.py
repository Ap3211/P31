import requests
from PIL import Image
from io import BytesIO
from config import HF_API_KEY


INPAINTING_URL = "https://api-inference.huggingface.co/models/huggingface/painting"

HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

def generate_inpainting_image(prompt, image_path, mask_path):
    try:
        with open(image_path, "rb") as img_file, open(mask_path, "rb") as mask_file:
            files = {
                "image": img_file,
                "mask": mask_file
            }
            payload = {"inputs": prompt}
            response = requests.post(INPAINTING_URL, headers=HEADERS, files=files, data=payload)
            response.raise_for_status()
            return Image.open(BytesIO(response.content))
    except Exception as e:
        print(f" Error during inpainting: {e}")
        return None

def show_image(image):
    try:
        image.show()
    except Exception as e:
        print(f" Error displaying image: {e}")

def main():
    print(" Vintage Photo Restoration")
    prompt = input(" Describe the restoration (e.g., 'restore torn edges and faded faces'): ").strip()

    restored_image = generate_inpainting_image(prompt, "old_photo.png", "old_photo_mask.png")
    if restored_image:
        print(" Restoration complete. Displaying image...")
        show_image(restored_image)

        save_choice = input(" Save restored image as 'old_photo_restored.png'? (yes/no): ").strip().lower()
        if save_choice == "yes":
            restored_image.save("old_photo_restored.png")
            print(" Image saved successfully.")
        else:
            print(" Image not saved.")
    else:
        print(" Restoration failed.")

if __name__ == "__main__":
    main()
