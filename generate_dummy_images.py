import os
import cv2
import numpy as np

# Ensure directories exist
os.makedirs("dataset/normal", exist_ok=True)
os.makedirs("dataset/abnormal", exist_ok=True)

# Image parameters
img_size = (224, 224)
num_images_per_class = 25

print("Generating synthetic X-Ray images for testing...")

for i in range(num_images_per_class):
    # --- Generate NORMAL X-Ray imitation ---
    # Create black background
    normal_img = np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8)
    # Add some noise
    noise = np.random.normal(0, 10, (img_size[0], img_size[1], 3)).astype(np.uint8)
    normal_img = cv2.add(normal_img, noise)
    
    # Draw two "lungs" (gray ellipses)
    # Left lung
    cv2.ellipse(normal_img, (70, 112), (30, 70), angle=10, startAngle=0, endAngle=360, color=(100, 100, 100), thickness=-1)
    # Right lung
    cv2.ellipse(normal_img, (154, 112), (30, 70), angle=-10, startAngle=0, endAngle=360, color=(100, 100, 100), thickness=-1)
    
    # Add some blur to make it look smooth
    normal_img = cv2.GaussianBlur(normal_img, (15, 15), 0)
    
    cv2.imwrite(f"dataset/normal/normal_{i+1}.jpg", normal_img)

    
    # --- Generate ABNORMAL (Diseased) X-Ray imitation ---
    abnormal_img = np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8)
    # Add some noise
    noise = np.random.normal(0, 10, (img_size[0], img_size[1], 3)).astype(np.uint8)
    abnormal_img = cv2.add(abnormal_img, noise)
    
    # Draw two "lungs" (gray ellipses)
    cv2.ellipse(abnormal_img, (70, 112), (30, 70), angle=10, startAngle=0, endAngle=360, color=(100, 100, 100), thickness=-1)
    cv2.ellipse(abnormal_img, (154, 112), (30, 70), angle=-10, startAngle=0, endAngle=360, color=(100, 100, 100), thickness=-1)
    
    # Add "opacities" or "infections" (bright white circles) to represent abnormalities like Pneumonia/Tumor
    num_opacities = np.random.randint(2, 6)
    for _ in range(num_opacities):
        x = np.random.randint(60, 160)
        y = np.random.randint(70, 160)
        r = np.random.randint(10, 25)
        cv2.circle(abnormal_img, (x, y), r, (220, 220, 220), -1)

    # Add blur
    abnormal_img = cv2.GaussianBlur(abnormal_img, (15, 15), 0)
    
    cv2.imwrite(f"dataset/abnormal/abnormal_{i+1}.jpg", abnormal_img)

print(f"Generated {num_images_per_class} normal and {num_images_per_class} abnormal synthetic images.")
