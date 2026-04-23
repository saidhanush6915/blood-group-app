import cv2
import numpy as np
from PIL import Image

def preprocess_image(file_path):
    """
    Loads and preprocesses an image for MobileNetV2 prediction.
    Returns the batch tensor and the resized image.
    """
    # Load image using PIL to ensure RGB
    img = Image.open(file_path).convert('RGB')
    
    # Resize to 224x224 (standard for MobileNetV2)
    img_resized = img.resize((224, 224))
    
    # Convert to numpy array
    img_array = np.array(img_resized)
    
    # Expand dims to create a batch (1, 224, 224, 3)
    img_batch = np.expand_dims(img_array, axis=0)
    
    # Normalize using MobileNetV2 standard [-1, 1] preprocessing
    img_batch = (img_batch / 127.5) - 1.0
    
    return img_batch, img_resized

def highlight_agglutination(file_path):
    """
    Uses OpenCV to highlight areas of potential agglutination 
    (clumping of red blood cells).
    Returns the processed image as an RGB numpy array.
    """
    # Read the image with OpenCV
    img = cv2.imread(file_path)
    if img is None:
        return None
        
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply Adaptive Thresholding
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contours on the original image (make a copy)
    highlighted = img.copy()
    
    # Draw contours with a green color, thickness 2
    cv2.drawContours(highlighted, contours, -1, (0, 255, 0), 2)
    
    # Convert back to RGB for Streamlit compatibility
    highlighted_rgb = cv2.cvtColor(highlighted, cv2.COLOR_BGR2RGB)
    
    return highlighted_rgb
