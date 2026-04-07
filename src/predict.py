import torch
import torch.nn.functional as F
from PIL import Image

from src.model import SimpleCNN
from src.preprocess import get_image_transform


# CIFAR-10 class labels (order MUST match training)
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_model(model_path="models/best_model.pth"):
    """
    Loads the trained model and prepares it for inference.
    """
    # Automatically select CPU or GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create model architecture
    model = SimpleCNN(num_classes=10)

    # Load trained weights safely (CPU/GPU compatible)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    # Move model to device and set inference mode
    model.to(device)
    model.eval()

    return model, device


def predict_image(pil_image):
    """
    Predicts the class label and confidence for a given PIL image.
    """
    # Load model
    model, device = load_model()

    # Apply SAME preprocessing as training
    transform = get_image_transform()
    image = transform(pil_image).unsqueeze(0)  # Add batch dimension

    image = image.to(device)

    # Disable gradient computation for inference
    with torch.no_grad():
        outputs = model(image)              # Logits
        probs = F.softmax(outputs, dim=1)   # Probabilities

        confidence, predicted_idx = torch.max(probs, 1)

    label = CLASS_NAMES[predicted_idx.item()]

    return label, confidence.item()
