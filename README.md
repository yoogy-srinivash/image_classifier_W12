# CIFAR-10 Image Classifier

## Overview

A simple yet effective CNN-based image classification application trained on the **CIFAR-10 dataset**. This project includes both a training pipeline and a user-friendly web interface powered by Gradio for real-time image predictions.

## Features

- ✅ **CNN Model**: SimpleCNN architecture with 2 convolutional layers and fully connected classifier
- ✅ **CIFAR-10 Support**: Classifies images into 10 categories
- ✅ **Web Interface**: Interactive Gradio UI for image upload and prediction
- ✅ **GPU/CPU Support**: Automatically detects and uses CUDA if available
- ✅ **Real-time Predictions**: Get instant predictions with confidence scores
- ✅ **Easy Training**: Simple training pipeline with configurable hyperparameters

## Dataset

**CIFAR-10** - Canadian Institute For Advanced Research
- **Classes**: 10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
- **Images**: 60,000 total (50,000 training, 10,000 test)
- **Image Size**: 32×32 pixels
- **Format**: RGB color images

## Model Architecture

### SimpleCNN
```
Input (32×32×3)
    ↓
Conv2d(3 → 32, kernel=3, padding=1) + ReLU + MaxPool(2×2)
    ↓
Conv2d(32 → 64, kernel=3, padding=1) + ReLU + MaxPool(2×2)
    ↓
Flatten → Linear(64×8×8 → 256) + ReLU
    ↓
Linear(256 → 10)
    ↓
Output (10 classes)
```

**Parameters**:
- Optimizer: Adam (lr=0.001)
- Loss Function: CrossEntropyLoss
- Batch Size: 64
- Epochs: 5

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. **Clone/Navigate to the project**:
   ```bash
   cd image_classifier
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Model

Run the training script to train the CNN on CIFAR-10:

```bash
python train.py
```

This will:
- Download CIFAR-10 dataset (if not already downloaded)
- Train the model for 5 epochs
- Save the trained model to `models/best_model.pth`

**Output**:
```
Epoch [1/5] - Loss: 2.2145
Epoch [2/5] - Loss: 1.8934
Epoch [3/5] - Loss: 1.6234
Epoch [4/5] - Loss: 1.4567
Epoch [5/5] - Loss: 1.3289
Model saved to models/best_model.pth
```

### Running the Web App

Launch the interactive Gradio interface for image classification:

```bash
python app/app.py
```

This will start a web server (typically at `http://localhost:7860`):
- Upload an image (JPEG, PNG, etc.)
- Get instant prediction with confidence score
- Share the interface link if using `share=True`

**Example Output**:
```
Prediction: dog
Confidence: 0.92
```

## Project Structure

```
image_classifier/
├── README.md          # Project documentation
├── train.py           # Training script
├── app/
│   └── app.py         # Gradio web interface
├── src/
│   ├── model.py       # SimpleCNN model definition
│   ├── predict.py     # Inference/prediction utilities
│   └── preprocess.py  # Image preprocessing pipeline
├── models/
│   └── best_model.pth # Trained model weights
├── data/
│   └── cifar-10-batches-py/  # CIFAR-10 dataset
└── output/
    └── plots/         # Training visualizations (if generated)
```

## Key Implementation Details

### Preprocessing
- **Resize**: 32×32 pixels
- **Normalization**: Mean=(0.5, 0.5, 0.5), Std=(0.5, 0.5, 0.5)
- **Conversion**: To tensor format

### Inference
- Model loads with `map_location` for CPU/GPU compatibility
- Predictions use softmax for probability distribution
- Returns label and confidence score

### Error Handling
- Try-catch blocks in app.py for graceful error handling
- Terminal logging for debugging
- Automatic device selection (GPU if available, else CPU)

## Dependencies

See `requirements.txt` for complete list. Key packages:
- **torch**: Deep learning framework
- **torchvision**: Vision utilities and datasets
- **gradio**: Web UI framework
- **Pillow**: Image processing

## Results

Expected performance on CIFAR-10 test set:
- **Architecture**: 2 Conv layers → reasonable baseline accuracy
- **Training**: 5 epochs on standard hyperparameters
- **Inference**: Fast predictions with GPU support

*Note: Actual accuracy depends on model convergence and training details*

## Future Enhancements

- [ ] Add data augmentation techniques
- [ ] Experiment with deeper architectures (ResNet, VGG)
- [ ] Implement validation/test evaluation metrics
- [ ] Add confusion matrix visualization
- [ ] Support custom image datasets
- [ ] Deploy to cloud platform (HuggingFace Spaces, Gradio Cloud)

## Author Notes

This is a learning project demonstrating:
- PyTorch CNN implementation
- Image classification pipeline
- Web UI integration with Gradio
- GPU/CPU abstraction
- Model serialization and inference