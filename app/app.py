# app/app.py
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import gradio as gr
from PIL import Image

from src.predict import predict_image


def classify(image):
    """
    Predicts the class label and confidence for the input image.
    """
    try:
        label, confidence = predict_image(image)
        return label, f"{confidence:.1%}"
    except Exception as e:
        print("ERROR:", e)
        return "Error", "0%"


# Create modern Gradio interface using Blocks
with gr.Blocks(
    title="CIFAR-10 Image Classifier"
) as demo:
    
    # Header Section
    with gr.Group():
        gr.Markdown(
            """
            # 🎨 CIFAR-10 Image Classifier
            ### Powered by PyTorch CNN
            
            Upload an image to classify it into one of 10 CIFAR-10 categories.
            The model will predict the class and show confidence score.
            """
        )
    
    # Main Content
    with gr.Row():
        # Left Column - Input
        with gr.Column(scale=1):
            gr.Markdown("### 📸 Upload Image")
            image_input = gr.Image(
                type="pil",
                label="Select Image",
                scale=2
            )
            
            gr.Markdown("""
            **Supported Formats**: JPG, PNG, BMP, GIF
            
            **Best Results**:
            - Clear, well-lit images
            - Single object in frame
            - Similar to CIFAR-10 style images
            """)
        
        # Right Column - Output
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Prediction Results")
            
            with gr.Group():
                predicted_class = gr.Textbox(
                    label="🎯 Predicted Class",
                    interactive=False,
                    scale=1
                )
                
                confidence_text = gr.Textbox(
                    label="✓ Confidence",
                    interactive=False,
                    scale=1
                )
            
            gr.Markdown("""
            **Classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
            """)
    
    # Classify Button
    gr.Markdown("")
    classify_button = gr.Button(
        "🚀 Classify Image",
        variant="primary",
        size="lg",
        scale=2
    )
    
    # Model Info Section
    with gr.Accordion("📋 Model Information", open=False):
        gr.Markdown("""
        **Architecture**: SimpleCNN
        - 2 Convolutional Layers (32 → 64 filters)
        - ReLU Activation + MaxPooling
        - Fully Connected Classifier
        
        **Training**:
        - Dataset: CIFAR-10 (10 classes, 32×32 RGB images)
        - Optimizer: Adam (lr=0.001)
        - Epochs: 5
        - Batch Size: 64
        
        **Input Preprocessing**:
        - Resize to 32×32 pixels
        - Normalize (mean=0.5, std=0.5)
        - Convert to tensor
        """)
    
    # Footer
    gr.Markdown("---")
    gr.Markdown(
        """
        <div style='text-align: center; color: #666; font-size: 0.9em;'>
        💡 Tip: CIFAR-10 images are 32×32 pixels. Upload clear images for best results.
        </div>
        """
    )
    
    # Connect button to classification
    classify_button.click(
        fn=classify,
        inputs=[image_input],
        outputs=[predicted_class, confidence_text]
    )


if __name__ == "__main__":
    demo.launch(
        share=True,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
        )
    )