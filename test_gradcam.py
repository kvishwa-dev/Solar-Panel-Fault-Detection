
import numpy as np
import tensorflow as tf

from PIL import Image

from utils.config import MODEL_CONFIGS
from utils.model_loader import load_model, load_class_names
from utils.preprocessing import preprocess_image
from utils.prediction import predict_image
from utils.gradcam import (
    build_gradcam_model,
    explain_prediction
)

IMAGE_PATH = "test_image.jpg"

image = Image.open(IMAGE_PATH).convert("RGB")

class_names = load_class_names()

for model_name in MODEL_CONFIGS:

    print("\n", "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    try:

        model = load_model(model_name)

        # Test intermediate graph
        grad_model = build_gradcam_model(
            model,
            model_name
        )

        print("Grad-CAM graph created successfully.")

        processed_image = preprocess_image(
            image,
            model_name,
            model
        )

        result = predict_image(
            image,
            model_name,
            model,
            class_names
        )

        explanation = explain_prediction(
            image,
            processed_image,
            model,
            result["predicted_index"],
            model_name
        )

        print("Prediction:", result["predicted_class"])
        print("Confidence:", result["confidence"])
        print("Heatmap shape:", explanation["heatmap"].size)

        explanation["overlay"].save(
            f"gradcam_{model_name.replace(' ', '_')}.png"
        )

        print("SUCCESS")

    except Exception as error:

        print("FAILED:", repr(error))
