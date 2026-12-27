
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Directories
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

# Class names
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

# Image configuration
IMG_SIZE = 224

# Grad-CAM configuration
GRADCAM_ALPHA = 0.40
GRADCAM_COLORMAP = "jet"

# Model configuration
MODEL_CONFIGS = {
    "Baseline CNN": {
        "path": MODEL_DIR / "baseline_cnn_final.keras",
        "preprocessing": "rescale",
        "target_layer": "conv2d_3"
    },

    "MobileNetV2": {
        "path": MODEL_DIR / "mobilenetv2_final.keras",
        "preprocessing": "mobilenet",
        "target_layer": "mobilenetv2_1.00_224"
    },

    "EfficientNetB0": {
        "path": MODEL_DIR / "efficientnetb0_final.keras",
        "preprocessing": "none",
        "target_layer": "efficientnetb0"
    }
}

# Create directories
RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)
