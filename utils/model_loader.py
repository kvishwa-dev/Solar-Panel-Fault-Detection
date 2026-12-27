
import streamlit as st
import tensorflow as tf

from utils.config import MODEL_CONFIGS


@st.cache_resource(show_spinner="Loading deep learning model...")
def load_model(model_name):

    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    model_path = MODEL_CONFIGS[model_name]["path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = tf.keras.models.load_model(
        str(model_path),
        compile=False
    )

    return model


@st.cache_data
def load_class_names():

    import json

    from utils.config import CLASS_NAMES_PATH

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            "Class names file not found."
        )

    with open(CLASS_NAMES_PATH, "r") as file:
        class_names = json.load(file)

    return class_names
