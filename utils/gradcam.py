import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

from utils.config import (
    MODEL_CONFIGS,
    GRADCAM_ALPHA,
    GRADCAM_COLORMAP
)


def build_gradcam_model(model, model_name):
    """
    Rebuild a connected forward graph using the trained model's
    existing layers and weights.

    This assumes the inspected top-level model architecture is sequential.
    """

    target_layer_name = MODEL_CONFIGS[model_name]["target_layer"]

    # Create a fresh input tensor with the same input dimensions.
    input_shape = tuple(model.input_shape[1:])
    inputs = tf.keras.Input(shape=input_shape)

    x = inputs
    feature_maps = None

    # Replay the original model's top-level layers.
    for layer in model.layers:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        x = layer(x, training=False)

        if layer.name == target_layer_name:
            feature_maps = x

    if feature_maps is None:
        available_layers = [layer.name for layer in model.layers]

        raise ValueError(
            f"Target layer '{target_layer_name}' was not found. "
            f"Available top-level layers: {available_layers}"
        )

    if len(feature_maps.shape) != 4:
        raise ValueError(
            f"Target layer must produce a 4D feature map. "
            f"Received shape: {feature_maps.shape}"
        )

    # Both outputs are now connected to the same fresh input.
    grad_model = tf.keras.Model(
        inputs=inputs,
        outputs=[feature_maps, x],
        name=f"{model_name.replace(' ', '_')}_gradcam"
    )

    return grad_model


def generate_gradcam(model, processed_image, class_index, model_name):
    """
    Generate a Grad-CAM heatmap for a selected class.
    """

    grad_model = build_gradcam_model(model, model_name)

    input_tensor = tf.convert_to_tensor(
        processed_image,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        feature_maps, predictions = grad_model(
            input_tensor,
            training=False
        )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, feature_maps)

    if gradients is None:
        raise RuntimeError(
            f"Gradients are None for {model_name}. "
            "Check the selected target layer."
        )

    # Average gradients spatially.
    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Select the first image in the batch.
    feature_maps = feature_maps[0]
    weights = weights[0]

    # Weighted combination of feature maps.
    heatmap = tf.reduce_sum(
        feature_maps * weights,
        axis=-1
    )

    # ReLU and normalization.
    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    heatmap = heatmap.numpy()

    if not np.all(np.isfinite(heatmap)):
        raise ValueError("Grad-CAM generated invalid heatmap values.")

    return heatmap


def create_gradcam_overlay(original_image, heatmap):
    """
    Create grayscale heatmap, colored heatmap and overlay.
    """

    original_image = original_image.convert("RGB")

    width, height = original_image.size

    heatmap_image = Image.fromarray(
        np.uint8(np.clip(heatmap, 0, 1) * 255)
    )

    heatmap_image = heatmap_image.resize(
        (width, height),
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.asarray(heatmap_image) / 255.0

    colormap = plt.get_cmap(GRADCAM_COLORMAP)

    colored_heatmap_array = colormap(
        heatmap_array
    )[:, :, :3]

    colored_heatmap_array = np.uint8(
        colored_heatmap_array * 255
    )

    colored_heatmap = Image.fromarray(
        colored_heatmap_array
    )

    overlay = Image.blend(
        original_image,
        colored_heatmap,
        GRADCAM_ALPHA
    )

    return {
        "heatmap": heatmap_image,
        "colored_heatmap": colored_heatmap,
        "overlay": overlay
    }


def explain_prediction(
    original_image,
    processed_image,
    model,
    class_index,
    model_name
):
    """
    Complete Grad-CAM explanation pipeline.
    """

    heatmap = generate_gradcam(
        model=model,
        processed_image=processed_image,
        class_index=class_index,
        model_name=model_name
    )

    return create_gradcam_overlay(
        original_image=original_image,
        heatmap=heatmap
    )