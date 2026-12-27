
import numpy as np
import tensorflow as tf

from utils.config import MODEL_CONFIGS


def preprocess_image(image, model_name, model):

    image = image.convert("RGB")

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        raise ValueError(
            "Multi-input models are not supported."
        )

    height = input_shape[1] or 224
    width = input_shape[2] or 224

    image = image.resize((width, height))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    preprocessing = MODEL_CONFIGS[
        model_name
    ]["preprocessing"]

    if preprocessing == "rescale":

        image_array = image_array / 255.0

    elif preprocessing == "mobilenet":

        image_array = (
            tf.keras.applications.mobilenet_v2
            .preprocess_input(image_array)
        )

    elif preprocessing == "none":

        pass

    else:

        raise ValueError(
            f"Unknown preprocessing: {preprocessing}"
        )

    return image_array
