
import numpy as np

from utils.preprocessing import preprocess_image


def predict_image(
    image,
    model_name,
    model,
    class_names
):

    processed_image = preprocess_image(
        image,
        model_name,
        model
    )

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    probabilities = np.asarray(
        predictions[0],
        dtype=np.float32
    )

    if probabilities.ndim != 1:
        raise ValueError(
            "Expected a single classification output."
        )

    if len(probabilities) != len(class_names):
        raise ValueError(
            "Model output and class names do not match."
        )

    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or not np.isclose(
            probabilities.sum(),
            1.0,
            atol=0.02
        )
    ):
        raise ValueError(
            "Expected softmax probability outputs. "
            "Check the model's final activation."
        )

    predicted_index = int(
        np.argmax(probabilities)
    )

    return {
        "predicted_class": class_names[predicted_index],
        "predicted_index": predicted_index,
        "confidence": float(
            probabilities[predicted_index]
        ),
        "probabilities": probabilities
    }
