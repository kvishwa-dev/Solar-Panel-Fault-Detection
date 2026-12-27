
import tensorflow as tf

from utils.config import MODEL_CONFIGS


def inspect_layers(model, prefix=""):

    for layer in model.layers:

        layer_path = f"{prefix}{layer.name}"

        output_shape = getattr(
            layer,
            "output_shape",
            None
        )

        try:
            output_shape = tuple(layer.output.shape)
        except Exception:
            pass

        print(
            f"{layer_path:<65} "
            f"{layer.__class__.__name__:<25} "
            f"{output_shape}"
        )

        # Inspect nested Keras models
        if isinstance(layer, tf.keras.Model):

            inspect_layers(
                layer,
                prefix=layer_path + "/"
            )


for model_name, config in MODEL_CONFIGS.items():

    print("\n" + "=" * 100)
    print(f"MODEL: {model_name}")
    print("=" * 100)

    model = tf.keras.models.load_model(
        str(config["path"]),
        compile=False
    )

    print("Input:", model.input_shape)
    print("Output:", model.output_shape)

    print("\nALL MODEL LAYERS:\n")

    inspect_layers(model)
