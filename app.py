
import streamlit as st
import pandas as pd

from PIL import Image, UnidentifiedImageError
from datetime import datetime

from utils.config import MODEL_CONFIGS

from utils.model_loader import (
    load_model,
    load_class_names
)

from utils.preprocessing import (
    preprocess_image
)

from utils.prediction import (
    predict_image
)

from utils.gradcam import (
    explain_prediction
)

import io

def _image_to_bytes(image):
    """Convert PIL Image into PNG bytes."""

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="SolarGuard AI",
    page_icon="☀️",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
}

.hero {
    padding: 25px;
    background: linear-gradient(
        120deg,
        #102E4A,
        #1677C8
    );
    border-radius: 15px;
    color: white;
}

.hero h1 {
    color: white;
}

.hero p {
    color: #DCEBFA;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "results" not in st.session_state:
    st.session_state.results = None


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("☀️ SolarGuard AI")

    st.caption("Solar Panel Fault Detection")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Fault Detection",
            "Model Comparison",
            "Prediction History",
            "About"
        ]
    )

    st.divider()

    st.caption("Deep Learning Research Project")


# ==========================================
# HOME
# ==========================================

if page == "Home":

    st.markdown("""
    <div class="hero">

        <h1>Solar Panel Fault Detection</h1>

        <p>
        Deep learning based solar panel
        inspection and fault classification.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.header("System Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Models", "3")
    col2.metric("Fault Classes", "6")
    col3.metric("Explainable AI", "Grad-CAM")

    st.divider()

    st.subheader("Available Models")

    cols = st.columns(3)

    for col, model_name in zip(
        cols,
        MODEL_CONFIGS.keys()
    ):

        with col:

            st.info(model_name)


# ==========================================
# FAULT DETECTION
# ==========================================

elif page == "Fault Detection":

    st.title("🔍 Fault Detection")

    st.write(
        "Upload an image to detect the solar panel condition."
    )

    try:

        class_names = load_class_names()

    except Exception as error:

        st.error(str(error))
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload solar panel image",
        type=["jpg", "jpeg", "png"],
        key="fault_image"
    )

    if uploaded_file:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

        except UnidentifiedImageError:

            st.error("Invalid image.")
            st.stop()

        st.image(
            image,
            caption="Uploaded Image",
            width=450
        )

        selected_model = st.selectbox(
            "Select Model",
            list(MODEL_CONFIGS.keys())
        )

        run_analysis = st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True
        )

        if run_analysis:

            try:

                with st.spinner(
                    "Analyzing image..."
                ):

                    model = load_model(
                        selected_model
                    )

                    result = predict_image(
                        image,
                        selected_model,
                        model,
                        class_names
                    )

                    processed_image = preprocess_image(
                        image,
                        selected_model,
                        model
                    )

                    explanation = explain_prediction(
                        original_image=image,
                        processed_image=processed_image,
                        model=model,
                        class_index=result[
                            "predicted_index"
                        ],
                        model_name=selected_model
                    )

                    st.session_state.results = {
                        "image": image.copy(),
                        "model": selected_model,
                        "prediction": result,
                        "explanation": explanation
                    }

                    st.session_state.history.append({
                        "Timestamp": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Model": selected_model,
                        "Prediction": result[
                            "predicted_class"
                        ],
                        "Confidence": round(
                            result["confidence"] * 100,
                            2
                        )
                    })

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )

        # Display saved result
        result_data = st.session_state.results

        if (
            result_data is not None
            and result_data["model"] == selected_model
            and result_data["image"].tobytes() == image.tobytes()
        ):

            result = result_data["prediction"]

            st.divider()

            st.header("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                st.success(
                    f"Predicted Class: "
                    f"{result['predicted_class']}"
                )

            with col2:

                st.metric(
                    "Confidence",
                    f"{result['confidence'] * 100:.2f}%"
                )

            st.subheader("Class Probabilities")

            probability_df = pd.DataFrame({
                "Class": class_names,
                "Probability (%)": (
                    result["probabilities"] * 100
                )
            })

            st.bar_chart(
                probability_df.set_index("Class")
            )

            st.divider()

            st.header("Grad-CAM Visualization")

            st.write(
                "Visualize the image regions influencing "
                "the model's selected prediction."
            )

            explanation = result_data["explanation"]

            col1, col2, col3 = st.columns(3)

            with col1:

                st.image(
                    result_data["image"],
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    explanation["colored_heatmap"],
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )

            with col3:

                st.image(
                    explanation["overlay"],
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )

            st.download_button(
                label="Download Grad-CAM Image",
                data=_image_to_bytes(
                    explanation["overlay"]
                ),
                file_name="gradcam_result.png",
                mime="image/png"
            )


# ==========================================
# MODEL COMPARISON
# ==========================================

elif page == "Model Comparison":

    st.title("📊 Model Comparison")

    st.write(
        "Run all trained models on the same uploaded image."
    )

    try:

        class_names = load_class_names()

    except Exception as error:

        st.error(str(error))
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload image for comparison",
        type=["jpg", "jpeg", "png"],
        key="comparison_image"
    )

    if uploaded_file:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            width=400
        )

        if st.button(
            "Compare All Models",
            type="primary"
        ):

            comparison_results = []

            for model_name in MODEL_CONFIGS:

                try:

                    with st.spinner(
                        f"Running {model_name}..."
                    ):

                        model = load_model(
                            model_name
                        )

                        result = predict_image(
                            image,
                            model_name,
                            model,
                            class_names
                        )

                        comparison_results.append({
                            "Model": model_name,
                            "Prediction": result[
                                "predicted_class"
                            ],
                            "Confidence (%)": round(
                                result["confidence"] * 100,
                                2
                            )
                        })

                except Exception as error:

                    st.error(
                        f"{model_name}: {error}"
                    )

            if comparison_results:

                df = pd.DataFrame(
                    comparison_results
                )

                st.subheader("Comparison Results")

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    df.set_index("Model")[
                        "Confidence (%)"
                    ]
                )

                st.download_button(
                    "Download Comparison",
                    df.to_csv(index=False),
                    file_name="model_comparison.csv",
                    mime="text/csv"
                )


# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("Prediction History")

    if st.session_state.history:

        df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download History",
            df.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info("No prediction history available.")


# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.title("About SolarGuard AI")

    st.markdown("""
    ### Project Objective

    Develop an intelligent solar panel fault
    detection system using deep learning.

    ### Architectures

    - Custom CNN
    - MobileNetV2
    - EfficientNetB0

    ### Explainable AI

    Grad-CAM is used to visualize the image
    regions contributing to the predicted class.

    ### Technologies

    - Python
    - TensorFlow
    - Keras
    - Streamlit
    - NumPy
    - Matplotlib
    """)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "SolarGuard AI | Deep Learning Based "
    "Solar Panel Fault Detection"
)
