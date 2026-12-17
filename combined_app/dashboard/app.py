
import streamlit as st
import tensorflow as tf
import numpy as np
import sounddevice as sd

from PIL import Image
from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

IMAGE_MODEL = ROOT / "models" / "image" / "keras_model.h5"
IMAGE_LABELS = ROOT / "models" / "image" / "labels.txt"

AUDIO_MODEL = (
    ROOT
    / "models"
    / "audio_model"
    / "converted_tflite"
    / "soundclassifier_with_metadata.tflite"
)

AUDIO_SAMPLE_RATE = 44100

AUDIO_LABELS = [
    "Background Noise",
    "Clap",
    "Snap",
    "Whistle"
]


# ==========================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MultiModal AI",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Full page background */
.stApp {
    background: linear-gradient(
        135deg,
        #07111f 0%,
        #0b1b32 50%,
        #102a43 100%
    );
    color: #f1f5f9;
}

/* Main content area */
[data-testid="stMain"] {
    background: transparent;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #081525;
    border-right: 1px solid #164e63;
}

/* Headings and text */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp p,
.stApp label,
.stApp span,
.stApp [data-testid="stMetricLabel"] {
    color: #e2e8f0;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(15, 35, 60, 0.85);
    border: 1px solid #164e63;
    padding: 18px;
    border-radius: 14px;
}

/* General cards and containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #164e63;
}

/* Buttons */
.stButton button {
    background: linear-gradient(90deg, #0891b2, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

/* Button hover */
.stButton button:hover {
    background: linear-gradient(90deg, #0e7490, #1d4ed8);
    color: white;
    border: 1px solid #38bdf8;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
[data-testid="stFileUploader"] {
    background-color: #10243b;
    color: white;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #164e63;
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #164e63;
}

/* Links */
a {
    color: #38bdf8 !important;
}

</style>
""", unsafe_allow_html=True)



# ==========================================
# 4. SESSION STATE
# ==========================================

if "audio_history" not in st.session_state:
    st.session_state.audio_history = []

if "image_history" not in st.session_state:
    st.session_state.image_history = []

if "clap_count" not in st.session_state:
    st.session_state.clap_count = 0


# ==========================================
# 5. LOAD IMAGE MODEL
# ==========================================

@st.cache_resource

def load_image_model():
    global image_model, image_labels

    try:
        import tensorflow as tf

        class CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
            @classmethod
            def from_config(cls, config):
                config.pop("groups", None)
                return cls(**config)

        image_model = tf.keras.models.load_model(
            IMAGE_MODEL,
            compile=False,
            custom_objects={
                "DepthwiseConv2D": CompatibleDepthwiseConv2D
            }
        )

        with open(IMAGE_LABELS, "r", encoding="utf-8") as file:
            image_labels = [
                line.strip().split(" ", 1)[-1]
                for line in file if line.strip()
            ]

        return image_model, image_labels

    except Exception as e:
        st.error(f"Image model loading failed: {e}")
        return None, []



# ==========================================
# 6. LOAD AUDIO MODEL
# ==========================================

@st.cache_resource
def load_audio_model():

    if not AUDIO_MODEL.exists():
        raise FileNotFoundError(
            f"Audio model not found: {AUDIO_MODEL}"
        )

    interpreter = tf.lite.Interpreter(
        model_path=str(AUDIO_MODEL)
    )

    interpreter.allocate_tensors()

    return interpreter


# ==========================================
# 7. AUDIO PREDICTION FUNCTION
# ==========================================

def predict_audio(interpreter):

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_info = input_details[0]

    input_shape = input_info["shape"]
    input_length = int(input_shape[-1])

    st.info("🎙️ Recording audio for approximately 1 second...")

    recording = sd.rec(
        input_length,
        samplerate=AUDIO_SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    audio_data = recording.flatten()

    audio_data = audio_data.reshape(
        input_shape
    )

    # Handle quantized input if required
    input_dtype = input_info["dtype"]

    if np.issubdtype(input_dtype, np.integer):

        scale, zero_point = input_info["quantization"]

        if scale > 0:
            audio_data = (
                audio_data / scale + zero_point
            )

        audio_data = np.clip(
            audio_data,
            np.iinfo(input_dtype).min,
            np.iinfo(input_dtype).max
        ).astype(input_dtype)

    else:
        audio_data = audio_data.astype(input_dtype)

    interpreter.set_tensor(
        input_info["index"],
        audio_data
    )

    interpreter.invoke()

    output_info = output_details[0]

    prediction = interpreter.get_tensor(
        output_info["index"]
    )[0]

    # Handle quantized output if required
    if np.issubdtype(output_info["dtype"], np.integer):

        scale, zero_point = output_info["quantization"]

        if scale > 0:
            prediction = (
                prediction.astype(np.float32) - zero_point
            ) * scale

    return np.asarray(prediction).flatten()


# ==========================================
# 8. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🤖 MultiModal AI")

st.sidebar.caption("Intelligence Hub")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "🖼️ Image AI",
        "🎙️ Audio AI",
        "ℹ️ About"
    ]
)

st.sidebar.divider()

st.sidebar.caption("MultiModal AI System")
st.sidebar.caption("Image + Audio Intelligence")


# ==========================================
# 9. DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    st.title("Welcome to MultiModal AI 👋")

    st.write(
        "An intelligent platform combining "
        "Image Classification and Audio Classification."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "AI Modules",
            "2",
            "Image + Audio"
        )

    with col2:
        st.metric(
            "Image Classes",
            "4",
            "Fruit Classification"
        )

    with col3:
        st.metric(
            "Audio Classes",
            "4",
            "Sound Classification"
        )

    st.divider()

    st.subheader("Explore AI Modules")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🖼️ Image Intelligence")

        st.write(
            "Upload a fruit image and let the trained "
            "AI model identify its category."
        )

        st.write(
            "Apple | Banana | Orange | No-Fruit Background"
        )

    with col2:

        st.markdown("### 🎙️ Audio Intelligence")

        st.write(
            "Record a sound and let the AI model "
            "recognize the audio category."
        )

        st.write(
            "Background Noise | Clap | Snap | Whistle"
        )

    st.divider()

    st.subheader("Platform Information")

    st.write("**Framework:** Streamlit")
    st.write("**Programming Language:** Python")
    st.write("**Deep Learning:** TensorFlow / Keras")
    st.write("**Audio Processing:** TensorFlow Lite")


# ==========================================
# 10. IMAGE AI PAGE
# ==========================================

elif page == "🖼️ Image AI":

    st.title("🖼️ Image Intelligence")

    st.write(
        "Upload an image to identify the fruit using AI."
    )

    st.divider()

    st.markdown("### Upload Your Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.success("Image uploaded successfully!")

            left, right = st.columns(2)

            with left:

                st.image(
                    image,
                    caption="Uploaded Image",
                    use_container_width=True
                )

            with right:

                st.markdown("### 📋 Image Details")

                st.write(
                    "**File Name:**",
                    uploaded_file.name
                )

                st.write(
                    "**File Type:**",
                    uploaded_file.type
                )

                st.write(
                    "**File Size:**",
                    f"{uploaded_file.size / 1024:.2f} KB"
                )

            st.divider()

            if st.button(
                "🔍 Analyze Image",
                use_container_width=True
            ):

                with st.spinner("Loading image model..."):

                    model, labels = load_image_model()

                input_shape = model.input_shape

                input_height = int(input_shape[1])
                input_width = int(input_shape[2])

                resized_image = image.resize(
                    (input_width, input_height)
                )

                image_array = np.asarray(
                    resized_image,
                    dtype=np.float32
                )

                # Teachable Machine normalization
                image_array = (
                    image_array / 127.5
                ) - 1

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                with st.spinner("AI is analyzing the image..."):

                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )

                scores = np.asarray(
                    predictions
                ).flatten()

                predicted_index = int(
                    np.argmax(scores)
                )

                predicted_label = labels[
                    predicted_index
                ]

                confidence = float(
                    scores[predicted_index]
                ) * 100

                st.success("Image prediction completed!")

                st.divider()

                st.subheader("🎯 Prediction Result")

                st.markdown(
                    f"## {predicted_label}"
                )

                st.metric(
                    "Confidence Score",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    float(
                        np.clip(
                            confidence / 100,
                            0,
                            1
                        )
                    )
                )

                st.subheader("📊 All Class Predictions")

                for index, label in enumerate(labels):

                    score = float(
                        scores[index]
                    ) * 100

                    st.write(
                        f"**{label}: {score:.2f}%**"
                    )

                    st.progress(
                        float(
                            np.clip(
                                score / 100,
                                0,
                                1
                            )
                        )
                    )

                st.session_state.image_history.append({
                    "Image": uploaded_file.name,
                    "Prediction": predicted_label,
                    "Confidence": f"{confidence:.2f}%"
                })

        except Exception as e:

            st.error(
                f"Image Prediction Error: {e}"
            )

    else:

        st.info(
            "👆 Upload an image to begin classification."
        )

    if st.session_state.image_history:

        st.divider()

        st.subheader("📜 Image Prediction History")

        st.dataframe(
            st.session_state.image_history,
            use_container_width=True
        )


# ==========================================
# 11. AUDIO AI PAGE
# ==========================================

elif page == "🎙️ Audio AI":

    st.title("🎙️ Audio Intelligence")

    st.write(
        "Record a sound and let AI recognize it."
    )

    st.divider()

    st.subheader("Audio Classification")

    st.write("**Available Classes:**")

    col1, col2 = st.columns(2)

    with col1:
        st.write("👏 Clap")
        st.write("🤏 Snap")

    with col2:
        st.write("🎵 Whistle")
        st.write("🔊 Background Noise")

    st.divider()

    if st.button(
        "🎙️ Record & Predict",
        use_container_width=True
    ):

        try:

            with st.spinner("Loading audio model..."):

                interpreter = load_audio_model()

            with st.spinner("Recording and analyzing audio..."):

                scores = predict_audio(
                    interpreter
                )

            predicted_index = int(
                np.argmax(scores)
            )

            predicted_label = AUDIO_LABELS[
                predicted_index
            ]

            confidence = float(
                scores[predicted_index]
            ) * 100

            if predicted_index >= len(AUDIO_LABELS):
                raise ValueError("Unknown audio class.")

            if predicted_label == "Clap":
                st.session_state.clap_count += 1

            st.success("Audio prediction completed!")

            st.divider()

            st.subheader("🎯 Audio Prediction")

            st.markdown(
                f"## {predicted_label}"
            )

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

            st.progress(
                float(
                    np.clip(
                        confidence / 100,
                        0,
                        1
                    )
                )
            )

            st.subheader("📊 Class Probabilities")

            for index, label in enumerate(AUDIO_LABELS):

                if index < len(scores):

                    score = float(
                        scores[index]
                    ) * 100

                    st.write(
                        f"**{label}: {score:.2f}%**"
                    )

                    st.progress(
                        float(
                            np.clip(
                                score / 100,
                                0,
                                1
                            )
                        )
                    )

            st.session_state.audio_history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Prediction": predicted_label,
                "Confidence": f"{confidence:.2f}%"
            })

        except Exception as e:

            st.error(
                f"Audio Prediction Error: {e}"
            )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "👏 Clap Count",
            st.session_state.clap_count
        )

    with col2:

        if st.button("Reset Clap Count"):

            st.session_state.clap_count = 0

            st.rerun()

    if st.session_state.audio_history:

        st.divider()

        st.subheader("📜 Audio Prediction History")

        st.dataframe(
            st.session_state.audio_history,
            use_container_width=True
        )


# ==========================================
# 12. ABOUT PAGE
# ==========================================

elif page == "ℹ️ About":

    st.title("ℹ️ About MultiModal AI")

    st.write(
        "MultiModal AI is a Python-based application "
        "that combines image and audio classification "
        "in one interactive dashboard."
    )

    st.divider()

    st.subheader("Technologies Used")

    st.write("🐍 Python")
    st.write("🧠 TensorFlow")
    st.write("📦 TensorFlow Lite")
    st.write("🖼️ Pillow")
    st.write("📷 NumPy")
    st.write("🎙️ SoundDevice")
    st.write("📊 Streamlit")

    st.divider()

    st.caption(
        "MultiModal AI System | Image and Audio Intelligence"
    )
