import json
import os
import inspect
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ---------------------------------------------------
# Page config (must be first)
# ---------------------------------------------------
st.set_page_config(
    page_title="TB Detection • Multi-Model",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------
# Professional styling + FIX header clipping + FIX label truncation
# ---------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 1.6rem !important;
        max-width: 1200px;
    }

    .title {
        font-size: 2.05rem;
        font-weight: 850;
        line-height: 1.25;
        margin: 0.2rem 0 0.25rem 0;
        padding-top: 0.3rem;
    }

    .subtitle { color: #B0B0B0; margin-top: 0rem; font-size: 1.0rem; }

    .card {
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 18px;
        background: rgba(255,255,255,0.03);
    }

    .metric {
        border-radius: 14px;
        padding: 14px 16px;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.10);
        min-height: 92px;
    }

    .metric-title {
        font-size: 0.90rem;
        color: #BDBDBD;
        margin-bottom: 6px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .pred-label {
        font-size: 2.0rem;
        font-weight: 850;
        line-height: 1.15;
        word-break: break-word;
        overflow-wrap: anywhere;
    }

    .big-number {
        font-size: 2.0rem;
        font-weight: 850;
        line-height: 1.15;
    }

    .small { font-size: 0.90rem; color: #BDBDBD; }
    .tiny { font-size: 0.82rem; color: #AFAFAF; }
    .hr { height: 1px; background: rgba(255,255,255,0.12); margin: 14px 0; }

    section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem !important; }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# Robust paths (Streamlit Cloud safe)
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def p(*parts: str) -> str:
    return os.path.join(BASE_DIR, *parts)

# ---------------------------------------------------
# Streamlit image compatibility (old/new versions)
# ---------------------------------------------------
def st_image_auto(img, caption=None):
    params = inspect.signature(st.image).parameters
    if "use_container_width" in params:
        st.image(img, caption=caption, use_container_width=True)
    else:
        st.image(img, caption=caption, use_column_width=True)

# ---------------------------------------------------
# Fixed class names (your confirmed order)
# 0 -> Normal, 1 -> Tuberculosis
# ---------------------------------------------------
CLASS_NAMES = ["Normal", "Tuberculosis"]

# ---------------------------------------------------
# Model registry (filenames must match your saved models)
# ---------------------------------------------------
MODEL_REGISTRY = {
    "ResNet50 (Best)": {
        "path": p("tb_resnet50.keras"),
        "desc": "Highest accuracy in your experiments (recommended)."
    },
    "VGG16": {
        "path": p("tb_vgg16.keras"),
        "desc": "Strong baseline transfer-learning backbone."
    },
    "Custom CNN": {
        "path": p("tb_custom_cnn.keras"),
        "desc": "Your designed CNN architecture (research baseline)."
    }
}

# ---------------------------------------------------
# Load metadata (shared settings)
# If tb_metadata.json exists, use it. Else fall back.
# ---------------------------------------------------
@st.cache_data
def load_metadata():
    meta = {
        "IMAGE_SIZE": 224,
        "CHANNELS": 3,
        "threshold": 0.5
    }
    try:
        with open(p("tb_metadata.json"), "r", encoding="utf-8") as f:
            loaded = json.load(f)
        meta["IMAGE_SIZE"] = int(loaded.get("IMAGE_SIZE", meta["IMAGE_SIZE"]))
        meta["CHANNELS"] = int(loaded.get("CHANNELS", meta["CHANNELS"]))
        meta["threshold"] = float(loaded.get("threshold", meta["threshold"]))
    except Exception:
        pass
    return meta

# ---------------------------------------------------
# Cached model loader (prevents lag)
# ---------------------------------------------------
@st.cache_resource
def load_model_from_path(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at: {path}")
    return tf.keras.models.load_model(path)

def preprocess_for_display(pil_img, image_size):
    return pil_img.convert("RGB").resize((image_size, image_size))

def predict_binary(model, pil_img, image_size=224, threshold=0.5):
    """
    For sigmoid binary models:
    output: Dense(1, sigmoid)

    IMPORTANT:
    Assumes each saved model already includes its own preprocessing layer
    (e.g., preprocess_input Lambda for ResNet/VGG), so we feed raw resized RGB.
    """
    pil_img = pil_img.convert("RGB").resize((image_size, image_size))

    x = np.array(pil_img, dtype=np.uint8)
    x = np.expand_dims(x, axis=0)

    prob = float(model.predict(x, verbose=0).ravel()[0])
    pred = 1 if prob >= threshold else 0
    label = CLASS_NAMES[pred]
    return prob, pred, label

# ---------------------------------------------------
# Header
# ---------------------------------------------------
st.markdown("<div class='title'>Tuberculosis Detection from Chest X-ray</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Upload a chest X-ray image and choose the model to predict Normal vs Tuberculosis.</div>",
    unsafe_allow_html=True
)

meta = load_metadata()
IMAGE_SIZE = meta["IMAGE_SIZE"]
default_threshold = meta["threshold"]

# ---------------------------------------------------
# Sidebar controls
# ---------------------------------------------------
with st.sidebar:
    st.markdown("### Model & Settings")
    st.markdown("<div class='small'>Select a model and configure inference parameters.</div>", unsafe_allow_html=True)
    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    model_choice = st.selectbox("Choose Model", list(MODEL_REGISTRY.keys()), index=0)
    st.markdown(f"<div class='tiny'>{MODEL_REGISTRY[model_choice]['desc']}</div>", unsafe_allow_html=True)

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    threshold = st.slider(
        "Decision Threshold",
        0.05, 0.95, float(default_threshold), 0.01,
        help="Higher threshold = fewer TB positives. Lower threshold = more sensitive to TB."
    )

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    st.markdown("### Class Mapping")
    st.write(f"**0 → {CLASS_NAMES[0]}**")
    st.write(f"**1 → {CLASS_NAMES[1]}**")

    st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

    st.markdown("### Professional Notes")
    st.write("- Educational/research demonstration.")
    st.write("- Not a clinical diagnosis tool.")
    st.write("- Results may vary due to dataset/domain shift.")

# ---------------------------------------------------
# Main layout
# ---------------------------------------------------
left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### Upload X-ray Image")

    uploaded = st.file_uploader(
        "Choose an image file (PNG/JPG)",
        type=["png", "jpg", "jpeg"]
    )

    st.markdown("<div class='small'>Tip: Clear, frontal chest X-rays typically produce more reliable outputs.</div>", unsafe_allow_html=True)

    predict_clicked = st.button("Predict", type="primary", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### Selected Model Summary")
    st.write("**Model:**", model_choice)
    st.write("**Input size:**", f"{IMAGE_SIZE} × {IMAGE_SIZE}")
    st.write("**Output:** Binary (sigmoid)")
    st.write("**Threshold:**", f"{threshold:.2f}")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------
# Prediction result area
# ---------------------------------------------------
with right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### Prediction Result")

    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    if uploaded is None:
        st.info("Upload an image, then click Predict.")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        if predict_clicked:
            model_path = MODEL_REGISTRY[model_choice]["path"]

            try:
                model = load_model_from_path(model_path)
            except Exception as e:
                st.error("Failed to load the selected model file.")
                st.code(f"Model path: {model_path}\n\nError:\n{str(e)}")
                st.markdown("</div>", unsafe_allow_html=True)
                st.stop()

            try:
                pil_img = Image.open(uploaded)
                prob, pred, label = predict_binary(model, pil_img, IMAGE_SIZE, threshold)

                st.session_state.last_result = {
                    "model_choice": model_choice,
                    "threshold": float(threshold),
                    "prob": float(prob),
                    "pred": int(pred),
                    "label": label,
                    "image": pil_img.copy()
                }
            except Exception as e:
                st.error("Could not process this image.")
                st.code(str(e))
                st.markdown("</div>", unsafe_allow_html=True)
                st.stop()

        if st.session_state.last_result is None:
            st.info("Click Predict to generate the result.")
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            res = st.session_state.last_result
            pil_img = res["image"]

            c1, c2 = st.columns([1, 1], gap="medium")
            with c1:
                st.markdown("**Original image**")
                st_image_auto(pil_img)
            with c2:
                st.markdown("**Resized for model**")
                st_image_auto(preprocess_for_display(pil_img, IMAGE_SIZE))

            st.markdown("<div class='hr'></div>", unsafe_allow_html=True)

            label = res["label"]
            prob = res["prob"]
            thr = res["threshold"]

            m1, m2, m3 = st.columns(3, gap="medium")

            with m1:
                st.markdown(
                    f"""
                    <div class="metric">
                        <div class="metric-title">Predicted Class</div>
                        <div class="pred-label">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with m2:
                st.markdown(
                    f"""
                    <div class="metric">
                        <div class="metric-title">Tuberculosis Probability</div>
                        <div class="big-number">{prob*100:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with m3:
                st.markdown(
                    f"""
                    <div class="metric">
                        <div class="metric-title">Decision Threshold</div>
                        <div class="big-number">{thr:.2f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("")

            if prob >= thr:
                st.warning(
                    "Prediction is **Tuberculosis** based on the selected threshold. "
                    "For real-world use, confirm with clinical evaluation."
                )
            else:
                st.success("Prediction is **Normal** based on the selected threshold.")

            st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------
# Footer
# ---------------------------------------------------
st.markdown("")
st.markdown(
    "<div class='small'>TB Detection Demo • Multi-Model Streamlit App • Classes: Normal vs Tuberculosis</div>",
    unsafe_allow_html=True
)
