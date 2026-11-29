import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms as T

# ------------------------------------------------------------------ config
HERE = Path(__file__).parent
WEIGHTS_PATH = HERE / "output/resnet50_pneumonia_best.pth"
METRICS_PATH = HERE / "metrics.json"          # optional: provides the tuned threshold
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
CACHE_SIZE, IMG_SIZE = 256, 224               # must match the training notebook
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

st.set_page_config(page_title="Chest X-Ray Pneumonia Classifier", page_icon="🫁", layout="centered")


# ------------------------------------------------------------------ model
@st.cache_resource
def load_model():
    model = torchvision.models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 1))
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_data
def load_threshold():
    if METRICS_PATH.exists():
        return float(json.loads(METRICS_PATH.read_text()).get("threshold", 0.5))
    return 0.5


# Same preprocessing as the training notebook (evaluation path, no augmentation)
eval_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def preprocess(img: Image.Image):
    gray = img.convert("L").resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR)   # the notebook's cache step
    return eval_tf(gray).unsqueeze(0), gray


def predict(model, x):
    with torch.no_grad():
        return torch.sigmoid(model(x).squeeze()).item()


def grad_cam(model, x):
    # Heatmap of the regions that pushed the model toward PNEUMONIA
    store = {}
    layer = model.layer4[-1]

    def fwd_hook(module, inp, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = layer.register_forward_hook(fwd_hook)
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        model.zero_grad()
        model(x).squeeze().backward()
    handle.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * store["a"]).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy()


def overlay(gray_img: Image.Image, cam: np.ndarray):
    import matplotlib.cm as cm
    base = np.asarray(gray_img.resize((IMG_SIZE, IMG_SIZE)).convert("RGB"), dtype=np.float32) / 255.0
    heat = cm.jet(cam)[..., :3].astype(np.float32)
    return (0.55 * base + 0.45 * heat).clip(0, 1)


# ------------------------------------------------------------------ UI
st.title("🫁 Chest X-Ray Pneumonia Classifier")
st.caption("ResNet50 fine-tuned on the Kaggle *Chest X-Ray Images (Pneumonia)* dataset (pediatric, ages 1-5).")
st.warning("Educational demo only. This is **not** a medical device and must not be used for diagnosis.")

if not WEIGHTS_PATH.exists():
    st.error(f"Model weights not found. Put `{WEIGHTS_PATH.name}` in the same folder as `app.py`.")
    st.stop()

model = load_model()
default_thr = load_threshold()

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.05, 0.95, float(round(default_thr, 2)), 0.01,
                          help="Probability above which an image is labelled PNEUMONIA. "
                               "Default is the value tuned on the validation set.")
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=True)
    st.markdown("---")
    st.markdown("**Tip:** use a frontal chest X-ray (JPEG/PNG). Photos of screens or non-X-ray images will give meaningless results.")

uploaded = st.file_uploader("Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        img = Image.open(uploaded)
        img.load()
    except Exception:
        st.error("Could not read that file as an image.")
        st.stop()

    x, gray = preprocess(img)
    p_pneu = predict(model, x)
    pred = int(p_pneu >= threshold)
    confidence = p_pneu if pred == 1 else 1 - p_pneu

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded image")
        st.image(img.convert("L"), use_container_width=True)
    with col2:
        st.subheader("Prediction")
        if pred == 1:
            st.error(f"## {CLASS_NAMES[pred]}")
        else:
            st.success(f"## {CLASS_NAMES[pred]}")
        st.metric("Confidence in this prediction", f"{confidence:.1%}")
        st.write("Probability of pneumonia")
        st.progress(float(p_pneu), text=f"{p_pneu:.1%}  (threshold {threshold:.2f})")
        st.write("Probability of normal")
        st.progress(float(1 - p_pneu), text=f"{1 - p_pneu:.1%}")

    if show_cam:
        st.subheader("Grad-CAM: regions that influenced the pneumonia score")
        cam = grad_cam(model, x)
        c1, c2 = st.columns(2)
        c1.image(gray.resize((IMG_SIZE, IMG_SIZE)), caption="Preprocessed input", use_container_width=True)
        c2.image(overlay(gray, cam), caption="Grad-CAM (red = strongest influence)", use_container_width=True)
        st.caption("A sanity check only: heat on the lungs is reassuring, heat on borders or text markers is a red flag.")
else:
    st.info("Upload an image to get a prediction.")
