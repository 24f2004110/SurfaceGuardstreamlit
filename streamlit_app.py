import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {"defect_a": (255, 0, 0), "defect_b": (0, 200, 0),
          "defect_c": (0, 120, 255), "defect_d": (255, 200, 0)}

# >>> REPLACE with the values from your notebook ("Best class-specific settings")
SETTINGS = {
    "defect_a": dict(tau=0.5, area=100, gate=0.15),
    "defect_b": dict(tau=0.5, area=0, gate=0.35),
    "defect_c": dict(tau=0.5, area=200, gate=0.15),
    "defect_d": dict(tau=0.3, area=100, gate=0.1),
}



# (arch, encoder, checkpoint file, ensemble weight)
MODEL_SPECS = [
    ("Unet", "tu-efficientnet_b3", "m6_effb3.pt", 0.70),
    ("FPN", "resnet34", "m7_fpn34.pt", 0.30),
]


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    models = []
    for arch, enc, ckpt, w in MODEL_SPECS:
        m = smp.create_model(
            arch, encoder_name=enc, encoder_weights=None, in_channels=1,
            classes=len(CLASSES), activation=None,
            aux_params=dict(pooling="avg", dropout=0.2, classes=len(CLASSES)))
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        models.append((m.eval(), w))
    return models


@torch.no_grad()
def ensemble_predict(models, x):
    seg_sum, cls_sum, wsum = 0, 0, 0.0
    for m, w in models:
        for dims in ((), (-1,), (-2,), (-1, -2)):
            xi = x.flip(dims) if dims else x
            seg, cls = m(xi)
            seg = seg.sigmoid()
            if dims:
                seg = seg.flip(dims)
            seg_sum = seg_sum + w * seg
            cls_sum = cls_sum + w * cls.sigmoid()
            wsum += w
    return seg_sum / wsum, cls_sum / wsum


def preprocess(img):
    """Keep the image's own size. The models are fully convolutional, but they need
    height and width divisible by 32, so pad (not resize) and crop back afterwards."""
    img = img.convert("L")
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - arr.mean()) / max(float(arr.std()), 0.05)
    x = torch.from_numpy(arr[None, None].copy())
    pad_h, pad_w = (-h) % 32, (-w) % 32
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return img, x, (h, w)


st.title("Industrial Surface Defect Segmentation")
st.caption("U-Net (EfficientNet-B3) 70% + FPN (ResNet34) 30%, with flip TTA. "
           "Colours: A red, B green, C blue, D yellow.")

models = load_models()
upload = st.file_uploader("Upload a surface image (any size)", type=["jpg", "jpeg", "png"])

if upload is not None:
    gray, x, (h, w) = preprocess(Image.open(upload))
    with st.spinner("Predicting..."):
        seg, cls = ensemble_predict(models, x)
    seg, cls = seg[0, :, :h, :w].numpy(), cls[0].numpy()   # crop padding away

    overlay = np.stack([np.asarray(gray)] * 3, axis=-1).astype(np.float32)
    rows = []
    for c, name in enumerate(CLASSES):
        s = SETTINGS[name]
        mask = seg[c] >= s["tau"]
        if mask.sum() < s["area"] or cls[c] < s["gate"]:
            mask[:] = False
        if mask.any():
            overlay[mask] = 0.5 * overlay[mask] + 0.5 * np.array(COLORS[name])
        rows.append({"class": name, "defect found": bool(mask.any()),
                     "pixels": int(mask.sum()), "presence score": round(float(cls[c]), 3)})

    st.image(gray, caption="Input (grayscale)", use_container_width=True)
    st.image(Image.fromarray(overlay.astype(np.uint8)),
             caption="Predicted defects", use_container_width=True)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

