import numpy as np
import torch
import gradio as gr
import segmentation_models_pytorch as smp
from PIL import Image

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
HEIGHT, WIDTH = 128, 800
DEVICE = torch.device("cpu")
COLORS = {"defect_a": (255, 0, 0), "defect_b": (0, 200, 0),
          "defect_c": (0, 120, 255), "defect_d": (255, 200, 0)}

# >>> REPLACE with the values printed by your notebook ("Best class-specific settings")
#     or from weighted_ensemble_best_settings.csv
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


def build_model(arch, encoder):
    return smp.create_model(
        arch, encoder_name=encoder, encoder_weights=None,
        in_channels=1, classes=len(CLASSES), activation=None,
        aux_params=dict(pooling="avg", dropout=0.2, classes=len(CLASSES)),
    )


MODELS = []
for arch, enc, ckpt, w in MODEL_SPECS:
    m = build_model(arch, enc)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    MODELS.append((m.to(DEVICE).eval(), w))


@torch.no_grad()
def ensemble_predict(x):
    seg_sum, cls_sum, wsum = 0, 0, 0.0
    for m, w in MODELS:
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


def preprocess(img: Image.Image):
    img = img.convert("L")
    if img.size != (WIDTH, HEIGHT):
        img = img.resize((WIDTH, HEIGHT))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - arr.mean()) / max(float(arr.std()), 0.05)   # same as training
    return img, torch.from_numpy(arr[None, None].copy())


def predict(img):
    if img is None:
        return None, {}
    gray, x = preprocess(img)
    seg, cls = ensemble_predict(x.to(DEVICE))
    seg, cls = seg[0].numpy(), cls[0].numpy()

    overlay = np.stack([np.asarray(gray)] * 3, axis=-1).astype(np.float32)
    report = {}
    for c, name in enumerate(CLASSES):
        s = SETTINGS[name]
        mask = seg[c] >= s["tau"]
        if mask.sum() < s["area"] or cls[c] < s["gate"]:
            mask[:] = False
        if mask.any():
            overlay[mask] = 0.5 * overlay[mask] + 0.5 * np.array(COLORS[name])
        report[name] = {"defect_found": bool(mask.any()),
                        "pixels": int(mask.sum()),
                        "presence_score": round(float(cls[c]), 3)}
    return Image.fromarray(overlay.astype(np.uint8)), report


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Surface image (128x800)"),
    outputs=[gr.Image(label="Predicted defects (overlay)"), gr.JSON(label="Per-class result")],
    title="Industrial Surface Defect Segmentation",
    description="U-Net (EfficientNet-B3) + FPN (ResNet34) ensemble with flip TTA. "
                "Colours: A red, B green, C blue, D yellow.",
)

if __name__ == "__main__":
    demo.launch()


