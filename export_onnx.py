"""Convert the trained PyTorch model (model.pth) to ONNX (model.onnx) for the browser demo.
Usage: python export_onnx.py model.pth web/model.onnx   (needs: pip install torch onnx onnxruntime)"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["meningioma", "glioma", "pituitary"]


def preprocess_image(img, size=256):
    """Raw MRI slice (H, W) -> float32 array in [0, 1] of shape (size, size).
    Clips extreme intensities, rescales to [0, 1], then resizes.
    Used for training AND for the demo app, so both see identical inputs."""
    img = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(img, (1, 99.5))
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    t = torch.from_numpy(img)[None, None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return t[0, 0].clamp(0, 1).numpy()


def resize_mask(mask, size=256):
    t = torch.from_numpy(np.asarray(mask, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(size, size), mode="nearest")
    return t[0, 0].numpy().astype(np.uint8)


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class MultiTaskUNet(nn.Module):
    """U-Net with two outputs:
    - seg head: a pixel-by-pixel tumour mask (the 'drawing')
    - cls head: the tumour type, read off the bottleneck (the 'naming')"""

    def __init__(self, in_ch=1, n_classes=3, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([DoubleConv(in_ch, c[0]), DoubleConv(c[0], c[1]),
                                  DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c[3], c[4])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([DoubleConv(c[i] * 2, c[i]) for i in reversed(range(4))])
        self.seg_head = nn.Conv2d(c[0], 1, 1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(c[4], 128), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        cls_logits = self.cls_head(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.seg_head(x), cls_logits


def make_overlay(img01, mask, color=(255, 40, 40), alpha=0.45):
    """Grey MRI in [0,1] + binary mask -> RGB uint8 image with the tumour tinted."""
    rgb = np.repeat((img01 * 255).astype(np.float32)[..., None], 3, axis=2)
    m = mask.astype(bool)
    rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(color, dtype=np.float32)
    return rgb.clip(0, 255).astype(np.uint8)


@torch.no_grad()
def predict_slice(model, img01, device="cpu", threshold=0.5):
    """img01: preprocessed (H, W) array. Returns (mask uint8, class probabilities)."""
    x = torch.from_numpy(img01.astype(np.float32))[None, None].to(device)
    seg_logits, cls_logits = model(x)
    mask = (torch.sigmoid(seg_logits)[0, 0] > threshold).cpu().numpy().astype(np.uint8)
    probs = torch.softmax(cls_logits, dim=1)[0].cpu().numpy()
    return mask, probs


if __name__ == "__main__":
    import sys
    import onnxruntime as ort
    src, dst = sys.argv[1], sys.argv[2]
    ckpt = torch.load(src, map_location="cpu")
    size = ckpt.get("img_size", 256)
    model = MultiTaskUNet(in_ch=1, n_classes=len(ckpt.get("classes", CLASSES)), base=ckpt.get("base_ch", 32))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    x = torch.rand(1, 1, size, size)
    torch.onnx.export(model, x, dst, input_names=["image"], output_names=["seg_logits", "cls_logits"],
                      opset_version=17, dynamo=False)
    seg, cls = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})
    with torch.no_grad():
        tseg, tcls = model(x)
    print("Saved", dst, "| max difference vs PyTorch:", float(max(np.abs(seg - tseg.numpy()).max(), np.abs(cls - tcls.numpy()).max())))
