import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ---------------- CONFIG ----------------
MODEL_PATH = r"C:\Users\avina\runs\detect\tiled\weights\best.pt"
OUT_DIR = Path(r"D:\hcl\weld_defect_detection\eigencam_outputs")
IMGSZ = 1024
CONF = 0.15
IOU = 0.6
DEVICE = "cpu"          # change to 0 for the GPU
MAX_WIDTH = 3000        # saved image width limit
LAYERS = (15, 18, 21)   # P3 (fine), P4, P5 (coarse) feeding the Detect head
STRIDE = {15: 8, 18: 16, 21: 32}


def load_image_8bit(path) -> np.ndarray:
    """Read any image -> BGR uint8, same 0.5-99.5 percentile stretch as training."""
    data = Path(path).read_bytes()
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("Could not decode image")
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a, (0.5, 99.5))
    arr = (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)


def letterbox(img, size=IMGSZ, stride=32):
    """Resize keeping ratio, pad to a multiple of stride. Returns image and geometry."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    new_h, new_w = round(h * r), round(w * r)
    pad_h = (stride - new_h % stride) % stride
    pad_w = (stride - new_w % stride) % stride
    top, left = pad_h // 2, pad_w // 2
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, (new_h, new_w, top, left)


def eigen_map(feat):
    """First principal component of a (C,H,W) feature map -> (H,W) in 0..1."""
    C, H, W = feat.shape
    x = feat.reshape(C, -1).T
    x = x - x.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    cam = (x @ vh[0]).reshape(H, W)
    act = feat.abs().mean(0)
    if (cam * act).sum() < 0:           # choose the sign that follows activation
        cam = -cam
    cam = torch.relu(cam)
    return (cam / (cam.max() + 1e-8)).cpu().numpy()


@torch.no_grad()
def get_cams(yolo, img_bgr, layers=LAYERS, device=DEVICE):
    """Run the raw network once and capture the chosen layers with forward hooks."""
    net = yolo.model.to(device).eval().float()
    lb, (new_h, new_w, top, left) = letterbox(img_bgr)
    tensor = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0).to(device)

    captured, handles = {}, []
    for idx in layers:
        def make_hook(i):
            def hook(module, inp, out):
                o = out[0] if isinstance(out, (list, tuple)) else out
                captured[i] = o[0].detach().float()
            return hook
        handles.append(net.model[idx].register_forward_hook(make_hook(idx)))
    try:
        net(tensor)
    finally:
        for hd in handles:
            hd.remove()

    missing = [i for i in layers if i not in captured]
    if missing:
        raise RuntimeError(f"Hook did not fire for layers {missing}")

    h, w = img_bgr.shape[:2]
    cams = {}
    for idx in layers:
        small = eigen_map(captured[idx])
        ch, cw = small.shape
        up = cv2.resize(small, (cw * STRIDE[idx], ch * STRIDE[idx]),
                        interpolation=cv2.INTER_CUBIC)
        up = up[top:top + new_h, left:left + new_w]      # cut the padding
        up = cv2.resize(up, (w, h), interpolation=cv2.INTER_CUBIC)
        cams[idx] = np.clip(up, 0, 1)
    return cams


def overlay_heat(img_bgr, cam, alpha=0.45):
    colour = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 1 - alpha, colour, alpha, 0)


def put_title(img, text):
    fs = max(1.2, img.shape[1] / 1800)
    cv2.putText(img, text, (20, int(60 * fs / 1.2)), cv2.FONT_HERSHEY_SIMPLEX,
                fs, (255, 255, 255), 3)


def main(image_path):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(MODEL_PATH)
    img = load_image_8bit(image_path)
    h, w = img.shape[:2]
    lw = max(2, w // 1500)

    # 1) normal detections (hook-free)
    res = yolo.predict(img, conf=CONF, iou=IOU, imgsz=IMGSZ, max_det=400,
                       device=DEVICE, verbose=False)[0]
    det = res.plot(line_width=lw)
    print(f"{len(res.boxes)} detections")
    for b in res.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0]]
        print(f"  {res.names[int(b.cls)]:24s} conf={float(b.conf):.2f} box=({x1},{y1},{x2},{y2})")
    put_title(det, "DETECTIONS")

    # 2) heatmaps from the raw network (the model object may have been fused by predict)
    cams = get_cams(yolo, img)
    panels = [det]
    for idx in LAYERS:
        heat = res.plot(img=overlay_heat(img, cams[idx]), line_width=lw)
        put_title(heat, f"EigenCAM layer {idx} (stride {STRIDE[idx]})")
        panels.append(heat)

    stacked = np.vstack(panels)
    if stacked.shape[1] > MAX_WIDTH:
        s = MAX_WIDTH / stacked.shape[1]
        stacked = cv2.resize(stacked, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    out = OUT_DIR / (Path(image_path).stem + "_eigencam.jpg")
    cv2.imwrite(str(out), stacked, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved:", out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python eigencam_yolo.py <image_path>")
    else:
        main(sys.argv[1])