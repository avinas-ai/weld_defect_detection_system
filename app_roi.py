import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tifffile
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

# ---------------- CONFIG (check these paths) ----------------
DEFECT_MODEL = r"C:\Users\avina\runs\detect\tiled\weights\best.pt"
WELD_MODEL = r"C:\Users\avina\runs\detect\weld\weights\best.pt"
DEVICE = "cpu"            # change to 0 when the GPU is free

TILE = 1024
OVERLAP = 128
WELD_LONG_SIDE = 1280     # must match the size the weld model was trained on
WELD_CONF = 0.25
MARGIN = 40
NMS_IOU = 0.5
MAX_DET = 400
BATCH_TILES = 8

CRITICAL = {"Crack", "Lack of Fusion", "Incomplete Penetration"}
COLORS = {   # BGR
    "Crack": (0, 0, 255),
    "False Defect": (150, 150, 150),
    "Incomplete Penetration": (255, 120, 0),
    "Lack of Fusion": (0, 200, 255),
    "Porosity": (0, 255, 0),
    "Slag Inclusion": (255, 0, 200),
}
WELD_COLOR = (255, 200, 0)

st.set_page_config(page_title="Weld Defect Detection", layout="wide")


@st.cache_resource
def load_models():
    return YOLO(WELD_MODEL), YOLO(DEFECT_MODEL)


def read_upload(file_bytes, filename):
    if filename.lower().endswith((".tif", ".tiff")):
        arr = tifffile.imread(io.BytesIO(file_bytes))
        if arr.ndim == 3:
            arr = arr[..., 0] if arr.shape[-1] in (1, 3, 4) else arr[0]
    else:
        arr = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr.ndim == 3:
            arr = arr[..., 0]
    return arr


def to_uint8(arr):
    """Same 0.5-99.5 percentile stretch as the training data."""
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a, (0.5, 99.5))
    if hi <= lo:
        hi = lo + 1
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def starts(length):
    if length <= TILE:
        return [0]
    step = TILE - OVERLAP
    s = list(range(0, length - TILE + 1, step))
    if s[-1] + TILE < length:
        s.append(length - TILE)
    return s


def find_welds(gray, weld_model, all_welds):
    h, w = gray.shape
    scale = WELD_LONG_SIDE / max(h, w)
    sc = scale if scale < 1 else 1.0
    small = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else gray
    small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    r = weld_model.predict(small, imgsz=WELD_LONG_SIDE, conf=WELD_CONF,
                           device=DEVICE, verbose=False)[0]
    if len(r.boxes) == 0:
        return []
    order = r.boxes.conf.argsort(descending=True).tolist()
    if not all_welds:
        order = order[:1]
    out = []
    for i in order:
        x1, y1, x2, y2 = (r.boxes.xyxy[i] / sc).tolist()
        out.append((max(0, int(x1 - MARGIN)), max(0, int(y1 - MARGIN)),
                    min(w, int(x2 + MARGIN)), min(h, int(y2 + MARGIN))))
    return out


def detect_tiled(gray, regions, defect_model, conf, progress=None):
    tiles, offsets = [], []
    for rx1, ry1, rx2, ry2 in regions:
        crop = gray[ry1:ry2, rx1:rx2]
        ch, cw = crop.shape
        for ty in starts(ch):
            for tx in starts(cw):
                tile = crop[ty:ty + TILE, tx:tx + TILE]
                tiles.append(cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR))
                offsets.append((tx + rx1, ty + ry1))

    boxes_l, scores_l, cls_l = [], [], []
    for i in range(0, len(tiles), BATCH_TILES):
        results = defect_model.predict(tiles[i:i + BATCH_TILES], imgsz=TILE, conf=conf,
                                       max_det=MAX_DET, device=DEVICE, verbose=False)
        for r, (ox, oy) in zip(results, offsets[i:i + BATCH_TILES]):
            if len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.clone().cpu()
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
            boxes_l.append(b)
            scores_l.append(r.boxes.conf.cpu())
            cls_l.append(r.boxes.cls.cpu())
        if progress:
            progress.progress(min(1.0, (i + BATCH_TILES) / max(1, len(tiles))))
    if not boxes_l:
        return torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0, dtype=torch.int64), len(tiles)
    boxes, scores, cls = torch.cat(boxes_l), torch.cat(scores_l), torch.cat(cls_l).long()
    keep = batched_nms(boxes, scores, cls, NMS_IOU)[:MAX_DET]
    return boxes[keep], scores[keep], cls[keep], len(tiles)


def draw(gray, welds, rows):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    th = max(3, gray.shape[1] // 900)
    fs = max(0.8, gray.shape[1] / 3000)
    for x1, y1, x2, y2 in welds:
        cv2.rectangle(vis, (x1, y1), (x2, y2), WELD_COLOR, th)
    for r in rows:
        color = COLORS.get(r["Class"], (0, 255, 255))
        p1, p2 = (int(r["x1"]), int(r["y1"])), (int(r["x2"]), int(r["y2"]))
        cv2.rectangle(vis, p1, p2, color, th)
        cv2.putText(vis, f'{r["Class"]} {r["Confidence"]:.2f}', (p1[0], max(25, p1[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, max(2, th - 1))
    return vis


# ---------------- UI ----------------
st.title("Weld Defect Detection from Radiographic Images")
st.caption("Step 1: find the weld band. Step 2: tile the band at full resolution. "
           "Step 3: detect defects on every tile and merge the boxes.")

use_roi = st.sidebar.checkbox("Use weld band (ROI) first", value=False)
all_welds = st.sidebar.checkbox("Keep every weld band found", value=True)
conf = st.sidebar.slider("Defect confidence threshold", 0.05, 0.90, 0.25, 0.05)
show_false = st.sidebar.checkbox("Show 'False Defect' detections", value=True)
st.sidebar.markdown("**Reject rule (demo only):** any of " + ", ".join(sorted(CRITICAL)) +
                    " above the threshold. This is not an industry standard.")

file = st.file_uploader("Upload a radiograph", type=["tif", "tiff", "png", "jpg", "jpeg"])

if file is None:
    st.info("Upload an image to start. Use an image from the test split for an honest result.")
    st.stop()

gray = to_uint8(read_upload(file.read(), file.name))
h, w = gray.shape
weld_model, defect_model = load_models()

welds = []
if use_roi:
    with st.spinner("Finding the weld band..."):
        welds = find_welds(gray, weld_model, all_welds)
    if not welds:
        st.warning("No weld band found, so the full image is used.")
regions = welds if welds else [(0, 0, w, h)]

bar = st.progress(0.0, text="Detecting defects on tiles...")
boxes, scores, cls, n_tiles = detect_tiled(gray, regions, defect_model, conf, bar)
bar.empty()

names = defect_model.names
rows = []
for b, s, c in zip(boxes.tolist(), scores.tolist(), cls.tolist()):
    name = names[int(c)]
    if name == "False Defect" and not show_false:
        continue
    rows.append({"Class": name, "Confidence": round(s, 3),
                 "x1": round(b[0]), "y1": round(b[1]), "x2": round(b[2]), "y2": round(b[3])})
df = pd.DataFrame(rows)

found = sorted(set(df["Class"]) & CRITICAL) if not df.empty else []
if found:
    st.error("Verdict: REJECT. Critical defects found: " + ", ".join(found))
else:
    st.success("Verdict: PASS. No critical defects above the threshold.")

st.write(f"Image size: {w} x {h} pixels | weld bands: {len(welds)} | tiles checked: {n_tiles} | detections: {len(df)}")

annotated = draw(gray, welds, rows)
view = annotated
if view.shape[1] > 3000:
    f = 3000 / view.shape[1]
    view = cv2.resize(view, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
st.subheader("Result (blue = weld band, other colours = defects)")
st.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), use_container_width=True)

if not df.empty:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Defects per class")
        st.bar_chart(df["Class"].value_counts())
    with c2:
        st.subheader("All detections")
        st.dataframe(df, use_container_width=True)
    st.download_button("Download detections as CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="detections.csv", mime="text/csv")

ok, png = cv2.imencode(".png", annotated)
if ok:
    st.download_button("Download annotated image", png.tobytes(),
                       file_name="annotated.png", mime="image/png")