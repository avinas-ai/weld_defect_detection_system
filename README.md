# Weld Inspector Agent

An AI agent that inspects weld radiographs (X-rays) on its own. A YOLO defect detector is exposed as tools through an **MCP server**, and Claude acts as the **agent**: it lists the images, runs detection on each one, judges the results and writes an inspection report.

## How it works

```
You: "Inspect this folder and report the bad welds"
        |
Claude (agent) -> list_images(folder)        -> image paths
Claude (agent) -> inspect_image(path) x N    -> YOLO runs, defects returned
Claude (agent) -> save_report(name, text)    -> report saved in reports/
```

You never tell the agent which tools to call or in what order. It decides, loops over the images and judges the results itself.

## Detection model

- Detector: YOLOv8 trained on the SWRD (Seam Weld Radiographic Dataset)
- 6 classes: Porosity, False Defect, Slag Inclusion, Crack, Lack of Fusion, Incomplete Penetration
- Radiographs are about 1795 x 7960 px, so inference uses **overlapping 1024 x 1024 tiles**, shifts the boxes back to full-image coordinates and merges duplicates with class-aware NMS
- Whole-image test result: mAP@0.5 = 0.338

The model is a work in progress, so the agent reports confidence scores and low-confidence detections should be treated as "needs human review".

## MCP tools

| Tool | What it does |
|---|---|
| `list_images(folder, limit)` | Lists radiograph files (png/jpg/tif) in a folder |
| `inspect_image(path, conf)` | Runs tiled YOLO on one image; returns defect counts per class and the top 20 detections with confidence and box |
| `save_report(filename, text)` | Saves a markdown report into `reports/` |

## Project structure

```
.
├── server.py            # MCP server (the tools)
├── inference.py         # detect_defects(): wraps the tiled YOLO pipeline
├── tiled_inference.py   # tiling + NMS + visualisation (CLI)
├── requirements.txt
├── weights/             # put yolo_tiled_best.pt here (not included in the repo)
└── reports/             # agent-written reports
```

## Setup

```bash
pip install -r requirements.txt
```

1. Put your trained weights at `weights/yolo_tiled_best.pt`.
2. Test the inference alone:
   ```bash
   python inference.py path/to/radiograph.png
   ```
3. Test the MCP server in the browser inspector:
   ```bash
   mcp dev server.py
   ```
4. Connect it to Claude Desktop. Add this to `claude_desktop_config.json`
   (Windows: `%APPDATA%\Claude\claude_desktop_config.json`) and restart Claude Desktop:
   ```json
   {
     "mcpServers": {
       "weld-inspector": {
         "command": "python",
         "args": ["C:\\path\\to\\weld-agent\\server.py"]
       }
     }
   }
   ```

Note: use `mcp<2` (the code uses `FastMCP` from mcp 1.x).

## Example prompts

- "List the first five images in `<folder>`, inspect each one and tell me how many defects each has."
- "Inspect those images and rank the welds from worst to best. Flag any detection under 0.5 confidence as needs human review."
- "Inspect the first ten images, find the three most concerning welds and save a report called `weld_report`."

## Notes

- GPU is used automatically if CUDA is available, otherwise it falls back to CPU.
- The server must never `print()` to stdout. MCP communicates over stdout and a stray print breaks the connection.
- Dataset and trained weights are not included in this repo.

## Tech

Python, PyTorch, Ultralytics YOLO, OpenCV, Model Context Protocol (MCP), Claude Desktop
