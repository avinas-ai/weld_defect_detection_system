"""Weld Inspector MCP server.

IMPORTANT: never print() to stdout in this file. MCP talks over stdout,
so a stray print will break the connection. Use stderr if you need logs.
"""
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from inference import detect_defects

BASE = Path(__file__).parent
REPORTS = BASE / "reports"
REPORTS.mkdir(exist_ok=True)
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

mcp = FastMCP("weld-inspector")


@mcp.tool()
def list_images(folder: str, limit: int = 50) -> list[str]:
    """List weld radiograph files (png/jpg/tif) in a folder. Returns full paths."""
    p = Path(folder)
    if not p.is_dir():
        return [f"ERROR: folder not found: {folder}"]
    files = sorted(q for q in p.iterdir() if q.suffix.lower() in EXTS)
    return [str(q) for q in files[:limit]]


@mcp.tool()
def inspect_image(path: str, conf: float = 0.25) -> dict:
    """Run defect detection on ONE weld radiograph.
    Returns defect counts per class and the top detections with confidence and box.
    Classes: Porosity, False Defect, Slag Inclusion, Crack, Lack of Fusion, Incomplete Penetration.
    """
    if not Path(path).is_file():
        return {"error": f"file not found: {path}"}
    return detect_defects(path, conf)


@mcp.tool()
def save_report(filename: str, text: str) -> str:
    """Save a markdown inspection report into the reports/ folder."""
    name = Path(filename).name  # strip any folder parts for safety
    if not name.endswith(".md"):
        name += ".md"
    out = REPORTS / name
    out.write_text(text, encoding="utf-8")
    return f"saved: {out}"


if __name__ == "__main__":
    mcp.run()
