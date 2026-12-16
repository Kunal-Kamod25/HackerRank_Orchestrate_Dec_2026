import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.config import DATASET_DIR, MEDIA_INDEX_PATH, VLM_MODEL
from agent.llm_client import OllamaLLMClient

PS_FRAME_SCRIPT = Path(__file__).resolve().parent / "extract_video_frames.ps1"


def _encode_jpeg(img: Image.Image, max_side: int = 640) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def extract_video_keyframes(video_path: Path, max_frames: int = 8) -> Dict[str, Any]:
    """Extract evenly spaced keyframes with exact timestamps from an MP4 video."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        duration_sec = 0.0
        if os.name == "nt" and PS_FRAME_SCRIPT.is_file():
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(PS_FRAME_SCRIPT),
                    "-VideoPath",
                    str(video_path),
                    "-OutDir",
                    str(tmp),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if line.startswith("DURATION="):
                        try:
                            duration_sec = float(line.split("=", 1)[1].strip())
                        except ValueError:
                            pass
        elif shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    "-vf",
                    "fps=1",
                    "-frames:v",
                    str(max_frames),
                    str(tmp / "frame_%02d.jpg"),
                ],
                capture_output=True,
                timeout=30,
            )

        frame_files = sorted(tmp.glob("frame_*.jpg"))
        if not frame_files:
            return {"duration_sec": duration_sec, "timestamps": [], "contact_sheet_bytes": b""}

        frames_with_ts: List[tuple[float, Image.Image]] = []
        for idx, fp in enumerate(frame_files[:max_frames]):
            stem = fp.stem  # e.g. frame_02_2.00
            parts = stem.split("_")
            ts = float(idx)
            if len(parts) >= 3:
                try:
                    ts = float(parts[2])
                except ValueError:
                    pass
            with Image.open(fp) as im:
                frames_with_ts.append((ts, im.copy()))

    if duration_sec <= 0.0 and frames_with_ts:
        duration_sec = frames_with_ts[-1][0]

    # Build a clean labeled contact sheet (2 columns)
    thumb_w, thumb_h = 300, 260
    cols = 2
    rows = (len(frames_with_ts) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 24)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)

    timestamps: List[str] = []
    for idx, (ts, img) in enumerate(frames_with_ts):
        r, c = divmod(idx, cols)
        x0, y0 = c * thumb_w, r * (thumb_h + 24)
        label = f"00:{ts:04.1f}"
        timestamps.append(label)
        draw.text((x0 + 8, y0 + 4), f"Frame {idx + 1} @ {label}", fill=(255, 255, 0))
        thumb = img.convert("RGB")
        thumb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x0, y0 + 22))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    return {
        "duration_sec": round(duration_sec, 2),
        "timestamps": timestamps,
        "contact_sheet_bytes": buf.getvalue(),
    }


def inspect_media_file(
    media_rel_path: str,
    llm: OllamaLLMClient,
    ad_copy: str = "",
    brand: str = "",
    vlm_model: str = VLM_MODEL,
) -> Dict[str, Any]:
    """Inspect a local image, carousel of images, or MP4 video using the Vision-Language Model."""
    if not media_rel_path:
        return {"media_path": media_rel_path, "media_type": "none", "visual_summary": "No media file."}

    if "\n" in media_rel_path:
        parts = [p.strip() for p in media_rel_path.splitlines() if p.strip()]
        slides: List[Image.Image] = []
        for p in parts[:8]:
            fp = DATASET_DIR / p
            if fp.is_file():
                with Image.open(fp) as im:
                    slides.append(im.copy())
        if not slides:
            return {"media_path": media_rel_path, "media_type": "carousel", "visual_summary": "No carousel files found."}
        thumb_w, thumb_h = 300, 300
        cols = min(4, len(slides))
        rows = (len(slides) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 22)), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for idx, img in enumerate(slides):
            r, c = divmod(idx, cols)
            x0, y0 = c * thumb_w, r * (thumb_h + 22)
            draw.text((x0 + 8, y0 + 4), f"Slide {idx + 1}", fill=(255, 255, 0))
            thumb = img.convert("RGB")
            thumb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x0, y0 + 20))
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=85)
        prompt = (
            f"This grid shows {len(slides)} carousel slides for a {brand} ad. "
            "Describe what is shown across the slides (subjects, product colors/flavors, item counts, "
            "and any visible on-screen text or labels)."
        )
        res = llm.chat_vision(vlm_model, prompt, [buf.getvalue()], num_predict=280)
        return {
            "media_path": media_rel_path,
            "media_type": "carousel",
            "slide_count": len(parts),
            "visual_summary": res["text"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        }

    full_path = DATASET_DIR / media_rel_path
    if not full_path.is_file():
        return {"media_path": media_rel_path, "media_type": "none", "visual_summary": "No media file."}

    ext = full_path.suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        with Image.open(full_path) as im:
            img_bytes = _encode_jpeg(im, max_side=640)
        prompt = (
            f"This is a marketing ad image for {brand}. Describe everything you see in detail: "
            "what products or people appear, how many items/cups/objects are shown, the setting, "
            "and quote any exact visible on-screen text, prices, offers, location names, or CTA buttons."
        )
        res = llm.chat_vision(vlm_model, prompt, [img_bytes], num_predict=250)
        return {
            "media_path": media_rel_path,
            "media_type": "image",
            "visual_summary": res["text"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        }

    if ext == ".mp4":
        vid = extract_video_keyframes(full_path, max_frames=8)
        if not vid["contact_sheet_bytes"]:
            return {"media_path": media_rel_path, "media_type": "video", "visual_summary": "Could not extract video frames."}
        prompt = (
            f"This grid shows frames from a {vid['duration_sec']}s video ad for {brand} with timestamps in yellow. "
            "Describe chronologically what happens in each frame and its timestamp: what opens the video, "
            "when the product or app/phone/offer appears, and any visible on-screen text."
        )
        res = llm.chat_vision(vlm_model, prompt, [vid["contact_sheet_bytes"]], num_predict=300)
        return {
            "media_path": media_rel_path,
            "media_type": "video",
            "duration_sec": vid["duration_sec"],
            "sampled_timestamps": vid["timestamps"],
            "visual_summary": res["text"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        }

    return {"media_path": media_rel_path, "media_type": "unknown", "visual_summary": f"Unsupported extension {ext}"}


class MediaInspector:
    """Caches and serves VLM visual/video descriptions for all ad creatives."""

    def __init__(self, index_path: Path = MEDIA_INDEX_PATH, llm: Optional[OllamaLLMClient] = None) -> None:
        self.index_path = index_path
        self.llm = llm or OllamaLLMClient()
        self.index: Dict[str, Dict[str, Any]] = {}
        if self.index_path.is_file():
            self.index = json.loads(self.index_path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(self.index, indent=2, ensure_ascii=False), encoding="utf-8")

    def build_full_index(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        conn = sqlite3.connect(DATASET_DIR / "ads.sqlite")
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT ad_id, ad_copy, media_path, brand FROM ads WHERE media_path != '' ORDER BY ad_id"
        ).fetchall()
        conn.close()

        seen_paths: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            mp = row["media_path"]
            if mp not in seen_paths:
                seen_paths[mp] = dict(row)

        total = len(seen_paths)
        for i, (mp, meta) in enumerate(seen_paths.items(), 1):
            if not force and mp in self.index:
                continue
            print(f"[VLM {i}/{total}] Inspecting {mp}...", flush=True)
            info = inspect_media_file(mp, self.llm, ad_copy=meta.get("ad_copy") or "", brand=meta.get("brand") or "")
            self.index[mp] = info
            if i % 5 == 0:
                self.save()
        self.save()
        return self.index

    def get_media_description(self, media_rel_path: str, ad_copy: str = "", brand: str = "") -> Dict[str, Any]:
        if not media_rel_path:
            return {"media_path": "", "media_type": "text_only", "visual_summary": "Text-only ad (no image or video)."}
        if media_rel_path in self.index:
            return self.index[media_rel_path]
        info = inspect_media_file(media_rel_path, self.llm, ad_copy=ad_copy, brand=brand)
        self.index[media_rel_path] = info
        self.save()
        return info


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    inspector = MediaInspector()
    inspector.build_full_index()
    usage_dict = inspector.llm.usage.to_dict()
    (MEDIA_INDEX_PATH.parent / "vlm_usage.json").write_text(
        json.dumps(usage_dict, indent=2), encoding="utf-8"
    )
    print(f"Indexed {len(inspector.index)} media assets. Usage: {usage_dict}")
