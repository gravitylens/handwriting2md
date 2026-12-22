#!/usr/bin/env python3
"""
handwriting2md service — polls INPUT_DIR every POLL_INTERVAL seconds,
transcribes supported files to OUTPUT_DIR, then removes them from INPUT_DIR.
An existing transcription is never overwritten: a second file with the same
name is written as "name (2).md".

Environment variables (all optional, shown with defaults):
  INPUT_DIR      /input
  OUTPUT_DIR     /output
  MODEL_ID       Qwen/Qwen2.5-VL-3B-Instruct
  POLL_INTERVAL  300   (seconds between scans)
  DPI            150   (PDF render resolution)
  QUANTIZE       ""    (set to "4bit" or "8bit" to quantize; needs bitsandbytes)
"""

import logging
import os
import sys
import tempfile
import time
from pathlib import Path

# ── locate handwriting2md.py alongside this script ───────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from handwriting2md import (
    IMAGE_EXTS,
    PDF_EXT,
    DEFAULT_MODEL_TRANSFORMERS,
    process_image_file,
    process_pdf_file,
)

# ── configuration from environment ───────────────────────────────────────────
INPUT_DIR     = Path(os.environ.get("INPUT_DIR",     "/input"))
OUTPUT_DIR    = Path(os.environ.get("OUTPUT_DIR",    "/output"))
MODEL_ID      = os.environ.get("MODEL_ID",      DEFAULT_MODEL_TRANSFORMERS)
POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "300"))
DPI           = int(os.environ.get("DPI",           "150"))
QUANTIZE      = os.environ.get("QUANTIZE") or None   # "" → None

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("handwriting2md")

SUPPORTED_EXTS = IMAGE_EXTS | {PDF_EXT}

HEARTBEAT = Path(os.environ.get("HEARTBEAT_FILE", "/tmp/handwriting2md.heartbeat"))
# Longest a single file may take (including a first-run model download).
MAX_BUSY_SECONDS = 3600


def beat() -> None:
    HEARTBEAT.touch()


def healthy() -> bool:
    try:
        age = time.time() - HEARTBEAT.stat().st_mtime
    except OSError:
        return False
    return age < POLL_INTERVAL + MAX_BUSY_SECONDS


def move_without_overwrite(src: Path, dest_dir: Path) -> Path:
    dest = dest_dir / src.name
    n = 2
    while dest.exists():
        dest = dest_dir / f"{src.stem} ({n}){src.suffix}"
        n += 1
    src.replace(dest)
    return dest


def scan_and_process() -> None:
    """Find all supported files in INPUT_DIR, process each, remove on success."""
    if not INPUT_DIR.exists():
        log.warning("Input directory %s does not exist — skipping.", INPUT_DIR)
        return

    candidates = sorted(
        f for f in INPUT_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
    )

    if not candidates:
        log.info("No files found in %s.", INPUT_DIR)
        return

    log.info("Found %d file(s) to process.", len(candidates))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for src in candidates:
        log.info("Processing: %s", src.name)
        beat()
        try:
            with tempfile.TemporaryDirectory(dir=OUTPUT_DIR, prefix=".work-") as work:
                if src.suffix.lower() in IMAGE_EXTS:
                    result = process_image_file(
                        src, Path(work), MODEL_ID,
                        verbose=True, backend="transformers", quantize=QUANTIZE,
                    )
                else:
                    result = process_pdf_file(
                        src, Path(work), MODEL_ID,
                        verbose=True, backend="transformers", quantize=QUANTIZE, dpi=DPI,
                    )
                written = move_without_overwrite(result, OUTPUT_DIR)
            log.info("Wrote %s", written.name)
            src.unlink()
            log.info("Done: %s removed from input.", src.name)
        except Exception as exc:
            log.error("Failed to process %s: %s", src.name, exc, exc_info=True)


def main() -> None:
    log.info("handwriting2md service starting")
    log.info("  input:    %s", INPUT_DIR)
    log.info("  output:   %s", OUTPUT_DIR)
    log.info("  model:    %s", MODEL_ID)
    log.info("  interval: %ds", POLL_INTERVAL)
    log.info("  dpi:      %d", DPI)
    log.info("  quantize: %s", QUANTIZE or "off")

    while True:
        beat()
        scan_and_process()
        beat()
        log.info("Sleeping %ds …", POLL_INTERVAL)
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    if "--healthcheck" in sys.argv:
        sys.exit(0 if healthy() else 1)
    main()
