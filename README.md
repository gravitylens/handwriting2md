# handwriting2md

Convert handwritten images and PDFs to Markdown text files using
**[Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)** — currently
the highest-scoring open model on OCRBench and DocVQA benchmarks.

## Features

| Feature | Details |
|---|---|
| Input formats | JPEG, PNG, BMP, TIFF, WebP, GIF, PDF |
| Output | Clean Markdown (headings, lists, bold, blockquotes) |
| Batch | Process an entire folder of scans in one command |
| PDF | Each page is transcribed and joined with `---` separators |
| Hardware | Apple Silicon (MPS), CUDA GPU, or CPU |
| Model | Any Qwen2.5-VL model ID — swap for a smaller/faster one as needed |

## Quick start

### 1 — Set up a virtual environment

```bash
cd /path/to/handwriting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **First run:** the model weights (~15 GB for 7B) are downloaded automatically
> and cached in `~/.cache/huggingface/hub`. Subsequent runs skip the download.

### 2 — Make the script executable (optional)

```bash
chmod +x handwriting2md.py
```

### 3 — Run it

```bash
# Single image → note.md (same folder)
python handwriting2md.py note.jpg

# PDF → lecture.md (each page separated by ---)
python handwriting2md.py lecture.pdf

# Entire folder → ./md/ directory
python handwriting2md.py ./scans/ --output ./md/

# Multiple files explicitly
python handwriting2md.py page1.png page2.png summary.pdf --output ./out/

# Lighter/faster model (3B instead of 7B)
python handwriting2md.py note.jpg --model Qwen/Qwen2.5-VL-3B-Instruct
```

## CLI reference

```
usage: handwriting2md [-h] [--output DIR] [--model MODEL_ID] [--dpi DPI] [--quiet]
                      FILE_OR_DIR [FILE_OR_DIR ...]

positional arguments:
  FILE_OR_DIR           Image file(s), PDF file(s), or directory/directories.

options:
  -h, --help            Show this help message and exit.
  --output DIR, -o DIR  Directory to write .md files into.
                        Default: same folder as each input file.
  --model MODEL_ID, -m  HuggingFace model ID.
                        Default: Qwen/Qwen2.5-VL-7B-Instruct
  --dpi DPI             DPI when rendering PDF pages (default: 150).
  --quiet, -q           Suppress progress output.
```

## Docker service

`docker compose up -d --build` runs a service (NVIDIA GPU required) that checks
an input folder every 5 minutes and writes Markdown to `./output`.

- The input folder defaults to `~/Dropbox/RocketBook`; set `HANDWRITING_INPUT`
  to use another one.
- **Input files are deleted after they are transcribed.** Put a copy there if
  you want to keep the original.
- An existing transcription is not overwritten; a duplicate name becomes
  `name (2).md`.
- `docker ps` shows the container as unhealthy if the service loop stalls.
- Image package versions are fixed in `constraints-docker.txt`. To upgrade,
  change the versions there and rebuild. `requirements-cli.lock` records the
  local virtualenv: `pip install -r requirements-cli.lock` recreates it.

## Tests

```bash
python3 -m unittest discover -s tests
```

No GPU, model or extra packages are needed.

## Model options

| Model ID | Size | Speed | Notes |
|---|---|---|---|
| `Qwen/Qwen2.5-VL-7B-Instruct` | ~15 GB | medium | **default** — best accuracy |
| `Qwen/Qwen2.5-VL-3B-Instruct` | ~7 GB | fast | good balance |
| `Qwen/Qwen2.5-VL-72B-Instruct` | ~140 GB | slow | maximum accuracy, needs multi-GPU |

## Hardware requirements

| Backend | Minimum RAM / VRAM | Notes |
|---|---|---|
| Apple Silicon (MPS) | 16 GB unified RAM | Best for M-series Macs |
| CUDA GPU | 16 GB VRAM | Use `--model …-3B` for 8 GB cards |
| CPU | 32 GB RAM | Works, but slow (~5–10 min/page) |

## How it works

1. Images are passed directly to `Qwen2.5-VL` as vision tokens.
2. PDFs are rasterised to PNG (via `pymupdf`) at the requested DPI, then each
   page is processed as an image.
3. The model is prompted with explicit formatting instructions so headings, lists,
   and emphasis in the handwriting are preserved as proper Markdown syntax.
4. Output `.md` files are written with UTF-8 encoding.
