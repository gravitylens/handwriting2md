#!/usr/bin/env python3
"""
handwriting2md — Convert handwritten images/PDFs to Markdown using Qwen2.5-VL.

Usage:
  handwriting2md image.jpg
  handwriting2md scan.pdf
  handwriting2md ./notes/               # batch: all images in folder
  handwriting2md *.png --output ./out/  # explicit output directory
  handwriting2md image.jpg --model Qwen/Qwen2.5-VL-3B-Instruct  # lighter model
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

# Reduce CUDA memory fragmentation — must be set before torch is imported
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# ── image extensions we recognise ────────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".gif"}
PDF_EXT = ".pdf"

# mlx-community quantized models run natively on Apple Silicon (fast)
# Use --backend transformers to force the original HuggingFace path
DEFAULT_MODEL_MLX = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
DEFAULT_MODEL_TRANSFORMERS = "Qwen/Qwen2.5-VL-7B-Instruct"

# Auto-select backend: mlx on macOS, transformers everywhere else
_ON_MACOS = sys.platform == "darwin"
DEFAULT_BACKEND = "mlx" if _ON_MACOS else "transformers"
DEFAULT_MODEL = DEFAULT_MODEL_MLX if _ON_MACOS else DEFAULT_MODEL_TRANSFORMERS

SYSTEM_PROMPT = (
    "You are an expert transcriptionist. "
    "Carefully read the handwritten text in the image and transcribe it exactly. "
    "Preserve the structure of the original as much as possible using Markdown: "
    "use headings (#, ##) when the writer used larger/underlined titles, "
    "use bullet lists (- ) for listed items, use **bold** for circled or starred words, "
    "use > for indented/quoted passages, and use --- for clear page separators. "
    "Do NOT add any commentary, explanations, or preamble—output only the transcribed Markdown text."
)


# ─────────────────────────────────────────────────────────────────────────────
# MLX backend (Apple Silicon — fast)
# ─────────────────────────────────────────────────────────────────────────────

_mlx_model = None
_mlx_processor = None
_mlx_config = None


def _load_mlx(model_id: str, verbose: bool = True):
    global _mlx_model, _mlx_processor, _mlx_config
    if _mlx_model is not None:
        return _mlx_model, _mlx_processor, _mlx_config

    try:
        from mlx_vlm import load
        from mlx_vlm.utils import load_config
    except ImportError:
        print(
            "ERROR: mlx-vlm not installed.\n"
            "Run:  pip install mlx-vlm",
            file=sys.stderr,
        )
        sys.exit(1)

    if verbose:
        print(f"[handwriting2md] Loading model '{model_id}' via MLX …")
        print("  (First run downloads ~4 GB — subsequent runs use the local cache.)\n")

    _mlx_model, _mlx_processor = load(model_id)
    _mlx_config = load_config(model_id)
    return _mlx_model, _mlx_processor, _mlx_config


def _transcribe_mlx(image_path: Path, model_id: str) -> str:
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor, config = _load_mlx(model_id)

    # Build a simple user prompt — mlx-vlm handles chat templating internally
    user_prompt = (
        SYSTEM_PROMPT
        + "\n\nPlease transcribe all the handwritten text in this image to Markdown."
    )

    prompt = apply_chat_template(
        processor,
        config,
        user_prompt,
        num_images=1,
    )

    # generate() returns GenerationResult (newer mlx-vlm) or str (older)
    result = generate(
        model,
        processor,
        prompt,
        str(image_path.resolve()),
        max_tokens=4096,
        temp=0.0,
        verbose=False,
    )
    text = result.text if hasattr(result, "text") else str(result)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Transformers backend (CUDA / CPU fallback)
# ─────────────────────────────────────────────────────────────────────────────

_hf_model = None
_hf_processor = None


def _load_hf(model_id: str, verbose: bool = True, quantize: str | None = None):
    global _hf_model, _hf_processor
    if _hf_model is not None:
        return _hf_model, _hf_processor

    try:
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    except ImportError:
        print(
            "ERROR: transformers / torch not installed.\n"
            "Run:  pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "mps" if (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ) else "cpu"

    # Build optional BitsAndBytes quantization config (CUDA only)
    bnb_config = None
    if quantize and device == "cuda":
        try:
            from transformers import BitsAndBytesConfig
            if quantize == "4bit":
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            elif quantize == "8bit":
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        except ImportError:
            print("WARNING: bitsandbytes not installed — ignoring --quantize.", file=sys.stderr)
    elif quantize and device != "cuda":
        print(f"WARNING: --quantize is only supported on CUDA, ignoring on {device.upper()}.", file=sys.stderr)

    # Use Flash Attention 2 on CUDA if available (free ~2x speedup on Ampere+)
    attn_impl = "eager"
    if device == "cuda":
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except ImportError:
            pass

    if verbose:
        quant_note = f" [{quantize}]" if bnb_config else ""
        attn_note = " + FlashAttn2" if attn_impl == "flash_attention_2" else ""
        print(f"[handwriting2md] Loading model '{model_id}'{quant_note} on {device.upper()}{attn_note} …")
        print("  (First run downloads model weights — subsequent runs use the local cache.)\n")

    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    load_kwargs = dict(
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    )
    if bnb_config:
        load_kwargs["quantization_config"] = bnb_config
        load_kwargs["device_map"] = "auto"  # bitsandbytes needs device_map=auto
    elif device != "mps":
        load_kwargs["device_map"] = device

    _hf_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    if device == "mps" and not bnb_config:
        _hf_model = _hf_model.to("mps")
    _hf_model.eval()

    # max_pixels caps the vision encoder resolution; 768*28*28 ≈ 602 k px
    # which fits comfortably in ~12 GB VRAM for both the 3B and 7B models.
    _hf_processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28,
    )
    return _hf_model, _hf_processor


def _transcribe_hf(image_path: Path, model_id: str, quantize: str | None = None) -> str:
    import torch
    from qwen_vl_utils import process_vision_info

    model, processor = _load_hf(model_id, quantize=quantize)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": f"file://{image_path.resolve()}"},
            {"type": "text", "text": "Please transcribe all the handwritten text in this image to Markdown."},
        ]},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt")
    inputs = inputs.to(next(model.parameters()).device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False)

    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0].strip()


# ─────────────────────────────────────────────────────────────────────────────
# Unified entry point
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_image(
    image_path: Path,
    model_id: str,
    backend: str = "mlx",
    quantize: str | None = None,
) -> str:
    """Return Markdown transcription of a single handwritten image."""
    if backend == "mlx":
        return _transcribe_mlx(image_path, model_id)
    return _transcribe_hf(image_path, model_id, quantize=quantize)


# ─────────────────────────────────────────────────────────────────────────────
# PDF → images
# ─────────────────────────────────────────────────────────────────────────────

def pdf_to_images(pdf_path: Path, dpi: int = 200) -> list[Path]:
    """
    Convert each page of a PDF to a temporary PNG, return the file paths.
    Requires either pymupdf (preferred, pure-Python) or pdf2image+poppler.
    """
    tmp_dir = pdf_path.parent / f".{pdf_path.stem}_pages"
    tmp_dir.mkdir(exist_ok=True)

    # Try pymupdf first (pip install pymupdf, no extra binaries needed)
    try:
        import fitz  # pymupdf

        doc = fitz.open(str(pdf_path))
        page_paths = []
        for i, page in enumerate(doc):
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            out_path = tmp_dir / f"page_{i + 1:04d}.png"
            pix.save(str(out_path))
            page_paths.append(out_path)
        doc.close()
        return page_paths

    except ImportError:
        pass

    # Fallback: pdf2image (requires poppler)
    try:
        from pdf2image import convert_from_path

        images = convert_from_path(str(pdf_path), dpi=dpi)
        page_paths = []
        for i, img in enumerate(images):
            out_path = tmp_dir / f"page_{i + 1:04d}.png"
            img.save(str(out_path), "PNG")
            page_paths.append(out_path)
        return page_paths

    except ImportError:
        print(
            "ERROR: PDF support requires either 'pymupdf' or 'pdf2image + poppler'.\n"
            "Install with:  pip install pymupdf",
            file=sys.stderr,
        )
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Filename & content helpers
# ─────────────────────────────────────────────────────────────────────────────

def parse_filename_tags(stem: str) -> tuple[str, list[str]]:
    """
    Extract [Tag] tokens from a filename stem.
    'Handwriting Test [AI] [Work]' → ('Handwriting Test', ['AI', 'Work'])
    """
    tags = re.findall(r'\[([^\]]+)\]', stem)
    clean = re.sub(r'\s*\[[^\]]+\]', '', stem).strip()
    return clean, tags


# Date patterns to try, from most to least specific
_DATE_PATTERNS = [
    # ISO: 2026-02-28
    (r'\b(\d{4}-\d{2}-\d{2})\b', '%Y-%m-%d',    lambda m: m.group(1)),
    # M/D/YY or M/D/YYYY
    (r'\b(\d{1,2}/\d{1,2}/\d{2,4})\b', None,    lambda m: _normalise_slash_date(m.group(1))),
    # Month D, YYYY  e.g. "February 28, 2026"
    (r'\b([A-Z][a-z]+ \d{1,2},? \d{4})\b', None, lambda m: _normalise_word_date(m.group(1))),
]


def _normalise_slash_date(s: str) -> str:
    """Convert M/D/YY or M/D/YYYY to YYYY-MM-DD."""
    from datetime import datetime
    for fmt in ('%m/%d/%Y', '%m/%d/%y'):
        try:
            return datetime.strptime(s, fmt).strftime('%Y-%m-%d')
        except ValueError:
            pass
    return s


def _normalise_word_date(s: str) -> str:
    """Convert 'February 28, 2026' or 'February 28 2026' to YYYY-MM-DD."""
    from datetime import datetime
    s = re.sub(r',', '', s)
    for fmt in ('%B %d %Y', '%b %d %Y'):
        try:
            return datetime.strptime(s, fmt).strftime('%Y-%m-%d')
        except ValueError:
            pass
    return s


def extract_date(text: str) -> str | None:
    """Return the first recognisable date in `text` as YYYY-MM-DD, or None."""
    for pattern, _, extractor in _DATE_PATTERNS:
        m = re.search(pattern, text)
        if m:
            return extractor(m)
    return None


def build_frontmatter(date: str | None, tags: list[str]) -> str:
    """Return a YAML frontmatter block (including fences) or '' if nothing to add."""
    lines: list[str] = []
    if date:
        lines.append(f'date: {date}')
    if tags:
        tag_list = ', '.join(f'"{t}"' for t in tags)
        lines.append(f'tags: [{tag_list}]')
    if not lines:
        return ''
    return '---\n' + '\n'.join(lines) + '\n---\n\n'


# ─────────────────────────────────────────────────────────────────────────────
# Processing helpers
# ─────────────────────────────────────────────────────────────────────────────

def process_image_file(
    image_path: Path,
    output_dir: Path | None,
    model_id: str,
    verbose: bool,
    backend: str = DEFAULT_BACKEND,
    quantize: str | None = None,
) -> Path:
    """Transcribe one image and write <stem>.md.  Returns the output path."""
    clean_stem, tags = parse_filename_tags(image_path.stem)
    out_dir = output_dir if output_dir else image_path.parent
    out_path = out_dir / (clean_stem + ".md")

    if verbose:
        print(f"  ✦ {image_path.name} → {out_path.relative_to(Path.cwd()) if out_path.is_relative_to(Path.cwd()) else out_path}")

    t0 = time.time()
    markdown = transcribe_image(image_path, model_id, backend=backend, quantize=quantize)
    elapsed = time.time() - t0

    date = extract_date(markdown)
    frontmatter = build_frontmatter(date, tags)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(frontmatter + markdown, encoding="utf-8")

    if verbose:
        print(f"    done in {elapsed:.1f}s  ({len(markdown.splitlines())} lines)")

    return out_path


def process_pdf_file(
    pdf_path: Path,
    output_dir: Path | None,
    model_id: str,
    verbose: bool,
    backend: str = DEFAULT_BACKEND,
    quantize: str | None = None,
    dpi: int = 150,
) -> Path:
    """Convert PDF pages to images, transcribe each, combine into one .md file."""
    if verbose:
        print(f"  ✦ {pdf_path.name} (PDF) — extracting pages …")

    page_paths = pdf_to_images(pdf_path, dpi=dpi)

    if verbose:
        print(f"    {len(page_paths)} page(s) found")

    sections: list[str] = []
    for i, page_path in enumerate(page_paths, 1):
        if verbose:
            print(f"    page {i}/{len(page_paths)} …", end=" ", flush=True)
        t0 = time.time()
        md = transcribe_image(page_path, model_id, backend=backend, quantize=quantize)
        elapsed = time.time() - t0
        if verbose:
            print(f"{elapsed:.1f}s")
        sections.append(md)

    combined = "\n\n---\n\n".join(sections)

    clean_stem, tags = parse_filename_tags(pdf_path.stem)
    date = extract_date(combined)
    frontmatter = build_frontmatter(date, tags)

    out_dir = output_dir if output_dir else pdf_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (clean_stem + ".md")
    out_path.write_text(frontmatter + combined, encoding="utf-8")

    if verbose:
        print(f"    ✓ written → {out_path}")

    # Clean up temp images
    import shutil
    tmp_dir = pdf_path.parent / f".{pdf_path.stem}_pages"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    return out_path


def collect_inputs(paths: list[str]) -> tuple[list[Path], list[Path]]:
    """
    Expand a list of CLI path arguments into (image_files, pdf_files).
    Directories are scanned recursively for supported files.
    """
    images: list[Path] = []
    pdfs: list[Path] = []

    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    if child.suffix.lower() in IMAGE_EXTS:
                        images.append(child)
                    elif child.suffix.lower() == PDF_EXT:
                        pdfs.append(child)
        elif p.is_file():
            if p.suffix.lower() in IMAGE_EXTS:
                images.append(p)
            elif p.suffix.lower() == PDF_EXT:
                pdfs.append(p)
        else:
            # glob pattern already expanded by shell, or file not found
            print(f"WARNING: '{raw}' not found or unsupported — skipping.", file=sys.stderr)

    return images, pdfs


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="handwriting2md",
        description=(
            "Convert handwritten images / PDFs to Markdown files "
            "using Qwen2.5-VL on HuggingFace."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  handwriting2md note.jpg
  handwriting2md lecture.pdf
  handwriting2md ./scans/              # all images in folder
  handwriting2md *.png --output ./md/  # custom output directory
  handwriting2md note.jpg --model mlx-community/Qwen2.5-VL-3B-Instruct-4bit  # smaller/faster
  handwriting2md note.jpg --backend transformers  # use HuggingFace transformers (CUDA)
        """,
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        metavar="FILE_OR_DIR",
        help="Image file(s), PDF file(s), or directory/directories to process.",
    )
    parser.add_argument(
        "--output", "-o",
        metavar="DIR",
        default=None,
        help="Directory to write .md files into (default: same folder as input).",
    )
    parser.add_argument(
        "--model", "-m",
        metavar="MODEL_ID",
        default=DEFAULT_MODEL,
        help=f"HuggingFace model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="DPI when rendering PDF pages to images (default: 150).",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["mlx", "transformers"],
        default=DEFAULT_BACKEND,
        help=(
            f"Inference backend (default: '{DEFAULT_BACKEND}'). "
            "'mlx' = Apple Silicon via MLX; 'transformers' = HuggingFace (CUDA/CPU)."
        ),
    )
    parser.add_argument(
        "--quantize",
        choices=["4bit", "8bit"],
        default=None,
        help=(
            "Quantize the model with bitsandbytes (transformers backend + CUDA only). "
            "4bit fits the 7B model in ~5 GB VRAM; 8bit in ~8 GB. "
            "Requires: pip install bitsandbytes"
        ),
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output.",
    )

    args = parser.parse_args()

    # Auto-select model default based on backend if user didn't pass --model explicitly
    if args.model == DEFAULT_MODEL_MLX and args.backend == "transformers":
        args.model = DEFAULT_MODEL_TRANSFORMERS
    elif args.model == DEFAULT_MODEL_TRANSFORMERS and args.backend == "mlx":
        args.model = DEFAULT_MODEL_MLX

    output_dir = Path(args.output) if args.output else None
    verbose = not args.quiet

    images, pdfs = collect_inputs(args.inputs)
    total = len(images) + len(pdfs)

    if total == 0:
        print("No supported files found. Supported: " + ", ".join(sorted(IMAGE_EXTS | {PDF_EXT})))
        sys.exit(1)

    if verbose:
        print(
            f"\n[handwriting2md] {total} file(s) to process "
            f"({len(images)} image(s), {len(pdfs)} PDF(s))\n"
        )

    outputs: list[Path] = []

    for img_path in images:
        out = process_image_file(img_path, output_dir, args.model, verbose,
                                 backend=args.backend, quantize=args.quantize)
        outputs.append(out)

    for pdf_path in pdfs:
        out = process_pdf_file(pdf_path, output_dir, args.model, verbose,
                               backend=args.backend, quantize=args.quantize, dpi=args.dpi)
        outputs.append(out)

    if verbose:
        print(f"\n✓ Done. {len(outputs)} Markdown file(s) written.")
        for p in outputs:
            try:
                rel = p.relative_to(Path.cwd())
            except ValueError:
                rel = p
            print(f"  {rel}")


if __name__ == "__main__":
    main()
