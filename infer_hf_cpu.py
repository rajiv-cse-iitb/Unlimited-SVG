import argparse
import os
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Optional
from xml.etree import ElementTree

from PIL import Image, ImageOps


MODEL_NAME = "baidu/Unlimited-SVG"
MODEL_PATH = Path(
    os.environ.get(
        "UNLIMITED_SVG_MODEL_PATH",
        "models/unlimited-svg",
    )
)
DEFAULT_LLAMA_CLI = os.environ.get(
    "LLAMA_MTMD_CLI",
    "llama-mtmd-cli",
)


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def find_gguf_files(model_path, input_size=2048):
    """Find the decoder and multimodal projector in a local GGUF directory."""
    files = list(model_path.glob("*.gguf")) + list(model_path.glob("*.gguf*"))
    files = list(dict.fromkeys(files))
    projectors = [p for p in files if "mmproj" in p.name.lower()]
    projector = next(
        (
            p
            for p in projectors
            if f"-{input_size}-" in p.name and p.name.endswith(".gguf")
        ),
        None,
    )
    if projector is None and input_size == 2048:
        projector = next(
            (
                p
                for p in projectors
                if p.name == "mmproj-Unlimited-SVG-2048-F16.gguf"
            ),
            None,
        )
    if projector is None and input_size == 2048:
        projector = next(
            (p for p in projectors if p.name == "mmproj-Unlimited-SVG-F16.gguf"),
            None,
        )
    decoder = next((p for p in files if "mmproj" not in p.name.lower()), None)
    if decoder is None or projector is None:
        raise FileNotFoundError(
            f"Expected a decoder GGUF and an mmproj GGUF in {model_path}. "
            "For example: Unlimited-SVG-Q8_0.gguf and mmproj-Unlimited-SVG-F16.gguf."
        )
    return decoder, projector


def run_gguf(model_path, image_path, input_size, max_new_tokens, llama_cli, on_event=None):
    """Run a local GGUF through llama.cpp's multimodal CLI."""
    decoder, projector = find_gguf_files(model_path, input_size)
    executable = shutil.which(llama_cli) or llama_cli
    command = [
        executable,
        "-m",
        str(decoder),
        "--mmproj",
        str(projector),
        "--image",
        str(image_path),
        "-p",
        " SVG:",
        "--chat-template",
        "deepseek-ocr",
        "--temp",
        "0",
        "-n",
        str(max_new_tokens),
        "-c",
        "16384",
    ]
    print(f"Loading local GGUF with {executable}...", flush=True)
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Could not find {llama_cli}. Install/build llama.cpp and pass its "
            "path with --llama-cli."
        ) from exc

    output = []
    character_count = 0
    assert process.stdout is not None
    while True:
        chunk = process.stdout.read(1)
        if not chunk:
            break
        output.append(chunk)
        character_count += len(chunk)
        if on_event:
            on_event({"type": "text", "text": chunk, "characters": character_count})
        print(
            f"\rGenerating SVG: {character_count} characters",
            end="",
            file=sys.stderr,
            flush=True,
        )
    return_code = process.wait()
    print(file=sys.stderr)
    if return_code:
        raise RuntimeError(f"llama.cpp exited with status {return_code}")
    return "".join(output)


def load_torch_model(model_path, max_new_tokens, on_event=None):
    """Load a local Transformers/Safetensors model on CPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from transformers.generation.streamers import BaseStreamer

    class ProgressStreamer(BaseStreamer):
        """Count generated tokens without retaining the generated text in memory."""

        def __init__(self, total, tokenizer):
            self.total = total
            self.tokenizer = tokenizer
            self.count = 0
            self._prompt_seen = False

        def put(self, value):
            # Transformers sends the complete prompt once before decoding starts.
            if not self._prompt_seen:
                self._prompt_seen = True
                return
            if isinstance(value, torch.Tensor):
                self.count += value.shape[-1] if value.ndim else 1
            else:
                self.count += 1
            if on_event:
                ids = value.flatten().tolist() if isinstance(value, torch.Tensor) else value
                on_event({
                    "type": "text",
                    "text": self.tokenizer.decode(ids, skip_special_tokens=False),
                    "tokens": self.count,
                })
                on_event({"type": "progress", "tokens": self.count, "total": self.total})
            suffix = f"/{self.total}" if self.total else ""
            print(f"\rGenerating SVG: {self.count}{suffix} tokens", end="", flush=True)

        def end(self):
            print(file=sys.stderr)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    ).eval().to("cpu")

    original_generate = model.generate

    def generate(*args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=max_new_tokens,
            no_repeat_ngram_size=0,
            do_sample=False,
            repetition_penalty=1,
            streamer=ProgressStreamer(max_new_tokens, tokenizer),
        )
        return original_generate(*args, **kwargs)

    model.generate = generate
    return model, tokenizer, torch


def infer_image(
    image_path,
    output_prefix,
    max_new_tokens=30000,
    input_size=512,
    model_path=MODEL_PATH,
    llama_cli=DEFAULT_LLAMA_CLI,
    on_event: Optional[Callable[[dict], None]] = None,
):
    """Run the CPU inference core and return (svg, raw_model_output).

    ``on_event`` is optional and receives small dictionaries while generation is
    running. The CLI remains unchanged when it is omitted.
    """
    image_path = Path(image_path)
    output_prefix = Path(output_prefix)
    model_path = Path(model_path).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local model directory not found: {model_path}")

    is_gguf = any(".gguf" in p.name.lower() for p in model_path.iterdir())
    if is_gguf:
        try:
            find_gguf_files(model_path, input_size)
        except FileNotFoundError:
            if input_size != 2048:
                input_size = 2048
                if on_event:
                    on_event({"type": "status", "message": "Using the available 2048px projector."})
            else:
                raise

    with TemporaryDirectory() as directory:
        prepared = Path(directory) / "input.png"
        with Image.open(image_path) as image:
            ImageOps.pad(
                flatten_alpha(ImageOps.exif_transpose(image)),
                (input_size, input_size),
                method=Image.Resampling.BICUBIC,
                color=(127, 127, 127),
            ).save(prepared)

        if on_event:
            on_event({"type": "status", "message": f"Starting CPU inference at {input_size}x{input_size}..."})
        if is_gguf:
            raw = run_gguf(model_path, prepared, input_size, max_new_tokens, llama_cli, on_event)
        else:
            model, tokenizer, torch = load_torch_model(model_path, max_new_tokens, on_event)
            with torch.inference_mode(), cpu_cuda_compatibility():
                raw = model.infer(
                    tokenizer,
                    prompt="<image> SVG:",
                    image_file=str(prepared),
                    output_path=directory,
                    base_size=input_size,
                    image_size=input_size,
                    crop_mode=False,
                    eval_mode=True,
                )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_prefix.with_suffix(".txt")
    raw_path.write_text(raw, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL | re.IGNORECASE)
    if match is None:
        # Preserve whatever SVG the decoder produced before it stopped. This is
        # useful for inspection/recovery even when it is not XML-complete.
        start = re.search(r"<svg\b", raw, re.IGNORECASE)
        if start:
            partial = raw[start.start():]
            last_end = partial.rfind(">")
            if last_end >= 0:
                partial = partial[: last_end + 1]
            if not re.search(r"</svg>\s*$", partial, re.IGNORECASE):
                partial += "\n</svg>"
            output_prefix.with_suffix(".partial.svg").write_text(partial, encoding="utf-8")
        if re.search(r"<svg\b", raw, re.IGNORECASE):
            raise RuntimeError(
                f"Incomplete SVG: generation likely reached max_new_tokens={max_new_tokens}. "
                f"Increase the token limit (up to 50000). Raw output: {raw_path}."
            )
        raise RuntimeError(f"No complete <svg>...</svg> document was generated. See {raw_path}.")
    svg = match.group()
    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        output_prefix.with_suffix(".partial.svg").write_text(svg, encoding="utf-8")
        raise RuntimeError(f"Generated SVG is malformed; partial SVG was saved. See {raw_path}.") from exc
    output_prefix.with_suffix(".svg").write_text(svg, encoding="utf-8")
    if on_event:
        on_event({"type": "complete", "svg": svg, "characters": len(raw)})
    return svg, raw


@contextmanager
def cpu_cuda_compatibility():
    """Make the bundled model helper's hard-coded `.cuda()` calls CPU-safe."""
    import torch

    original_cuda = torch.Tensor.cuda

    def to_cpu(self, *args, **kwargs):
        return self.to(device="cpu")

    torch.Tensor.cuda = to_cpu
    try:
        yield
    finally:
        torch.Tensor.cuda = original_cuda


def main():
    parser = argparse.ArgumentParser(description="Run Unlimited-SVG inference on CPU.")
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("output-cpu"),
        help="Output path prefix (default: output-cpu)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=30000,
        help="Maximum SVG tokens to generate (default: 30000; lower this if RAM is limited)",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        choices=(512, 640, 1024, 2048),
        default=512,
        help="Square image size passed to the model (default: 2048; 512 uses much less RAM)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help=f"Local model directory (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--llama-cli",
        default=DEFAULT_LLAMA_CLI,
        help=f"llama.cpp multimodal executable for GGUF models (default: {DEFAULT_LLAMA_CLI})",
    )
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    infer_image(
        args.image,
        args.output_prefix,
        max_new_tokens=args.max_new_tokens,
        input_size=args.input_size,
        model_path=args.model_path,
        llama_cli=args.llama_cli,
    )
    print(f"Wrote {args.output_prefix.with_suffix('.svg')} and {args.output_prefix.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
