<div align="center">

<img src="assets/logo.png" width="40%" alt="Baidu Inc." />

</div>

<hr>

<h1 align="center">Unlimited SVG </h1>

Project repository: [github.com/rajiv-cse-iitb/Unlimited-SVG](https://github.com/rajiv-cse-iitb/Unlimited-SVG)

<div align="center">
  <a href="https://github.com/rajiv-cse-iitb/Unlimited-SVG">
    <img alt="GitHub" src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" />
  </a>
  <a href="https://huggingface.co/rkv1990/Unlimited-SVG">
    <img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107?color=ffc107&logoColor=white" />
  </a>
  <a href="https://Unlimited-SVG.github.io" target="_blank">
    <img alt="Blog" src="https://img.shields.io/badge/Blog-Unlimited--SVG-5B5BD6?logo=gitbook&logoColor=white" />
  </a>
  <a href="https://x.com/Baidu_Inc" target="_blank">
    <img alt="Twitter Follow" src="https://img.shields.io/badge/Twitter-Baidu Inc.-white?logo=x&logoColor=white" />
  </a>
</div>

<h3 align="center">Unlimited SVG Works: Trace On — Projection of Visual Worlds into SVG-Anything.</h3>

<div align="center">


<img src="assets/unlimited-svg-case-studies.gif" width="100%" alt="Unlimited-SVG case studies" />

</div>


## Overview

Generating a complete SVG for a complex image often exceeds 10,000 tokens—a long-context regime where large models quickly become slow and prohibitive. Built on DeepSeek-OCR, Unlimited SVG breaks this bottleneck from both ends.

On the input side, DeepEncoder compresses an entire 2048 × 2048 image into just 1024 vision tokens while preserving fine details such as small text, thin strokes, and exact spatial coordinates—dramatically shrinking the visual prefix before decoding even begins.

On the decoding side, its mixture-of-experts (MoE) architecture activates only ~0.5B parameters per token. Minimal visual prefix meets sparse active compute: Unlimited SVG sustains real-time generation well past 10,000 tokens—making long-horizon, complex SVG conversion practical on a compact, locally deployable model rather than relying on heavy frontier APIs like GPT-6.2 Astra, Claude Fable 5.2 and Gemini 4 Argon.

## Inference

Run from the repository root on x86-64 Linux with `uv`, a compatible NVIDIA
driver, and a free BF16-capable GPU. Use the Hugging Face model `rkv1990/Unlimited-SVG`, which supports
2048 × 2048 global inference. Both examples use `ImageOps.pad` to resize
the long edge to 2048 pixels while preserving the aspect ratio, then center
the image on a gray **2048 × 2048** canvas without tiling. Transparent pixels
are composited onto white first, so images with alpha do not turn black.

### Temperature

Both examples run greedily by default (`do_sample=False` in Transformers,
`temperature=0` in vLLM) for deterministic output. Tune the sampling
temperature to the image type:

- **CAD, diagrams, charts, and other images that need exact detail
  consistency**: keep the temperature low (e.g., `0–0.3`) to preserve
  precise geometry and text.
- **Natural scenes and photos**: raise the temperature (e.g., `0.5–0.8`) to
  avoid repetitive loops and encourage more varied strokes.

To sample with Transformers, pass `do_sample=True` and a `temperature`
instead of the greedy override above; with vLLM, set `temperature` in the
request.

### Transformers

Install dependencies.

```bash
uv venv .venv-svg-hf --python 3.12
uv pip install --python .venv-svg-hf/bin/python \
  torch==2.6.0 torchvision==0.21.0 transformers==4.46.3 tokenizers==0.20.3 \
  safetensors==0.8.0 pillow==13.0.0 einops==0.8.2 addict==2.4.0 \
  easydict==1.14 accelerate==1.16.0 requests==2.34.2 \
  huggingface_hub==0.36.0
```

The same pinned environment is available in `requirements-hf.txt`.

Save the following code as `infer_hf.py`.

```python
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

model_name = "rkv1990/Unlimited-SVG"
image_path = sys.argv[1]


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


model_path = snapshot_download(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
options = {"low_cpu_mem_usage": True}
weights = list(Path(model_path).glob("model*.safetensors"))
if len(weights) == 1:
    with safe_open(weights[0], framework="pt", device="cpu") as shard:
        metadata = shard.metadata()
    if metadata is None:
        options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

model = AutoModel.from_pretrained(
    model_path, trust_remote_code=True, use_safetensors=True,
    torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
).eval().cuda()
original_generate = model.generate

def generate(*args, **kwargs):
    kwargs.pop("temperature", None)
    kwargs.update(max_new_tokens=30000, no_repeat_ngram_size=0,
                  do_sample=False, repetition_penalty=1)
    return original_generate(*args, **kwargs)

model.generate = generate
with TemporaryDirectory() as directory:
    prepared = Path(directory) / "input.png"
    with Image.open(image_path) as image:
        ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
            method=Image.Resampling.BICUBIC, color=(127, 127, 127),
        ).save(prepared)
    with torch.inference_mode():
        raw = model.infer(
            tokenizer, prompt="<image> SVG:", image_file=str(prepared),
            output_path=directory, base_size=2048, image_size=2048,
            crop_mode=False, eval_mode=True,
        )

Path("output.txt").write_text(raw, encoding="utf-8")
match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
if match is None:
    raise RuntimeError("Incomplete SVG. See output.txt.")
svg = match.group()
ElementTree.fromstring(svg)
Path("output.svg").write_text(svg, encoding="utf-8")
```

```bash
CUDA_VISIBLE_DEVICES=0 .venv-svg-hf/bin/python infer_hf.py /path/to/image.png
```

The first run downloads the model weights from Hugging Face and stores them in
the local Hugging Face cache. Subsequent runs reuse the cached files.

### Local web UI (CPU)

`infer_hf_cpu.py` is also available through a small local web app. It keeps the
same CPU model path and preprocessing, accepts an uploaded image, streams token
output and progress over Server-Sent Events, previews the finished SVG, and
provides a download link.

![Unlimited SVG local CPU web UI](screenshot.png)

The web UI requires x86-64 Linux, Python 3.12, `uv`, a local model directory,
and enough RAM for the selected model and canvas size. When using GGUF weights,
install `llama-mtmd-cli` from llama.cpp and keep it on `PATH`.

Install the web-only dependencies into the CPU environment and start it from
the repository root:

```bash
uv venv .venv-svg-hf --python 3.12
uv pip install --python .venv-svg-hf/bin/python -r requirements-hf.txt
uv pip install --python .venv-svg-hf/bin/python -r requirements-web.txt
.venv-svg-hf/bin/uvicorn web_app:app --host 127.0.0.1 --port 8000
```

If the model is stored outside the default `models/unlimited-svg` directory,
set `UNLIMITED_SVG_MODEL_PATH`. For a non-standard llama.cpp executable, set
`LLAMA_MTMD_CLI` to its path:

```bash
export UNLIMITED_SVG_MODEL_PATH=/path/to/unlimited-svg
export LLAMA_MTMD_CLI=/path/to/llama-mtmd-cli
```

The repository targets Python 3.12 (`.python-version`). The complete pinned
Transformers and vLLM environments are listed in `requirements-hf.txt` and
`requirements-vllm.txt`.

Open http://127.0.0.1:8000. Set `UNLIMITED_SVG_MODEL_PATH` if the local model is
stored somewhere other than the default path. The live preview interval can be
set to 5, 10, 15, or 30 seconds. The size selector is the square model canvas
size; the downloaded SVG remains resolution-independent. If generation stops
before `</svg>`, the web UI keeps a downloadable `unlimited-svg.partial.svg`
and offers a retry with a larger token budget. This is a restart with more
tokens; the current llama.cpp/Transformers path does not support token-level
resume from a partially decoded sequence.

The supported canvas sizes are 512, 640, 1024, and 2048 pixels. The server
binds to localhost by default; if you expose it on a local network, use
`--host 0.0.0.0` with appropriate firewall and access controls. Uploaded files
and generated job files are stored in a temporary directory. If generation
stops before producing a complete SVG, the UI may offer a retry with a larger
token budget.

### vLLM

Install dependencies.

```bash
uv venv .venv-svg-vllm --python 3.12
uv pip install --python .venv-svg-vllm/bin/python \
  vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 \
  openai==3.60.0 pillow==13.0.0
```

Set the server image processor to 2048 × 2048 without tiling.

```bash
.venv-svg-vllm/bin/python - <<'PY'
import re
import sysconfig
from pathlib import Path

path = Path(sysconfig.get_path("purelib")) / "vllm/transformers_utils/processors/deepseek_ocr.py"
source = path.read_text()
for name, value in {"BASE_SIZE": 2048, "IMAGE_SIZE": 2048, "CROP_MODE": False}.items():
    source, count = re.subn(rf"^{name} = .+$", f"{name} = {value}", source, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Cannot configure {name}")
temporary = path.with_suffix(".py.tmp")
temporary.write_text(source)
temporary.replace(path)
PY
```

Start the server in a terminal.

```bash
VLLM_CUDNN_LIB="$PWD/.venv-svg-vllm/lib/python3.12/site-packages/nvidia/cudnn/lib"
LD_LIBRARY_PATH="$VLLM_CUDNN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  CUDA_VISIBLE_DEVICES=0 VLLM_USE_V2_MODEL_RUNNER=0 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 \
  .venv-svg-vllm/bin/vllm serve rkv1990/Unlimited-SVG \
  --served-model-name Unlimited-SVG --trust-remote-code \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":1}' --max-model-len 32768 --max-num-seqs 1 \
  --gpu-memory-utilization 0.8 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --host 127.0.0.1 --port 10000
```

Save the following code as `infer_vllm.py`.

```python
import base64
import io
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

from openai import OpenAI
from PIL import Image, ImageOps


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


buffer = io.BytesIO()
with Image.open(sys.argv[1]) as image:
    ImageOps.pad(
        flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
        method=Image.Resampling.BICUBIC, color=(127, 127, 127),
    ).save(buffer, format="PNG")
url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
client = OpenAI(base_url="http://127.0.0.1:10000/v1", api_key="EMPTY", timeout=6000)
raw_path = Path("output-vllm.txt")
with client.chat.completions.create(
    model="Unlimited-SVG",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "<image> SVG:"},
    ]}],
    temperature=0, top_p=1, max_tokens=30000, stream=True,
    extra_body={"top_k": 0, "repetition_penalty": 1},
) as stream, raw_path.open("w", encoding="utf-8") as output:
    for chunk in stream:
        if chunk.choices:
            output.write(chunk.choices[0].delta.content or "")

match = re.search(r"<svg\b.*?</svg>", raw_path.read_text(encoding="utf-8"), re.DOTALL)
if match is None:
    raise RuntimeError("Incomplete SVG. See output-vllm.txt.")
svg = match.group()
ElementTree.fromstring(svg)
Path("output-vllm.svg").write_text(svg, encoding="utf-8")
```

Run inference in a second terminal once the server is ready.

```bash
.venv-svg-vllm/bin/python infer_vllm.py /path/to/image.png
```

