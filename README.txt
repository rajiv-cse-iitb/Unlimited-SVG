Unlimited SVG - Local Web Server
================================

This repository includes a small local web UI for running the CPU inference
worker and converting an uploaded image into an editable SVG.

Project repository: https://github.com/rajiv-cse-iitb/Unlimited-SVG

Requirements
------------

- x86-64 Linux
- Python 3.12 (the repository includes a `.python-version` file)
- uv
- A local copy of the model weights, or a Hugging Face model directory
- `llama-mtmd-cli` from llama.cpp on `PATH` when using GGUF weights
- Enough RAM for the selected model format and canvas size

Install
-------

From the repository root, create or reuse the project environment and install
the web dependencies:

    uv venv .venv-svg-hf --python 3.12
    uv pip install --python .venv-svg-hf/bin/python -r requirements-hf.txt
    uv pip install --python .venv-svg-hf/bin/python -r requirements-web.txt

The CPU inference code supports the local model directory configured by
UNLIMITED_SVG_MODEL_PATH. If that variable is not set, the worker looks for
the model under `models/unlimited-svg`. For example:

    export UNLIMITED_SVG_MODEL_PATH=/path/to/unlimited-svg

When using the GGUF weights, install/build llama.cpp and make sure its
`llama-mtmd-cli` executable is on `PATH`. To use a non-standard location:

    export LLAMA_MTMD_CLI=/path/to/llama-mtmd-cli

Start the web server
--------------------

Run this command from the repository root:

    .venv-svg-hf/bin/uvicorn web_app:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000 in a browser. Drop in an image, choose the model
canvas size, and watch the generated SVG arrive live. When generation
finishes, use the Download SVG button to save the editable output.

Useful options
--------------

- The supported canvas sizes are 512, 640, 1024, and 2048 pixels.
- The web server binds to localhost only by default.
- To make it reachable on the local network, use --host 0.0.0.0 and apply
  appropriate firewall and access controls.
- Uploaded files and generated job files are stored in a temporary directory.

Troubleshooting
---------------

- If the server cannot find the model, set UNLIMITED_SVG_MODEL_PATH to the
  directory containing the downloaded model files.
- If the server cannot find `llama-mtmd-cli`, install llama.cpp or set
  LLAMA_MTMD_CLI to the executable path.
- A 512-pixel canvas uses substantially less memory than larger sizes.
- If generation stops before producing a complete SVG, the UI may offer a
  retry with a larger token budget.

The model weights are hosted separately from this source repository.

Reproducibility
---------------

- `requirements-hf.txt` pins the Transformers and CPU fallback dependencies.
- `requirements-web.txt` pins the FastAPI web-server dependencies.
- `requirements-vllm.txt` pins the vLLM inference dependencies.
- `.python-version` records the expected Python version.
- Keep model weights outside the Git repository and point to them with
  UNLIMITED_SVG_MODEL_PATH.
