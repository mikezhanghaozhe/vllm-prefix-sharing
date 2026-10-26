# vLLM Environment Setup

Changes from the handout's install command:
- **Python 3.12 venv:** vLLM at this commit supports Python 3.9–3.12 ([installation.rst L13](https://github.com/vllm-project/vllm/blob/94d545a1a18e20ea8763a6760194589b8a3c9065/docs/source/getting_started/installation.rst#L13)), and `torch==2.5.1` has no Python 3.13 builds. `uv pip install` also needs an active venv.
- **`transformers==4.47.1` (recommended):** vLLM only requires `transformers >= 4.45.2`, so you'd get 5.x, which disables its PyTorch support with torch 2.5.1. 4.47.1 dates from the same time as this commit.

Run from the repo root (the folder containing `setup.py`):

```bash
# repo at commit 94d545a
uv venv --python 3.12 --seed             # If you don't have uv installed, first run: brew install uv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
VLLM_USE_PRECOMPILED=1 uv pip install --editable .
uv pip install "transformers==4.47.1"
python -c "import vllm; print(vllm.__version__)"
```
