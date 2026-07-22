# Installation

Run commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
bash scripts/get_pretrained_models.sh
```

Mamba 2.3.2 currently requires TileLang 0.1.8. This repository pins
`apache-tvm-ffi==0.1.11`; TVM-FFI 0.1.12 is incompatible with that TileLang release and prevents
pytest collection during class registration. Do not relax the pin without rerunning import and
collection tests.

The project builds a CUDA extension for forward warping. The CUDA toolkit configured in
`pyproject.toml` must be compatible with the installed PyTorch build and NVIDIA driver.

After changing PyTorch, CUDA, or compiler versions, rebuild the editable installation so the
extension is not loaded against an incompatible PyTorch ABI:

```bash
source .venv/bin/activate
python -m pip install --no-build-isolation --force-reinstall -e '.[dev]'
```

Verify imports before starting a long precompute:

```bash
source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python -c 'from warping.warp import ForwardWarp; print(ForwardWarp)'
```

For exact environment diagnosis, also record:

```bash
nvidia-smi
python -m pip freeze
```
