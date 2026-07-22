Setup and installation:
```shell
# Ensure proper nvidia drivers are installed
sudo apt-get install -y cuda-drivers
sudo apt-get -y install cuda-toolkit-13-2

# Create and activate the venv.
python3 -m venv .venv
source .venv/bin/activate

# Fetch pretrained models (installs in /checkpoints)
source scripts/get_pretrained_models.sh

# Pre-install the build system and PyTorch binaries.
pip install scikit-build-core --pre torch torchvision --extra-index-url https://download.pytorch.org/whl/nightly/cu130 -U

# Compile and install the local package in editable mode.
pip install --no-build-isolation -U --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 -e ".[dev]"
```

```shell
# To delete venv for reinstall
rm -rf .venv/

# When reinstalling video mamba / other specific packages
pip install --force-reinstall --no-deps "video-mamba @ git+https://github.com/tannerhoalst/VideoMamba@main"
```
