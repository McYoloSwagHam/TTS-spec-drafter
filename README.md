# Breeze-spec

This repository contains the logic for the [blogpost](https://mcyoloswagham.github.io/breeze-spec/), here is a little guide of what the files do:

breeze_tts.py           - This is just the breeze_tts inference logic extracted to be standalone.
spec_inference.py       - This is inference code that implemented spec decoding and adds the drafter model.
backbone_cache.ipynb    - The code to generate the training examples/cache for the drafter training loop, there are some comments.
claude_drafter.ipynb    - The notebook to actually train the depth decoder drafter, requires the backbone cache, there are some comments in the code explaining a bit of whats going on.
depth_drafter_model     - The drafter model weights in bf16. The weights are stored with git LFS.

## Installation

Made for Apple Silicon Macs (MLX). Requires Python 3.9+ and MLX 0.24+. Install the Python packages with `pip install -r requirements.txt`.

To run the notebooks, you also need Jupyter installed.

Download the model weights ([mlx-community/Breeze-TTS-2-mlx](https://huggingface.co/mlx-community/Breeze-TTS-2-mlx)) into `./Breeze-TTS-2-mlx`

you can also download the weights with the huggingface CLI

```
pip install -U huggingface_hub && hf download mlx-community/Breeze-TTS-2-mlx --local-dir Breeze-TTS-2-mlx
```

## Usage

assuming the model weights are located in the same folder, you can run the full system with speculative decoding like the below, more options listed with `--help`:

python3 spec_inference.py -o output.wav --text "Your Text you want to generate"


