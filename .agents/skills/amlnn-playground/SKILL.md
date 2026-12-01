---
name: amlnn-playground
description: Set up and troubleshoot AMLNN Model Playground on Debian Amlogic boards or PCs connected through nnserver2. Use for board environment setup, PC-to-board inference, MobileNetV2 classification, and Qwen3 demos. Excludes model conversion.
---

# AMLNN Playground

Work from this repository's root. Use the existing CLI and examples as the execution layer. Read the [start guide](../../../docs/get-started.md) ([中文](../../../docs/get-started.zh-CN.md)) for platform details and [nnserver2 guide](../../../docs/nnserver2.md) when the board service needs attention. Model conversion belongs to a separate workflow; do not introduce it into a run or setup request.

## Choose the machine before installing

- Debian aarch64 board: use the published cp310 aarch64 wheel through tools/install-wheel.py. The script creates a Python 3.10 virtual environment with uv or uses an available Python 3.10. Invoke its Python by path; the active shell prompt may show an unrelated LLM or base environment.
- PC (including x86_64 Debian and Windows): install amlnn-link and Pillow into a PC virtual environment. Do not install the board wheel on the PC. Use the board address supplied in the task; socket defaults to port 8308.
- A missing board IP, model, or image path is a real missing input. Discover existing files and settings before requesting it. Do not present placeholder filenames as executable commands.

## Fast paths

Board-side MobileNetV2 classification on a compatible A311Y3 Debian board:

    python3 tools/install-wheel.py vision --with-image
    .venv/bin/python tools/amlnn.py run --model examples/mobilenet/model/mobilenetv2_int8.adla --image examples/mobilenet/input/cat_224x224.jpg

Expected top class for the bundled cat image on the tested board: tabby (class 282). The bundled ADLA and 1001 labels are under examples/mobilenet/model. Add --output /tmp/mobilenetv2-cat.npz only if an output archive is useful. Use --smoke only to test model execution; it does not test classification accuracy. For a preprocessed NumPy tensor, use --input FILE.npy instead of --image.

PC-to-board classification:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install amlnn-link Pillow
    python tools/amlnn.py link classify --transport socket --host BOARD_IP

On Windows, call .venv/Scripts/python.exe instead of activating with source. The classify command uses the same bundled model and labels, uploads and loads that model if absent, and prints Top-5 classes. Use --input IMAGE for another picture. It currently supports socket transport. A same-name board file with a different size must not be overwritten. Run link list only when the user needs a board file inventory; it can print many preloaded models.

Board-side Qwen3 LLM: use a separate Python 3.10 environment and an ADLA compiled for the actual board. First look for an existing model; the example download is about 550 MiB. For the A311Y3 Qwen3 0.6B example, follow the [LLM guide](../../../examples/LLMs/README.zh-CN.md):

    python3 tools/install-wheel.py llm --venv .amlnn/venvs/llm

Then run examples/LLMs/py/simple_chat.py with --model set to the existing ADLA path found on the board. Do not substitute a sample filename without checking that the file exists. Use the /resolve/ model URL in the guide, not its /blob/ page. If the board cannot reach Hugging Face, download on a networked PC and copy the model to the board. Do not run the vision-only amlnn.py run command in an LLM virtual environment.

## Diagnose before retrying

- A local model path must exist. A filename containing a chip name does not prove compatibility. A board response of amlnn_init() Error: not match means that ADLA cannot initialize with the current board/runtime; changing the filename does not repair it.
- The low-level link infer command reports raw payload size. Use link classify or board-side run --image when the user wants a class label. Direct JPEG input to low-level link infer requires OpenCV; the classification paths above use Pillow.
- If socket access fails, check the board IP, port, and nnserver2 status. The service installer does not provide ADLA models. Do not reinstall a running service as a first diagnostic step.
- Keep vision and LLM virtual environments separate when their packages differ. Report the exact Python executable used.

For every actual run, report machine, model path, command, exit status, and observed output. Do not claim a smoke tensor proves classification. Do not publish the bundled board-derived ADLA to a public repository until its owner confirms the build provenance and redistribution terms. Never record board passwords in this skill, configuration, logs, or the repository.
