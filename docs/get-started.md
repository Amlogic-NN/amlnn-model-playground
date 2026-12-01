**English** | [中文](get-started.zh-CN.md)

# From the developer portal to a first model

The [Amlogic AI developer portal](https://amlogic-nn.github.io/) helps you choose a direction. [AMLNN Toolkit](https://github.com/Amlogic-NN/amlnn-toolkit) provides conversion and runtime components. This repository provides runnable examples.

## 1. Choose a goal

| Goal | Start here |
| --- | --- |
| Classify an image from a PC connected to a board | [MobileNetV2 quick classification](#pc-virtual-environment-and-board-classification) |
| Run a vision model directly on Debian | [Debian board classification](#classify-directly-on-the-debian-board) |
| Run a ready-made LLM | [A311Y3 Qwen3 example](../examples/LLMs/README.md) |
| Convert your own model | [Toolkit components](https://github.com/Amlogic-NN/amlnn-toolkit#which-tool-should-i-use) and [platform IDs](mapping.md) |
| Integrate Android/Linux C++ inference | [Toolkit runtime](https://github.com/Amlogic-NN/amlnn-toolkit#repository-structure) and [platform build guide](Platform_compile_guide.md) |

Check the target chip, operating system, and CPU architecture first. An ADLA model must match the chip and runtime. The board wheels below require Debian-compatible aarch64 and Python 3.10. A PC using amlnn-link does not install those board wheels.

## 2. Get a small checkout

The tracked dependency/opencv directory is about 1.66 GiB. A partial clone and sparse checkout fetch only the files needed for these examples:

~~~bash
git clone --depth=1 --filter=blob:none --sparse \
  https://github.com/Amlogic-NN/amlnn-model-playground.git
cd amlnn-model-playground
git sparse-checkout set docs tools examples/mobilenet
~~~

Add other examples with git sparse-checkout add examples/NAME. Model conversion may also need git sparse-checkout add resource. The board Python wheels can be downloaded directly; cloning the Toolkit repository is unnecessary for the Python paths below. Only fetch a platform-specific dependency/opencv subtree when building a C++ example that uses it. See the official [Git clone](https://git-scm.com/docs/git-clone) and [sparse-checkout](https://git-scm.com/docs/git-sparse-checkout) documentation.

## 3. Debian board: install the Python environment

On a Debian-compatible aarch64 board, install uv or provide Python 3.10. The helper creates or reuses .venv, downloads the selected wheel to .amlnn/dist, and installs it into the virtual environment.

~~~bash
python3 tools/install-wheel.py vision --with-image
source .venv/bin/activate
python tools/amlnn.py doctor
~~~

The --with-image option also installs Pillow for the image demo. Debian 12 commonly provides Python 3.11 by default, while these wheels require cp310. If Python 3.10 and uv are both missing, install uv using its [official instructions](https://docs.astral.sh/uv/getting-started/installation/); the helper can then prepare Python 3.10. Use --venv /path/to/venv to select another environment, or --download-only to fetch a wheel without installing it.

| Profile | Purpose | Published wheel |
| --- | --- | --- |
| vision (default) | Board vision inference through amlnnlite | [amlnn_edge_toolkit_lite 1.0.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlnn_edge_toolkit_lite-1.0.0-cp310-cp310-linux_aarch64.whl) |
| llm | Board LLM inference through amlllmlite | [amlllm_edge_toolkit_lite 1.2.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl) |
| full | Complete board toolkit when needed | [amlnn_edge_toolkit 1.0.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_edge_toolkit/amlnn_edge_toolkit-1.0.0-cp310-cp310-linux_aarch64.whl) |

tools/amlnn.py install prefers a matching local wheel in an existing Toolkit checkout and otherwise uses the published URL. tools/install-wheel.py always uses the published URLs above. The full wheel is about 42.9 MB; the vision and LLM lite wheels are each under 0.5 MB. Pillow is an additional package when --with-image is selected.

### Classify directly on the Debian board

This change includes the tested A311Y3 MobileNetV2 ADLA, 1001 labels, and a cat image under examples/mobilenet. Board-side amlnnlite inference does not require nnserver2. Run from the repository root:

~~~bash
python3 tools/install-wheel.py vision --with-image
.venv/bin/python tools/amlnn.py run \
  --model examples/mobilenet/model/mobilenetv2_int8.adla \
  --image examples/mobilenet/input/cat_224x224.jpg \
  --output /tmp/mobilenetv2-cat.npz
~~~

Observed on the A311Y3 Debian aarch64 board:

~~~text
output 0: shape=(1, 1, 1, 1001) dtype=float32
1. tabby (class 282, score 0.3984)
2. Egyptian cat (class 286, score 0.2500)
3. tiger cat (class 283, score 0.1602)
Saved /tmp/mobilenetv2-cat.npz
~~~

Use --image for another picture, --input for an already preprocessed .npy tensor, or --smoke to check only model execution. Those three input options are mutually exclusive. A smoke tensor does not establish classification accuracy. This example code uses Apache License 2.0; see the repository root [LICENSE](../LICENSE). The MobileNetV2 architecture and pre-trained weights were originally sourced from [PyTorch/Torchvision](https://pytorch.org/vision/stable/models.html) under BSD 3-Clause. The bundled ADLA was copied from the tested board; the build record and redistribution terms for this specific file still need confirmation from the model owner before public publication.

## 4. Debian board: quick Qwen3 LLM check (A311Y3)

The LLM wheel and nnserver2 installer do not include an ADLA model. This example uses a ready-made Qwen3 0.6B ADLA for A311Y3, so conversion is unnecessary. Confirm the board has sufficient memory and a compatible runtime.

Download on a networked PC, replacing BOARD_IP with the board's address. In Windows PowerShell, use curl.exe instead of curl:

~~~bash
curl -fL --retry 3 -o Qwen3-0.6B-Q4AM_PB32.adla \
  https://huggingface.co/Amlogic-NN/amlnn-adla-models/resolve/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla
scp Qwen3-0.6B-Q4AM_PB32.adla root@BOARD_IP:/tmp/
~~~

The downloaded file should be 576628328 bytes. The /resolve/ URL returns the model; /blob/ is a web page. If the board can reach Hugging Face, it can download directly to /tmp instead.

On the board, add the small Python example if this is a sparse checkout, then use a separate Python 3.10 environment:

~~~bash
git sparse-checkout add examples/LLMs/py
python3 tools/install-wheel.py llm --venv .amlnn/venvs/llm
.amlnn/venvs/llm/bin/python examples/LLMs/py/simple_chat.py \
  --model /tmp/Qwen3-0.6B-Q4AM_PB32.adla
~~~

Enter a prompt at LLM@Amlogic>>> and type exit to quit. If the model already exists elsewhere on the board, point --model to that actual file. See the [LLM example](../examples/LLMs/README.md) for device and memory checks.

## 5. PC virtual environment and board classification

Use Python 3.10+, [amlnn-link](https://pypi.org/project/amlnn-link/), and Pillow on the PC. Start nnserver2 on the board first; see the [nnserver2 guide](nnserver2.md). Socket transport defaults to port 8308. Replace BOARD_IP with the real board IP.

On Linux or macOS, from the repository root:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install amlnn-link Pillow
python tools/amlnn.py link classify --transport socket --host BOARD_IP
~~~

On Windows PowerShell, call the environment's Python directly:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install amlnn-link Pillow
.\.venv\Scripts\python.exe tools\amlnn.py link classify --transport socket --host BOARD_IP
~~~

The command uses the bundled MobileNetV2 model, labels, and cat image. It prepares an RGB int8 input, uploads and loads the model if absent, and prints the top five classes. The tested cat image had tabby as Top-1; the dog image had Shih-Tzu as Top-1. Pass --input examples/mobilenet/input/dog_224x224.jpg to try the dog image. Scores are dequantized model outputs, not calibrated confidence values. See the [MobileNetV2 example](../examples/mobilenet/README.md#quick-pc-to-board-classification-demo-a311y3).

Use link list only when you need an inventory of the board's files; that board may contain many preloaded ADLA models. Low-level link infer prints payload sizes rather than class labels. It may upload and load a new local ADLA, but refuses to overwrite a same-name file with a different size. A board response of not match means the ADLA cannot initialize with the current runtime. Direct JPEG input to link infer needs opencv-python-headless; link classify uses only Pillow. link classify currently supports socket transport. For USB requirements, see [amlnn-link](https://pypi.org/project/amlnn-link/).

## 6. Use the project Agent Skill

The repository includes the project-level [amlnn-playground Skill](../.agents/skills/amlnn-playground/SKILL.md). Start a new Codex session in this repository and invoke it as $amlnn-playground. It chooses the board-side, PC-to-board, or LLM path and calls the tested CLI.

Example requests:

~~~text
$amlnn-playground Set up the vision environment on this Debian A311Y3 board,
classify the bundled cat image, and report Top-1 and the Python executable.

$amlnn-playground Classify dog_224x224.jpg through BOARD_IP:8308 from this PC.
Check the model path and report the top five classes.

$amlnn-playground Find an existing Qwen3 ADLA on this A311Y3 board,
use a separate Python 3.10 LLM environment, and run one prompt.
~~~

For every real run, the Agent should report the machine, model path, command, exit status, and observed result. It should distinguish missing files, runtime model rejection, missing image dependencies, and an unreachable service. Model conversion is a separate workflow.

For other chips or models, consult the [example index](../README.md#support-list), [performance data](../PERFORMANCE.md), and [Toolkit](https://github.com/Amlogic-NN/amlnn-toolkit).
