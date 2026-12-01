[English](get-started.md) | **中文**

# 从开发者门户到第一个模型

[Amlogic AI 开发者门户](https://amlogic-nn.github.io/)帮助选择方向；[AMLNN Toolkit](https://github.com/Amlogic-NN/amlnn-toolkit)提供模型转换和运行 SDK；本模型库提供可运行的示例。

## 1. 选择目标

| 想做什么 | 下一步 |
| --- | --- |
| PC 连板查看视觉分类结果 | [MobileNetV2 快速分类](#pc-侧虚拟环境与连板分类) |
| 板端运行其他视觉模型 | [MobileNet 示例](../examples/mobilenet/README.zh-CN.md) |
| 跑现成大模型 | [A311Y3 Qwen3 示例](../examples/LLMs/README.zh-CN.md) |
| 转换自己的模型 | [Toolkit 组件选择](https://github.com/Amlogic-NN/amlnn-toolkit#which-tool-should-i-use) → [模型转换示例](../examples/mobilenet/README.zh-CN.md) → [芯片平台 ID](mapping.md) |
| 集成 Android/Linux C++ 推理 | [Toolkit 运行时](https://github.com/Amlogic-NN/amlnn-toolkit#repository-structure) → [平台编译指南](Platform_compile_guide.md) → 对应模型的 C++ 章节 |
| 比较芯片和模型 | 门户 Model Demos → [支持列表](../README.zh-CN.md#支持列表) → [性能数据](../PERFORMANCE.md) |

## 2. 确认环境

先确认目标芯片、设备操作系统和 CPU 架构。ADLA 模型必须匹配芯片，运行库和工具链必须匹配设备系统与架构。模型转换通常在主机执行，推理在板卡执行。

| 接口 | Toolkit 组件 |
| --- | --- |
| 模型转换、量化、编译 | amlnn_toolkit |
| 板卡 Python 视觉模型推理 | amlnn_toolkit_lite/amlnn_edge_toolkit_lite |
| 板卡 Python 大模型推理 | amlnn_toolkit_lite/amlllm_edge_toolkit_lite |
| Android/Linux C++ 视觉模型推理 | amlnn_runtime/nn_runtime |
| Android/Linux C++ 大模型推理 | amlnn_runtime/llm_runtime |

各组件支持的系统和安装包以 [Toolkit README](https://github.com/Amlogic-NN/amlnn-toolkit) 为准。

## 3. 轻量获取代码和 SDK

本仓库已提交的 dependency/opencv 约 1.66 GiB。首次使用建议按需克隆：Git 只获取需要检出的文件内容，先跳过 OpenCV 和其他示例。

~~~bash
git clone --depth=1 --filter=blob:none --sparse \
  https://github.com/Amlogic-NN/amlnn-model-playground.git
cd amlnn-model-playground
git sparse-checkout set docs tools examples/mobilenet
~~~

需要其他模型时运行 git sparse-checkout add examples/模型目录；需要模型转换用的校准资源时运行 git sparse-checkout add resource。PC 只使用 amlnn-link 时，甚至可以只运行 git sparse-checkout set docs tools。

## Debian 板端：一条命令下载并安装 wheel

在 Debian aarch64 板卡上执行。系统需有 uv，或已安装 Python 3.10；脚本会创建/复用本仓库的 .venv、下载选中的 wheel 到 .amlnn/dist，再安装进该虚拟环境。**无需克隆 Toolkit。**

~~~bash
cd amlnn-model-playground
python3 tools/install-wheel.py vision --with-image  # 视觉模型图片分类
# python3 tools/install-wheel.py llm     # 大模型推理
# python3 tools/install-wheel.py full    # 完整板端工具包，按需安装
source .venv/bin/activate
python tools/amlnn.py doctor
~~~

Debian 12 默认 Python 3.11，而这些 wheel 使用 cp310。若尚无 uv 或 Python 3.10，先按 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)安装 uv；脚本会通过 uv 准备 Python 3.10。下载与安装可分两步，例如 python3 tools/install-wheel.py vision --download-only；已有其他虚拟环境时用 --venv /path/to/venv 指定。下次使用前运行 source .venv/bin/activate；退出时运行 deactivate。

统一 CLI 使用以下发布包。之前提供的前两个 vision 链接是同一个地址：

| profile | 用途 | wheel |
| --- | --- | --- |
| vision（默认） | 板端视觉模型推理，amlnnlite | [amlnn_edge_toolkit_lite 1.0.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlnn_edge_toolkit_lite-1.0.0-cp310-cp310-linux_aarch64.whl) |
| llm | 板端 LLM 推理，amlllmlite | [amlllm_edge_toolkit_lite 1.2.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl) |
| full | 在 Debian 板端使用完整转换/推理工具包，按需安装 | [amlnn_edge_toolkit 1.0.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_edge_toolkit/amlnn_edge_toolkit-1.0.0-cp310-cp310-linux_aarch64.whl) |

已有 Toolkit checkout 时，tools/amlnn.py install 会优先使用其中的本地 wheel；没有本地 wheel 时直接从发布地址安装。下载脚本始终使用上表 wheel 地址；`--with-image` 另外从 Python 包索引安装 Pillow，用于图片分类。完整包约 42.9 MB，视觉和 LLM lite wheel 都小于 0.5 MB。

### 在 Debian 板卡上直接分类

本次变更把已实测的 A311Y3 MobileNetV2 ADLA、1001 类标签和猫图放在 `examples/mobilenet/` 下。板卡无需连接 nnserver2 即可用 `amlnnlite` 本地推理；只需 vision wheel 和用于图片解码的 Pillow。若此前只装了 LLM wheel，请单独创建或使用视觉环境：

~~~bash
python3 tools/install-wheel.py vision --with-image
.venv/bin/python tools/amlnn.py run \
  --model examples/mobilenet/model/mobilenetv2_int8.adla \
  --image examples/mobilenet/input/cat_224x224.jpg \
  --output /tmp/mobilenetv2-cat.npz
~~~

在 A311Y3 Debian aarch64 板卡上实测输出为：

~~~text
output 0: shape=(1, 1, 1, 1001) dtype=float32
1. tabby (class 282, score 0.3984)
2. Egyptian cat (class 286, score 0.2500)
3. tiger cat (class 283, score 0.1602)
Saved /tmp/mobilenetv2-cat.npz
~~~

换图片使用 `--image /实际路径/图片.jpg`；若已有预处理好的张量，可改用 `--input /实际路径/input.npy`。仅检查模型能否执行时用 `--smoke`，它生成中性张量，**不产生有意义的分类结果**。三种输入参数互斥。本示例代码采用 Apache License 2.0，见仓库根目录 [LICENSE](../LICENSE)。MobileNetV2 架构与预训练权重最初来自 [PyTorch/Torchvision](https://pytorch.org/vision/stable/models.html)，采用 BSD 3-Clause License。模型文件目前已放进工作区；这份具体 ADLA 的编译记录和再分发条款仍需模型负责人在公开推送前确认。Android、Yocto 和 Linux C++ 构建可继续使用 `doctor --mode` 与 `build` 子命令。

## Debian 板端：Qwen3 大模型快速验证（A311Y3）

先确认板卡芯片是 A311Y3，并留有足够内存。模型由发布方提供，`amlllm` wheel 和 nnserver2 安装脚本都不会附带 ADLA；本流程不需要克隆 Toolkit，也不涉及模型转换。

在**联网 PC**上下载模型并传给板卡（Windows PowerShell 将 `curl` 写为 `curl.exe`）：

~~~bash
curl -fL --retry 3 -o Qwen3-0.6B-Q4AM_PB32.adla \
  https://huggingface.co/Amlogic-NN/amlnn-adla-models/resolve/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla
scp Qwen3-0.6B-Q4AM_PB32.adla root@BOARD_IP:/tmp/
~~~

下载得到的 ADLA 应为 `576628328` 字节。地址中的 `/resolve/` 返回文件，用户提供的 `/blob/` 地址是浏览页面。若板卡本身能访问 Hugging Face，也可在板卡上运行相同的 `curl` 命令，直接保存到 `/tmp/Qwen3-0.6B-Q4AM_PB32.adla`。

在 **Debian 板卡**上的仓库根目录运行；如果按上文做了稀疏检出，先加入轻量 Python 示例：

~~~bash
git sparse-checkout add examples/LLMs/py
python3 tools/install-wheel.py llm --venv .amlnn/venvs/llm
.amlnn/venvs/llm/bin/python examples/LLMs/py/simple_chat.py \
  --model /tmp/Qwen3-0.6B-Q4AM_PB32.adla
~~~

进入 `LLM@Amlogic>>>` 后输入问题，输入 `exit` 退出。已有模型时直接将 `--model` 指向实际路径即可。

## PC 侧虚拟环境与连板分类

PC 使用 Python 3.10+、[amlnn-link](https://pypi.org/project/amlnn-link/) 和 Pillow。将下面的 `BOARD_IP` 替换为实际板卡 IP；板端运行 nnserver2，socket 默认端口为 8308。PC 无需安装 aarch64 wheel，也无需检出大型 OpenCV 目录。按[板端 nnserver2 安装指南](nnserver2.zh-CN.md)确认服务已启动。

Linux/macOS，在仓库根目录运行：

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install amlnn-link Pillow
python tools/amlnn.py link classify --transport socket --host BOARD_IP
~~~

Windows PowerShell（直接使用虚拟环境的 Python，无需修改执行策略）：

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install amlnn-link Pillow
.\.venv\Scripts\python.exe tools\amlnn.py link classify --transport socket --host BOARD_IP
~~~

`classify` 默认使用本次变更放入 `examples/mobilenet/model/mobilenetv2_int8.adla` 的模型、`imagenet_labels_1001.txt` 和猫图。它按模型输入量化参数生成 RGB `int8` 张量，自动检查、上传和加载模型，再打印 Top-5 类别。实测 A311Y3 Debian 板卡的输出：

~~~text
1. tabby (class 282, score 0.3984)
2. Egyptian cat (class 286, score 0.2500)
3. tiger cat (class 283, score 0.1602)
~~~

换图片可加 `--input examples/mobilenet/input/dog_224x224.jpg`；实测狗图 Top-1 为 `Shih-Tzu`。分数是模型输出经量化参数还原的数值，不应当作校准后的置信度。预置 ADLA 的原始编译记录和再分发条款仍需模型负责人确认，公开发布本次变更前应核实；详见 [MobileNetV2 分类示例](../examples/mobilenet/README.zh-CN.md#快速体验pc-连-a311y3-板卡分类)。

需要查看板端文件列表时再运行 `python tools/amlnn.py link list --transport socket --host BOARD_IP`。底层 `link infer` 仅打印输出字节数。传本地新 ADLA 时会按需上传和加载；若同名文件大小不同会拒绝覆盖，若板端返回 `not match` 则说明该文件在当前运行时无法初始化。直接把 JPG 传给底层 `infer` 需要额外的 `opencv-python-headless`，分类命令只依赖 Pillow。

USB 连板可用 `link list` / `link infer --transport usb`；`link classify` 目前支持 socket。Linux USB 还需 libusb 与设备权限，Windows USB 需 WinUSB 绑定，详见 [amlnn-link](https://pypi.org/project/amlnn-link/)。Toolkit 原有 PC 模式使用 ADB + nnserver；amlnn-link 使用 nnserver2 的 socket/USB 协议，客户端与板端服务须配套。

## 给 Agent 的调用方式

仓库提供项目级 [amlnn-playground Skill](../.agents/skills/amlnn-playground/SKILL.md)。在此仓库开启新的 Codex 会话后，可直接使用 `$amlnn-playground`；它会先判断当前是 Debian 板卡还是 PC，再调用已有 CLI，不另写传输协议或推理运行时。

可直接向 Agent 提出具体任务，例如：

~~~text
$amlnn-playground 在这块 Debian A311Y3 板上配置视觉虚拟环境，
用仓库猫图运行 MobileNetV2，报告 Top-1 类别和实际 Python 路径。

$amlnn-playground 用 BOARD_IP:8308 从 PC 连板分类 dog_224x224.jpg；
先检查连接和模型路径，报告前五名类别。

$amlnn-playground 检查板端是否已有适配 A311Y3 的 Qwen3 ADLA，
复用或配置独立的 LLM Python 3.10 环境，运行一轮问答。
~~~

Agent 的具体行为：板端视觉用 `install-wheel.py vision --with-image` 和 `amlnn.py run --image`；PC 连板用 `amlnn.py link classify`，返回类别而非只有 payload 长度；LLM 使用独立环境和 `examples/LLMs/py/simple_chat.py`。它只在用户需要文件清单时运行 `link list`，并区分模型不存在、板卡运行时拒绝 ADLA、缺少图片依赖和服务未连通等失败。执行结果应包含机器、模型路径、实际命令、退出码和可观察输出。模型转换由另一条工作流负责。

## 4. 完成首次运行

- **视觉模型：** 先运行上文的 `link classify` 查看现成 MobileNetV2 的类别；需要其他芯片或模型时，再按 [MobileNet 示例](../examples/mobilenet/README.zh-CN.md)准备对应 ADLA。
- **大模型：** 按 [A311Y3 Qwen3 示例](../examples/LLMs/README.zh-CN.md)下载已编译的 ADLA 模型，可跳过转换；先确认板卡、可用内存和 LLMSDK。

选择 C++ 时，先按[平台编译指南](Platform_compile_guide.md)准备 Android NDK 或与板卡 Release 匹配的 Linux 工具链，再执行示例中的构建和部署命令。

## 5. 找下一个模型

在[支持列表](../README.zh-CN.md#支持列表)选择模型，在[性能数据](../PERFORMANCE.md)评估芯片。集成自己的应用时回到 [Toolkit](https://github.com/Amlogic-NN/amlnn-toolkit) 选择 Python 或 C/C++ SDK。

文档分工：本页负责从入口到首次运行的顺序；平台指南负责通用工具链；示例 README 负责模型特有的转换、输入输出及运行命令。
