[English](get-started.md) | **中文**

# 从开发者门户到第一个模型

[Amlogic AI 开发者门户](https://amlogic-nn.github.io/)帮助选择方向；[AMLNN Toolkit](https://github.com/Amlogic-NN/amlnn-toolkit)提供模型转换和运行 SDK；本模型库提供可运行的示例。

## 1. 选择目标

| 想做什么 | 下一步 |
| --- | --- |
| 在PC主机连板推理CNN  | [MobileNetV2 快速分类](#pc-主机连板mobilenetv2-图片分类) |
| 在板端推理CNN | [MobileNet 示例](../examples/mobilenet/README.zh-CN.md) |
| 在板端推理大模型 | [A311Y3 Qwen3 示例](../examples/LLMs/README.zh-CN.md) |
| 使用PC主机转换自己的模型 | [Toolkit 组件选择](https://github.com/Amlogic-NN/amlnn-toolkit#which-tool-should-i-use) → [模型转换示例](../examples/mobilenet/README.zh-CN.md) → [芯片平台 ID](mapping.md) |
| 板端使用 Android/Linux C++ 推理  | [Toolkit 运行时](https://github.com/Amlogic-NN/amlnn-toolkit#repository-structure) → [平台编译指南](Platform_compile_guide.md) → 对应模型的 C++ 章节 |
| 模型支持列表 | 门户 Model Demos → [支持列表](../README.zh-CN.md#支持列表) → [性能数据](../PERFORMANCE.md) |

## 2. 确认环境

先确认目标芯片、设备操作系统和 CPU 架构。ADLA 模型必须匹配芯片，运行库和工具链必须匹配设备系统与架构。模型转换通常在PC 主机执行，推理在板卡执行。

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
若尚无 uv 或 Python 3.10，先按 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)安装 uv

~~~bash
cd amlnn-model-playground
python3 tools/install-wheel.py vision --with-image  # 视觉模型图片分类
# python3 tools/install-wheel.py llm     # 大模型推理
# python3 tools/install-wheel.py full    # 完整板端工具包，按需安装
source .venv/bin/activate
python tools/amlnn.py doctor
~~~

脚本会通过 uv 准备 Python 3.10。下载与安装可分两步，例如 python3 tools/install-wheel.py vision --download-only；已有其他虚拟环境时用 --venv /path/to/venv 指定。下次使用前运行 source .venv/bin/activate；退出时运行 deactivate。

统一 CLI 使用以下发布包：

| profile | 用途 | wheel |
| --- | --- | --- |
| vision（默认） | 板端视觉模型推理，amlnnlite | [amlnn_edge_toolkit_lite 1.0.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlnn_edge_toolkit_lite-1.0.0-cp310-cp310-linux_aarch64.whl) |
| llm | 板端 LLM 推理，amlllmlite | [amlllm_edge_toolkit_lite 1.2.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl) |
| full | 在 Debian 板端使用完整转换/推理工具包，按需安装 | [amlnn_edge_toolkit 1.0.0](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_edge_toolkit/amlnn_edge_toolkit-1.0.0-cp310-cp310-linux_aarch64.whl) |

已有 Toolkit checkout 时，tools/amlnn.py install 会优先使用其中的本地 wheel；没有本地 wheel 时直接从发布地址安装。下载脚本始终使用上表 wheel 地址；`--with-image` 另外从 Python 包索引安装 Pillow，用于图片分类。完整包约 42.9 MB，视觉和 LLM lite wheel 都小于 0.5 MB。

### 在 Debian 板卡上推理：MobileNetV2 图片分类

确保 A311Y3 MobileNetV2 ADLA、1001 类标签和猫图放在 `examples/mobilenet/` 下。板卡无需连接 nnserver2 即可用 `amlnnlite` 本地推理：

~~~bash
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

换图片使用 `--image /实际路径/图片.jpg`；
若已有预处理好的张量，可改用 `--input /实际路径/input.npy`。
仅检查模型能否执行时用 `--smoke`，它生成中性张量，不产生有意义的分类结果。三种输入参数互斥。

## Debian 板端：Qwen3 大模型快速验证（A311Y3）

先确认板卡芯片是 A311Y3，并留有足够内存。模型为预编译好的ADLA，当前不涉及模型转换。

在联网PC主机上，下载模型并传给板卡（Windows PowerShell 将 `curl` 写为 `curl.exe`）：

~~~bash
curl -fL --retry 3 -o Qwen3-0.6B-Q4AM_PB32.adla \
  https://huggingface.co/Amlogic-NN/amlnn-adla-models/resolve/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla
scp Qwen3-0.6B-Q4AM_PB32.adla root@BOARD_IP:/tmp/
~~~

若板卡本身能访问 Hugging Face，也可在板卡上运行相同的 `curl` 命令，直接保存到 `/tmp/Qwen3-0.6B-Q4AM_PB32.adla`。

在 Debian 板卡上的仓库根目录运行，先git拉取 Python 示例：

~~~bash
git sparse-checkout add examples/LLMs/py
python3 tools/install-wheel.py llm --venv .amlnn/venvs/llm
.amlnn/venvs/llm/bin/python examples/LLMs/py/simple_chat.py \
  --model /tmp/Qwen3-0.6B-Q4AM_PB32.adla
~~~

进入 `LLM@Amlogic>>>` 后输入问题，输入 `exit` 退出。已有模型时直接将 `--model` 指向实际路径即可。

## PC 主机连板：MobileNetV2 图片分类

此流程在 PC 上运行分类脚本，通过 [amlnn-link](https://pypi.org/project/amlnn-link/) 连接 A311Y3 板卡的 nnserver2。PC 需要 Python 3.10+ 和 Pillow，无需安装 aarch64 wheel 或 OpenCV。先按 [nnserver2 安装指南](nnserver2.zh-CN.md)确认板端服务已启动；socket 默认端口为 8308。将命令中的 `BOARD_IP` 换成实际板卡 IP。

首次在 PC 获取示例时运行以下命令；已有本仓库 checkout 可跳过：

~~~bash
git clone --depth=1 --filter=blob:none --sparse https://github.com/Amlogic-NN/amlnn-model-playground.git
cd amlnn-model-playground
git sparse-checkout set docs tools examples/mobilenet
~~~

在 Linux/macOS 的仓库根目录创建虚拟环境并分类：

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install amlnn-link Pillow
python tools/amlnn.py link classify --transport socket --host BOARD_IP
~~~

在 Windows PowerShell 的仓库根目录执行（直接调用虚拟环境的 Python，无需修改脚本执行策略）：

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install amlnn-link Pillow
.\.venv\Scripts\python.exe tools\amlnn.py link classify --transport socket --host BOARD_IP
~~~

`link classify` 默认使用 `examples/mobilenet/model/mobilenetv2_int8.adla`、1001 类标签和猫图。它会将图片处理成模型要求的 RGB `int8` 输入，按需上传和加载 ADLA，并打印 Top-5 类别。这个模型用于 A311Y3；如需用其他板卡，须通过 `--model` 指定与板卡兼容、且输入输出满足此 1001 类分类脚本要求的 ADLA。实测猫图结果：

~~~text
1. tabby (class 282, score 0.3984)
2. Egyptian cat (class 286, score 0.2500)
3. tiger cat (class 283, score 0.1602)
~~~

换成狗图时，在分类命令末尾加 `--input examples/mobilenet/input/dog_224x224.jpg`；实测 Top-1 为 `Shih-Tzu`。分数是模型输出经反量化后的数值，不应当作校准后的置信度。

需要排查连接或查看板端文件时，在上述相同虚拟环境中运行 `python tools/amlnn.py link list --transport socket --host BOARD_IP`；Windows 将 `python` 换成 `.\.venv\Scripts\python.exe`。底层 `link infer` 返回原始输出，不负责给出类别。`link classify` 目前只支持 socket；USB 可用于 `link list` 和 `link infer --transport usb`，并需满足 [amlnn-link 的 USB 客户端要求](https://pypi.org/project/amlnn-link/)。

### amlnn-link 原生命令速览

上述 `tools/amlnn.py link classify` 是本仓库提供的图片分类封装。若要直接操作 nnserver2，可在同一个 PC 虚拟环境中调用 [amlnn-link 原生 CLI](https://pypi.org/project/amlnn-link/)：

~~~bash
python -m amlnn_link BOARD_IP 8308 sdk_version
python -m amlnn_link BOARD_IP 8308 list
python -m amlnn_link BOARD_IP 8308 load examples/mobilenet/model/mobilenetv2_int8.adla
~~~

| 子命令 | 用途 |
| --- | --- |
| `sdk_version` | 查看板端 NNSDK/ADLA 版本，先确认客户端能连通。 |
| `list` | 列出板端文件和模型；板端可能预置了很多模型。 |
| `upload MODEL.adla` | 只上传本地模型文件。 |
| `load MODEL.adla` | 加载模型；板端缺少该文件时会先上传。 |
| `infer MODEL.adla INPUT.npy` | 对已加载模型运行底层推理，`INPUT.npy` 必须是符合模型输入形状与类型的预处理张量；输出不是类别名称。 |
| `unload MODEL.adla` | 不再使用模型时卸载。 |

例如已有合适的 `INPUT.npy` 时，先 `load` 再运行 `infer`；直接对未加载模型执行 `infer` 可能报找不到模型。图片分类使用上面的 `link classify`，它负责图片预处理、加载模型和类别映射。Windows PowerShell 将示例开头的 `python` 换成 `.\.venv\Scripts\python.exe`。USB 连接可用 `python -m amlnn_link --transport usb list`；具体依赖和 `--dma` 选项见 [amlnn-link 发布说明](https://pypi.org/project/amlnn-link/)。

## 给 Agent 的调用方式

仓库提供项目级 [amlnn-playground Skill](../.agents/skills/amlnn-playground/SKILL.md)。在此仓库开启新的 Codex 会话后，可直接使用 `$amlnn-playground`；它会先判断当前是 Debian 板卡还是 PC，再调用已有 CLI，不另写传输协议或推理运行时。

**Codex 连板示例：** [打开 Codex](https://chatgpt.com/codex/)，在桌面端选择本仓库的本地目录并新建会话；确认 PC 可以访问板卡后，粘贴下面的任务提示，把 `BOARD_IP` 换成实际 IP。Codex 会使用仓库内的 Skill 和 CLI。

可直接向 Agent 提出具体任务，例如：

~~~text
$amlnn-playground 用 BOARD_IP:8308 从 PC 连板分类 dog_224x224.jpg；
先检查连接和模型路径，报告前五名类别。

$amlnn-playground 在这块 Debian A311Y3 板上配置视觉虚拟环境，
用仓库猫图运行 MobileNetV2，报告 Top-1 类别和实际 Python 路径。

$amlnn-playground 检查板端是否已有适配 A311Y3 的 Qwen3 ADLA，
复用或配置独立的 LLM Python 3.10 环境，运行一轮问答。
~~~

### DeepSeek Harness 连板示例

在能访问板卡的 PC 上安装 Node.js，并从本仓库根目录启动 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)：

~~~bash
npx @deepseek-ai/dsh web
~~~

打开命令输出的本地 Web UI 地址（默认 `http://127.0.0.1:3080`）。在 **Settings → Models** 配置模型与 API key，再通过 **Choose workspace** 选择本仓库目录。Harness 会读取项目的 `.agents/skills/amlnn-playground/SKILL.md`；在新会话中输入：

~~~text
/amlnn-playground 用 BOARD_IP:8308 从这台 PC 连板分类
examples/mobilenet/input/dog_224x224.jpg；先检查 nnserver2 连通性，
使用仓库的 tools/amlnn.py link classify，报告 Top-5 类别和实际命令。
~~~

将 `BOARD_IP` 换成实际板卡 IP。Harness 使用 `/amlnn-playground` 调用 Skill；上面的 Codex 示例使用 `$amlnn-playground`。运行步骤和 Skill 发现方式见 [Harness 使用指南](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/index.md)及 [Skill 文档](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/skills.md)。

Agent 的具体行为：板端视觉用 `install-wheel.py vision --with-image` 和 `amlnn.py run --image`；PC 连板用 `amlnn.py link classify`，返回类别而非只有 payload 长度；LLM 使用独立环境和 `examples/LLMs/py/simple_chat.py`。它只在用户需要文件清单时运行 `link list`，并区分模型不存在、板卡运行时拒绝 ADLA、缺少图片依赖和服务未连通等失败。执行结果应包含机器、模型路径、实际命令、退出码和可观察输出。模型转换由另一条工作流负责。

## 4. 完成首次运行

- **视觉模型：** 先运行上文的 `link classify` 查看现成 MobileNetV2 的类别；需要其他芯片或模型时，再按 [MobileNet 示例](../examples/mobilenet/README.zh-CN.md)准备对应 ADLA。
- **大模型：** 按 [A311Y3 Qwen3 示例](../examples/LLMs/README.zh-CN.md)下载已编译的 ADLA 模型，可跳过转换；先确认板卡、可用内存和 LLMSDK。

选择 C++ 时，先按[平台编译指南](Platform_compile_guide.md)准备 Android NDK 或与板卡 Release 匹配的 Linux 工具链，再执行示例中的构建和部署命令。

## 5. 找下一个模型

在[支持列表](../README.zh-CN.md#支持列表)选择模型，在[性能数据](../PERFORMANCE.md)评估芯片。集成自己的应用时回到 [Toolkit](https://github.com/Amlogic-NN/amlnn-toolkit) 选择 Python 或 C/C++ SDK。

文档分工：本页负责从入口到首次运行的顺序；平台指南负责通用工具链；示例 README 负责模型特有的转换、输入输出及运行命令。
