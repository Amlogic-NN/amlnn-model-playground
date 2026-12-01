[EN](README.md) | **中文**

# 在 A311Y3 上运行 Qwen3 大模型示例

本文使用 `Qwen3-0.6B-Q4AM_PB32.adla` 在 A311Y3 设备上运行对话示例。先准备模型和 SDK，再按自己的环境阅读 Linux C++、Linux Python 或 Android C++ 部分。Linux 示例已在 A311Y3 Debian aarch64 板卡上实测；Android 部分给出相同模型的构建和部署命令。

## 准备模型和 SDK

需要本仓库、匹配的 LLMSDK，以及为**目标芯片型号**编译的 ADLA 模型。以下示例统一使用 A311Y3。这里的 `.gguf` 文件不能代替 `.adla` 文件。

| 文件或参考资料 | 链接 |
| :--- | :--- |
| A311Y3 可直接运行的 Qwen3 0.6B 模型 | [模型下载页面](https://huggingface.co/Amlogic-NN/amlnn-adla-models/blob/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla) |
| C++ 头文件和 `libllmsdk.so` | [LLMSDK](https://github.com/Amlogic-NN/amlnn-toolkit/tree/main/amlnn_runtime/llm_runtime/llmsdk) |
| Python 3.10 aarch64 安装包 | [Python wheel 目录](https://github.com/Amlogic-NN/amlnn-toolkit/tree/main/amlnn_toolkit_lite/amlllm_edge_toolkit_lite/whl/aarch64) |
| 将自己的模型转换为 ADLA | [amlnn_toolkit 模型转换参考文档](https://github.com/Amlogic-NN/amlnn-toolkit/blob/main/amlnn_toolkit/readme_cn.md) |
| Android NDK 和其它编译器配置 | [平台交叉编译指南](../../docs/Platform_compile_guide.md) |

模型转换文档用于制作自己的 `.adla` 文件。**本示例已有编译好的模型，可以跳过转换。** SDK 仓库当前的 Qwen 转换示例尚未提供完整的转换流程。

在**主机**上的 `amlnn-model-playground` 仓库根目录运行以下命令。把 SDK 放在本仓库旁边，再下载模型：

```bash
git clone https://github.com/Amlogic-NN/amlnn-toolkit.git ../amlnn-toolkit
mkdir -p examples/LLMs/model
curl -fL -o examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla \
  https://huggingface.co/Amlogic-NN/amlnn-adla-models/resolve/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla
ls -lh examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla
```

如果 `../amlnn-toolkit` 已存在，请跳过 `git clone`。命令中的 `/resolve/` 地址下载实际模型文件；`/blob/` 地址打开的是网页。实测模型文件大小为 576,628,328 字节。

## 运行前检查设备

在 Linux 板卡上确认芯片是 A311Y3，并检查可用内存：

```bash
tr '\0' '\n' </proc/device-tree/compatible | grep -i a311y3
free -h
```

Android 设备可用 `adb shell cat /proc/device-tree/compatible` 和 `adb shell cat /proc/meminfo` 检查型号与内存。在实测的 A311Y3 Linux 板卡上，模型初始化报告约需 1.5 GB 内存。可用内存仅 1.28 GB 时初始化失败；6.6 GiB 时成功。还需要兼容的 NPU 驱动和运行时；实测环境为 LLMSDK 1.2.0、LIBADLA 2.0.2。

## 在 Linux 板卡上运行 C++

在**主机仓库根目录**运行以下命令。先把示例 IP 换成板卡 IP，再传源码和模型：

```bash
BOARD_IP=192.0.2.1  # 改成你的板卡 IP
ssh root@"$BOARD_IP" 'mkdir -p /tmp/llm-demo'
scp examples/LLMs/cpp/main.cpp root@"$BOARD_IP":/tmp/llm-demo/
scp examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla root@"$BOARD_IP":/tmp/llm-demo/
ssh root@"$BOARD_IP"
```

在**板卡**上，如果不知道 LLMSDK 头文件和 Linux 动态库位置，先查找：

```bash
find /root /opt /usr/local -name llmsdk.h -o -name libllmsdk.so 2>/dev/null
```

把下面两个路径设为文件所在目录。动态库必须与板卡的 Linux 环境匹配。然后编译并运行：

```bash
cd /tmp/llm-demo
LLMSDK_INCLUDE_DIR=/path/to/llmsdk/include
LLMSDK_LIBRARY_DIR=/path/to/llmsdk/lib64

g++ -std=c++17 -O2 -I"$LLMSDK_INCLUDE_DIR" main.cpp \
  -L"$LLMSDK_LIBRARY_DIR" -Wl,-rpath,"$LLMSDK_LIBRARY_DIR" \
  -lllmsdk -pthread -o LLM_demo
./LLM_demo Qwen3-0.6B-Q4AM_PB32.adla
```

输入问题并按 Enter；输入 `exit` 退出。实测板卡上的 C++ 示例成功回答了 `What is 1+1?`，答案为 `2`。

## 在 Linux 板卡上运行 Python

提供的 wheel 要求 **aarch64 上的 Python 3.10**。在主机上把脚本、模型和 wheel 传到板卡（同样替换 `BOARD_IP`）：

```bash
BOARD_IP=192.0.2.1  # 改成你的板卡 IP
ssh root@"$BOARD_IP" 'mkdir -p /tmp/llm-demo'
scp examples/LLMs/py/simple_chat.py root@"$BOARD_IP":/tmp/llm-demo/
scp examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla root@"$BOARD_IP":/tmp/llm-demo/
scp ../amlnn-toolkit/amlnn_toolkit_lite/amlllm_edge_toolkit_lite/whl/aarch64/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl root@"$BOARD_IP":/tmp/llm-demo/
ssh root@"$BOARD_IP"
```

如果板卡尚未安装 `uv`，请先按[官方安装指南](https://docs.astral.sh/uv/getting-started/installation/)安装。然后创建可重复使用的 Python 3.10 环境，安装 wheel 并启动对话：

```bash
uv python install 3.10
uv venv --python 3.10 /root/.venvs/amlllm-310
uv pip install --python /root/.venvs/amlllm-310/bin/python \
  /tmp/llm-demo/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl
/root/.venvs/amlllm-310/bin/python /tmp/llm-demo/simple_chat.py \
  --model /tmp/llm-demo/Qwen3-0.6B-Q4AM_PB32.adla
```

在 Python 3.10.22 的实测中，示例不传 `--model-type`，连续回答三个问题并正常退出。下方日志保留了每轮结果。在对话提示符下输入 `new_talk` 可清空会话，输入 `exit` 可退出；`break` 在两次提示词之间处理。运行 `/root/.venvs/amlllm-310/bin/python /tmp/llm-demo/simple_chat.py --help` 可查看采样参数。

## 在 Android 上运行 C++

在安装 Android NDK r25c 的 **Linux 主机**上，先参考 [NDK 配置指南](../../docs/Platform_compile_guide.md#21-android-system-install-and-configure-ndk)。然后从仓库根目录编译并传输文件：

```bash
export ANDROID_NDK_PATH=/path/to/android-ndk-r25c
cd examples/LLMs/cpp
./build-android.sh
adb devices
adb push build/android/LLM_demo /data/local/tmp/
adb push ../model/Qwen3-0.6B-Q4AM_PB32.adla /data/local/tmp/
adb push ../../../../amlnn-toolkit/amlnn_runtime/llm_runtime/llmsdk/android/lib64/libllmsdk.so /data/local/tmp/
```

在设备上运行：

```bash
adb shell
cd /data/local/tmp
chmod +x LLM_demo
export LD_LIBRARY_PATH="/vendor/lib64:/data/local/tmp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./LLM_demo Qwen3-0.6B-Q4AM_PB32.adla
```

这里的 Android 动态库路径假设设备为 `arm64-v8a`，SDK 按上文放在本仓库的同级目录。模型和动态库都必须匹配目标设备。前述 Linux 板卡实测结果不代表 Android 已经过运行验证。

## A311Y3 板卡的运行日志

我们在同一次会话中连续问了三个问题。下面保留请求编号和最终回答，省略模型较长的中间文本及 SDK 诊断信息。两个程序都以状态码 0 退出。

**C++（`LLM_demo`）：**

```text
LLM@Amlogic>>> What is 1+1?
[Request #1]
...
The sum of 1+1 is **2**.

LLM@Amlogic>>> What is 5 times 6?
[Request #2]
...
**5 × 6 = 30**
So, the result of 5 multiplied by 6 is **30**.

LLM@Amlogic>>> Name the capital of France.
[Request #3]
...
The capital of France is **Paris**.

LLM@Amlogic>>> exit
Bye~
```

**Python（`simple_chat.py`，不传 `--model-type`）：** 按相同顺序输入了上述三个问题。管道输入不会在 Python 日志中回显。

```text
LLM@Amlogic>>> [Request #1]
...
The sum of 1+1 is **2**.
Tokens generated: 283

LLM@Amlogic>>> [Request #2]
...
**5 × 6 = 30**
So, the result of 5 multiplied by 6 is **30**.
Tokens generated: 317

LLM@Amlogic>>> [Request #3]
...
The capital of France is **Paris**.
Tokens generated: 81
```

## 遇到问题时

| 现象 | 检查方法 |
| :--- | :--- |
| `Failed to initialize LLM model` | 确认使用 A311Y3 的 `.adla` 文件、文件大小、可用内存和 NPU 驱动/运行时；`.gguf` 会加载失败。 |
| 找不到 `llmsdk.h` 或 `libllmsdk.so` | 将路径设为匹配的 SDK 头文件和动态库；Linux 用 Linux 库，Android 用 Android 库。 |
| Python 报 `No module named amlllmlite` | 用安装了 wheel 的 Python 3.10 虚拟环境运行脚本。 |
| wheel 不兼容 | 检查设备是 `aarch64`、Python 为 3.10、wheel 文件名含 `cp310`。 |
