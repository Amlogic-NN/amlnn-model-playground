**EN** | [中文](README.zh-CN.md)

# Run the Qwen3 LLM demo on A311Y3

This guide runs `Qwen3-0.6B-Q4AM_PB32.adla` on an A311Y3 device. First prepare the model and SDK, then jump to the section for your setup: C++ on Linux, Python on Linux, or C++ on Android. The Linux examples were tested on an A311Y3 Debian aarch64 board; Android build and deployment commands are included for the same model.

## Prepare the model and SDK

You need this repository, the matching LLMSDK, and an ADLA model built for **your device's SoC**. This page uses A311Y3 throughout. A `.gguf` file cannot replace the `.adla` file in these demos.

| File or reference | Link |
| :--- | :--- |
| Ready-to-run Qwen3 0.6B model for A311Y3 | [Model download page](https://huggingface.co/Amlogic-NN/amlnn-adla-models/blob/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla) |
| C++ headers and `libllmsdk.so` | [LLMSDK](https://github.com/Amlogic-NN/amlnn-toolkit/tree/main/amlnn_runtime/llm_runtime/llmsdk) |
| Python 3.10 aarch64 wheel | [Python wheel directory](https://github.com/Amlogic-NN/amlnn-toolkit/tree/main/amlnn_toolkit_lite/amlllm_edge_toolkit_lite/whl/aarch64) |
| Converting your own model to ADLA | [amlnn_toolkit conversion reference](https://github.com/Amlogic-NN/amlnn-toolkit/blob/main/amlnn_toolkit/readme.md) |
| Android NDK and other compiler setup | [Platform compile guide](../../docs/Platform_compile_guide.md) |

The conversion reference is for creating your own `.adla` model. **You can skip conversion for this demo** because the model above is already compiled. The current Qwen conversion example in the toolkit does not provide a complete conversion recipe.

On your **host computer**, start in the `amlnn-model-playground` repository root. Put the SDK beside this repository, then download the model:

```bash
git clone https://github.com/Amlogic-NN/amlnn-toolkit.git ../amlnn-toolkit
mkdir -p examples/LLMs/model
curl -fL -o examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla \
  https://huggingface.co/Amlogic-NN/amlnn-adla-models/resolve/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla
ls -lh examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla
```

If `../amlnn-toolkit` already exists, skip the `git clone` line. Use the `/resolve/` download URL in the command: the `/blob/` link opens a web page. The model used in our test was 576,628,328 bytes.

## Check the device before running

On a Linux board, confirm that it is A311Y3 and has enough free memory:

```bash
tr '\0' '\n' </proc/device-tree/compatible | grep -i a311y3
free -h
```

For Android, check the device with `adb shell cat /proc/device-tree/compatible` and `adb shell cat /proc/meminfo`. This model reported about 1.5 GB needed for initialization on our A311Y3 Linux board. It failed when only 1.28 GB was available and worked with 6.6 GiB available. Use a compatible NPU driver/runtime. Our working board had LLMSDK 1.2.0 and LIBADLA 2.0.2.

## Run C++ on a Linux board

From the **repository root on the host**, replace the sample IP and copy the source and model to the board:

```bash
BOARD_IP=192.0.2.1  # replace with your board IP
ssh root@"$BOARD_IP" 'mkdir -p /tmp/llm-demo'
scp examples/LLMs/cpp/main.cpp root@"$BOARD_IP":/tmp/llm-demo/
scp examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla root@"$BOARD_IP":/tmp/llm-demo/
ssh root@"$BOARD_IP"
```

On the **board**, find the LLMSDK header and Linux library if you do not know their locations:

```bash
find /root /opt /usr/local -name llmsdk.h -o -name libllmsdk.so 2>/dev/null
```

Set the two paths below to the directories containing those files. The library must be built for this board's Linux environment. Then compile and run:

```bash
cd /tmp/llm-demo
LLMSDK_INCLUDE_DIR=/path/to/llmsdk/include
LLMSDK_LIBRARY_DIR=/path/to/llmsdk/lib64

g++ -std=c++17 -O2 -I"$LLMSDK_INCLUDE_DIR" main.cpp \
  -L"$LLMSDK_LIBRARY_DIR" -Wl,-rpath,"$LLMSDK_LIBRARY_DIR" \
  -lllmsdk -pthread -o LLM_demo
./LLM_demo Qwen3-0.6B-Q4AM_PB32.adla
```

Type a question and press Enter. Type `exit` to quit. This path compiled and answered `What is 1+1?` with `2` on the tested board.

## Run Python on a Linux board

The supplied wheel requires **Python 3.10 on aarch64**. On the host, copy the script, model, and wheel to the board (use the same `BOARD_IP` as above):

```bash
BOARD_IP=192.0.2.1  # replace with your board IP
ssh root@"$BOARD_IP" 'mkdir -p /tmp/llm-demo'
scp examples/LLMs/py/simple_chat.py root@"$BOARD_IP":/tmp/llm-demo/
scp examples/LLMs/model/Qwen3-0.6B-Q4AM_PB32.adla root@"$BOARD_IP":/tmp/llm-demo/
scp ../amlnn-toolkit/amlnn_toolkit_lite/amlllm_edge_toolkit_lite/whl/aarch64/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl root@"$BOARD_IP":/tmp/llm-demo/
ssh root@"$BOARD_IP"
```

On the board, install `uv` first if needed using the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/). Then create a reusable Python 3.10 environment, install the wheel, and start chat:

```bash
uv python install 3.10
uv venv --python 3.10 /root/.venvs/amlllm-310
uv pip install --python /root/.venvs/amlllm-310/bin/python \
  /tmp/llm-demo/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl
/root/.venvs/amlllm-310/bin/python /tmp/llm-demo/simple_chat.py \
  --model /tmp/llm-demo/Qwen3-0.6B-Q4AM_PB32.adla
```

With Python 3.10.22, the demo answered three questions in one session without `--model-type` and exited normally. The log excerpts below show the results. In the chat prompt, type `new_talk` to reset the session or `exit` to quit. `break` is handled between prompts. Run `/root/.venvs/amlllm-310/bin/python /tmp/llm-demo/simple_chat.py --help` to see sampling options.

## Run C++ on Android

On a **Linux host** with Android NDK r25c, follow the [NDK setup guide](../../docs/Platform_compile_guide.md#21-android-system-install-and-configure-ndk). From the repository root, build and push the files:

```bash
export ANDROID_NDK_PATH=/path/to/android-ndk-r25c
cd examples/LLMs/cpp
./build-android.sh
adb devices
adb push build/android/LLM_demo /data/local/tmp/
adb push ../model/Qwen3-0.6B-Q4AM_PB32.adla /data/local/tmp/
adb push ../../../../amlnn-toolkit/amlnn_runtime/llm_runtime/llmsdk/android/lib64/libllmsdk.so /data/local/tmp/
```

On the device:

```bash
adb shell
cd /data/local/tmp
chmod +x LLM_demo
export LD_LIBRARY_PATH="/vendor/lib64:/data/local/tmp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./LLM_demo Qwen3-0.6B-Q4AM_PB32.adla
```

The Android library path above assumes an `arm64-v8a` device and the sibling SDK checkout described above. Use a model and library matching your device. The Linux board test above does not verify Android execution.

## Output from the A311Y3 board

We asked three questions in one session. The excerpts below keep the final answers and request markers; the model's longer intermediate text and SDK diagnostics are omitted. Both programs exited with status 0.

**C++ (`LLM_demo`):**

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

**Python (`simple_chat.py`, with no `--model-type` option):** The same three questions were sent in the same order. Piped input is not echoed in the Python log.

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

## If something fails

| Symptom | Check |
| :--- | :--- |
| `Failed to initialize LLM model` | Use the A311Y3 `.adla` file, check its size, free memory, and NPU driver/runtime. A `.gguf` file will fail. |
| `llmsdk.h` or `libllmsdk.so` not found | Point the build to the matching SDK header and library; use a Linux library for Linux or an Android library for Android. |
| Python says `No module named amlllmlite` | Run the script with the Python 3.10 environment where the wheel was installed. |
| Wheel is incompatible | Confirm `aarch64`, Python 3.10, and the `cp310` wheel filename. |
