# Platform Compile Guide


## 1 Install CMake

CMake is a cross-platform build system generator used to generate Makefiles or project files. The minimum required version is CMake 3.10+, CMake 3.20+ is recommended.

```bash
sudo apt-get update
sudo apt-get install cmake

# Verify version
cmake --version

# Output: cmake version 3.x.x
# Minimum required version is CMake 3.10+, CMake 3.20+ is recommended

# To install a newer version manually
wget https://github.com/Kitware/CMake/releases/download/v3.27.0/cmake-3.27.0-linux-x86_64.sh

sudo bash cmake-3.27.0-linux-x86_64.sh --prefix=/usr/local --skip-license

cmake --version
```

## 2 Set Up the Compiler Toolchain

Choose a toolchain that matches the target board's operating system and CPU architecture. Android, Buildroot, and Yocto builds generally use a host cross-compiler. A Linux aarch64 board with development tools installed can also compile the LLM example locally.

### 2.1 Android System: Install and Configure NDK

When the target board runs the Android system, you need to install and configure the NDK toolchain.

**Step 1: Android NDK download link:** https://github.com/android/ndk/wiki/Unsupported-Downloads

```bash
cd ~/workspace

# ========== Download and configure NDK ==========
wget https://dl.google.com/android/repository/android-ndk-r25c-linux.zip
unzip android-ndk-r25c-linux.zip

echo 'export ANDROID_NDK_PATH=$HOME/workspace/android-ndk-r25c' >> ~/.bashrc
echo 'export PATH=$ANDROID_NDK_PATH:$PATH' >> ~/.bashrc
source ~/.bashrc
```

**Step 2: Verify installation:**

```bash
ndk-build --version
# If the version information is printed normally, NDK is installed successfully
```

### 2.2 Buildroot System: Install GCC Cross-Compilation Toolchain

When the target board runs the Buildroot system, you need to install a GCC cross-compilation toolchain that matches the board's Release.

> **Note:**
> - Buildroot is sensitive to the toolchain version, glibc, libstdc++, and ABI compatibility. It is recommended to prefer the cross-compilation toolchain bundled with or explicitly specified by the corresponding board Release.
> - The toolchains below are reference versions. If the project Release Notes specify otherwise, follow the Release Notes.
> - Before installation, confirm whether the board is a 32-bit or 64-bit system as described in section "2.2 System Environment and Architecture Confirmation".

**For 64-bit System:**

```bash
cd ~/workspace

wget https://developer.arm.com/-/media/Files/downloads/gnu-a/10.3-2021.07/binrel/gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu.tar.xz

tar -xf gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu.tar.xz

# Configure toolchain environment variables (only valid for the current terminal)
export BUILDROOT_TOOLCHAIN=$HOME/workspace/gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu
export PATH=$BUILDROOT_TOOLCHAIN/bin:$PATH

# Verify installation
aarch64-none-linux-gnu-gcc --version
aarch64-none-linux-gnu-g++ --version
```

**For 32-bit System:**

```bash
cd ~/workspace

wget https://armkeil.blob.core.windows.net/developer/Files/downloads/gnu-a/10.3-2021.07/binrel/gcc-arm-10.3-2021.07-x86_64-arm-none-linux-gnueabihf.tar.xz

tar -xf gcc-arm-10.3-2021.07-x86_64-arm-none-linux-gnueabihf.tar.xz

# Configure toolchain environment variables (only valid for the current terminal)
export BUILDROOT_TOOLCHAIN=$HOME/workspace/gcc-arm-10.3-2021.07-x86_64-arm-none-linux-gnueabihf
export PATH=$BUILDROOT_TOOLCHAIN/bin:$PATH

# Verify installation
arm-none-linux-gnueabihf-gcc --version
arm-none-linux-gnueabihf-g++ --version
```

To make the environment variables take effect permanently, add the corresponding export commands to `~/.bashrc`, then run:

```bash
source ~/.bashrc
```

### 2.3 Armbian/Yocto System: Install Cross-Compilation Toolchain

When the target board runs the Armbian/Yocto system, you need to install and configure the corresponding cross-compilation toolchain.

**For 64-bit System:**

```bash
wget https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/toolchain/yocto_toolchain/64/poky-glibc-x86_64-meta-toolchain-armv8a-mesont7-an400-5.15-a64-toolchain-4.0.20.sh

./poky-glibc-x86_64-meta-toolchain-armv8a-mesont7-an400-5.15-a64-toolchain-4.0.20.sh
```

**For 32-bit System:**

```bash
wget https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/toolchain/yocto_toolchain/32/poky-glibc-x86_64-amlogic-bsp-armv7at2hf-neon-mesons7-bh201-5.15-a32-toolchain-4.0.20.sh

./poky-glibc-x86_64-amlogic-bsp-armv7at2hf-neon-mesons7-bh201-5.15-a32-toolchain-4.0.20.sh
```

### 2.4 Linux aarch64: Compile on the Board

For an A311Y3 board running a Debian-based aarch64 Linux system, the LLM C++ example can be compiled directly on the board with `g++`. Install the compiler if needed:

```bash
sudo apt-get update
sudo apt-get install g++
g++ --version
```

This route does not require an x86 cross-compilation toolchain or CMake on the board. Use LLMSDK headers and `libllmsdk.so` built for the board's Linux environment. The Android library is not interchangeable with the Linux library.

## 3 A311Y3 LLM Example

Use the [A311Y3 Qwen3 0.6B ADLA model](https://huggingface.co/Amlogic-NN/amlnn-adla-models/blob/main/LLM/A311Y3/Qwen3-0.6B-Q4AM_PB32.adla) with the [LLMSDK](https://github.com/Amlogic-NN/amlnn-toolkit/tree/main/amlnn_runtime/llm_runtime/llmsdk). Download the model through its `/resolve/` URL; the `/blob/` URL is a web page. A `.gguf` file cannot be used as the model input for these ADLA examples.

### 3.1 Android cross-build

Set `ANDROID_NDK_PATH` as in section 2.1, then run from the repository root:

```bash
cd examples/LLMs/cpp
./build-android.sh
```

The executable is `examples/LLMs/cpp/build/android/LLM_demo`. Follow the [LLM Android deployment steps](../examples/LLMs/README.md#run-c-on-android) to push the executable, Qwen3 ADLA model, and compatible `libllmsdk.so` to the device.

### 3.2 Linux native build and check

Copy `examples/LLMs/cpp/main.cpp` and the Qwen3 ADLA file to the board. Set the paths to the Linux LLMSDK headers and library installed there, then compile and run:

```bash
cd /tmp
export LLMSDK_INCLUDE_DIR=/path/to/llmsdk/include
export LLMSDK_LIBRARY_DIR=/path/to/llmsdk/lib64

g++ -std=c++17 -O2 -I"$LLMSDK_INCLUDE_DIR" main.cpp \
  -L"$LLMSDK_LIBRARY_DIR" -Wl,-rpath,"$LLMSDK_LIBRARY_DIR" \
  -lllmsdk -pthread -o LLM_demo
./LLM_demo /tmp/Qwen3-0.6B-Q4AM_PB32.adla
```

On an A311Y3 Linux board with LLMSDK 1.2.0 and LIBADLA 2.0.2, this model reported about 1.5 GB needed for initialization. Check available memory with `free -h`. The C++ example completed a generation test with 6.6 GiB available.

### 3.3 Python API check

The provided aarch64 [Python wheel](https://github.com/Amlogic-NN/amlnn-toolkit/tree/main/amlnn_toolkit_lite/amlllm_edge_toolkit_lite/whl/aarch64) targets Python 3.10. With `uv` installed on the board, create an environment and install the wheel from a local SDK checkout or copied wheel file:

```bash
uv python install 3.10
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install /path/to/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl
python examples/LLMs/py/simple_chat.py \
  --model /path/to/Qwen3-0.6B-Q4AM_PB32.adla
```

Run the Python command from the repository root, or adjust the script path. The Python example generated a response with `amlllm_edge_toolkit_lite` 1.2.0 and Python 3.10.22 on the A311Y3 board. See the [LLM example guide](../examples/LLMs/README.md) for model transfer, other sampling options, and the full run instructions.
