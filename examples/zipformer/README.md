# Zipformer

This example runs a streaming (chunk-wise) zipformer transducer ASR system with
AMLNN. The full flow is:

1. Prepare the ONNX models (encoder / decoder / joiner).
2. Convert each ONNX model to an ADLA model.
3. Run the Python or C++ demo with the ADLA models.
4. Check recognition results.

## Directory Layout

```text
examples/zipformer/
|-- cpp/                  # C++ demo and build scripts
|-- input/                # Input wav files for the demo
|-- model/                # Put ONNX and ADLA models here
`-- py/                   # Python conversion and demo scripts
```

## License

This example code is licensed under the Apache License 2.0. See the repository
root [LICENSE](../../LICENSE) file for details.

The zipformer model is trained and exported with
[icefall](https://github.com/k2-fsa/icefall) /
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx); check and follow the
license and usage terms of the model source before redistribution or
commercial use.

The pre-processing code in this example follows the public
kaldi-native-fbank reference. If any part is similar to existing work and
causes concern, please contact us and we will remove or adjust it.

## 1. Prepare The ONNX Models

Model source:

[https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t)

This example uses the `exp/96` streaming variant (decode chunk 96, matching
the T=103 / stride-96 protocol below). Download the four files and place them under `examples/zipformer/model/`:

- [encoder-epoch-99-avg-1.onnx](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t/resolve/main/exp/96/encoder-epoch-99-avg-1.onnx?download=true)
- [decoder-epoch-99-avg-1.onnx](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t/resolve/main/exp/96/decoder-epoch-99-avg-1.onnx?download=true)
- [joiner-epoch-99-avg-1.onnx](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t/resolve/main/exp/96/joiner-epoch-99-avg-1.onnx?download=true)
- [tokens.txt](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t/blob/main/data/lang_char_bpe/tokens.txt)

## 2. Convert ONNX To ADLA

Run the ADLA export script once per component from `examples/zipformer/py`:

```bash
cd examples/zipformer/py
python export_adla.py --component encoder --onnx ../model/encoder-epoch-99-avg-1.onnx \
    --target-platform 007 --adla ../model
python export_adla.py --component decoder --onnx ../model/decoder-epoch-99-avg-1.onnx \
    --target-platform 007 --adla ../model
python export_adla.py --component joiner --onnx ../model/joiner-epoch-99-avg-1.onnx \
    --target-platform 007 --adla ../model
```

Arguments:

| Argument            | Description                                                      |
| ------------------- | ---------------------------------------------------------------- |
| `--component`       | `encoder`, `decoder` or `joiner`.                                |
| `--onnx`            | Path to the component ONNX model.                                |
| `--target-platform` | Platform ID. A311D2: 003. S905X5: 005. C302X2: 006. A311Y3: 007. C305X2/A123X: 008. |
| `--adla`            | Output directory for the generated ADLA model (default: `../model`). |
| `--quantized-dtype` | Weight quantization, default `w8a16`.                             |
| `--quantized-method` | Weight quantization granularity, default `perchannel`.           |
| `--weight-quant-algo` | Weight quantization algorithm, default `normal`. Newer `amlnn_toolkit` wheels also support `sinq` (see note below). |

Input names and shapes are read from the ONNX graph automatically (dynamic batch dims are pinned to 1).

If **decoder** ADLA quality is worse than expected after the default export, re-export only the decoder with `weight_quant_algo="sinq"` (requires a toolkit wheel whose `AMLNN.config()` lists `sinq`; older wheels use `normal` / `lsq` / `decoupleQ` only):

```bash
python export_adla.py --component decoder --onnx ../model/decoder-epoch-99-avg-1.onnx \
    --target-platform 007 --adla ../model --weight-quant-algo sinq
```

The generated ADLA lands in `examples/zipformer/model/` as
`<onnx_stem>_<quantized_dtype>.adla`, e.g.
`model/encoder-epoch-99-avg-1_w8a16.adla`. Pass those paths to the demos below.

## 3. Run Python Demo

### Prerequisites

- Python 3.10
- `numpy`
- `kaldi-native-fbank`
- AMLNN Python wheel for the target device

Install dependencies on the target device:

```bash
pip install numpy kaldi-native-fbank amlnn_edge_toolkit-1.0.0-cp310-cp310-linux_aarch64.whl
```

Run inference:

```bash
cd examples/zipformer/py
python zipformer_inference.py \
    --encoder ../model/encoder-epoch-99-avg-1_w8a16.adla \
    --decoder ../model/decoder-epoch-99-avg-1_w8a16.adla \
    --joiner  ../model/joiner-epoch-99-avg-1_w8a16.adla \
    --tokens  ../model/tokens.txt \
    --wav ../input/zh14m_1.wav
```

Python demo arguments:

| Argument            | Description                                                       |
| ------------------- | ----------------------------------------------------------------- |
| `--encoder`         | Path to the encoder `.adla` model.                                |
| `--decoder`         | Path to the decoder `.adla` model.                                |
| `--joiner`          | Path to the joiner `.adla` model.                                 |
| `--tokens`          | Path to `tokens.txt`.                                             |
| `--wav`             | PCM16 WAV input (16 kHz mono recommended).                        |
| `--mode`            | Runtime mode: `native` (default) or `nnserver`.                     |
| `--board-work-path` | Board working directory for `nnserver` mode (default: `/data/nn`).  |
| `--debug`           | Print per-step diagnostics.                                       |

The transcript is streamed to stdout token by token as it is decoded.

## 4. Run C++ Demo



### Build For Android

Prerequisites:

- Android NDK (r25e recommended), with `ANDROID_NDK_PATH`, `ANDROID_NDK` or `ANDROID_NDK_HOME` set
- `AMLNN_HOME` pointing to the amlnn_runtime
- `kaldi-native-fbank` (fetched automatically by CMake)

Build:

```bash
cd examples/zipformer/cpp
AMLNN_HOME=/path/to/amlnn-toolkit/amlnn_runtime ./build-android.sh -a arm64-v8a
```

The executable is generated at:

```text
examples/zipformer/cpp/build/android/zipformer_demo
```



### Build For Linux

The Linux build supports two modes: **standard cross-compilation** (default) and **Yocto SDK compilation**.

#### Mode 1: Standard Linux Cross-Compile (Default)

**Prerequisites:**

- A GCC cross-compiler toolchain (GCC 10.3+ recommended)
- The toolchain `bin/` directory added to `PATH`
- `AMLNN_HOME` environment variable set
- `kaldi-native-fbank` (fetched automatically by CMake)

**1. Setup environment:**

```bash
export AMLNN_HOME=/path/to/amlnn-toolkit/amlnn_runtime

# For 64-bit (aarch64) builds:
export PATH=/path/to/gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu/bin:$PATH

# For 32-bit (arm) builds:
export PATH=/path/to/gcc-arm-10.3-2021.07-x86_64-arm-none-linux-gnueabihf/bin:$PATH
```

**2. Build:**

```bash
cd examples/zipformer/cpp

# Build for 64-bit (default)
./build-linux.sh

# Or explicitly:
./build-linux.sh -b 64
./build-linux.sh -a aarch64

# Build for 32-bit
./build-linux.sh -b 32
./build-linux.sh -a armhf
```

If your compiler uses a different prefix, override it with `GCC_COMPILER`:

```bash
GCC_COMPILER=aarch64-linux-gnu ./build-linux.sh
```

Build outputs:

```text
build/linux/64/zipformer_demo
build/linux/32/zipformer_demo
```

#### Mode 2: Yocto/Debian/Armbian Build

**Prerequisites:**

- Yocto SDK installed
- CMake toolchain file available

**Build:**

```bash
export AMLNN_HOME=/path/to/amlnn-toolkit/amlnn_runtime

cd examples/zipformer/cpp

# Build for Yocto 64-bit (default)
./build-linux.sh -m yocto -b 64 -s /path/to/yocto_sdk_root -t /path/to/toolchain.cmake

# Build for Yocto 32-bit
./build-linux.sh -m yocto -b 32 -s /path/to/yocto_sdk_root -t /path/to/toolchain.cmake
```

You can also set `YOCTO_SDK_ROOT` and `TOOLCHAIN_FILE` instead of passing `-s` and `-t`.

Build outputs:

```text
build/yocto/64/zipformer_demo
build/yocto/32/zipformer_demo
```



### Run On Device



#### Android

Push the binary, the three ADLA models, tokens and a wav:

```bash
adb push build/android/zipformer_demo /data/local/tmp/
adb push ../model/encoder-epoch-99-avg-1_w8a16.adla /data/local/tmp/
adb push ../model/decoder-epoch-99-avg-1_w8a16.adla /data/local/tmp/
adb push ../model/joiner-epoch-99-avg-1_w8a16.adla /data/local/tmp/
adb push ../model/tokens.txt /data/local/tmp/
adb push ../input/zh14m_1.wav /data/local/tmp/
```

Run:

```bash
adb shell
cd /data/local/tmp
chmod +x zipformer_demo
export LD_LIBRARY_PATH=/vendor/lib64

./zipformer_demo \
    --encoder encoder-epoch-99-avg-1_w8a16.adla \
    --decoder decoder-epoch-99-avg-1_w8a16.adla \
    --joiner joiner-epoch-99-avg-1_w8a16.adla \
    --tokens tokens.txt \
    --wav zh14m_1.wav
```



#### Linux

Copy the binary, the three ADLA models, `tokens.txt` and a wav to the target device, then run:

```bash
./zipformer_demo \
    --encoder encoder-epoch-99-avg-1_w8a16.adla \
    --decoder decoder-epoch-99-avg-1_w8a16.adla \
    --joiner joiner-epoch-99-avg-1_w8a16.adla \
    --tokens tokens.txt \
    --wav zh14m_1.wav
```

Usage:

```text
./zipformer_demo --encoder <encoder.adla> --decoder <decoder.adla> \
    --joiner <joiner.adla> --tokens <tokens.txt> --wav <input.wav>
```

Arguments:

| Argument       | Description                                                        |
| -------------- | ------------------------------------------------------------------ |
| `--encoder`    | Path to the encoder ADLA model.                                    |
| `--decoder`    | Path to the decoder ADLA model.                                    |
| `--joiner`     | Path to the joiner ADLA model.                                     |
| `--tokens`     | Path to `tokens.txt`.                                              |
| `--wav`        | PCM16 WAV input (16 kHz mono; other rates are resampled).          |

## 5. Results

C++ demo on **A311Y3**, **Android arm64-v8a**, input `input/zh14m_1.wav`:

**Transcript:**

```text
重点呢想谈三个问题首先呢就是这一轮全球金融动荡的表现
```

**RTF:** `model_rtf` **0.0363**, `pipeline_rtf` **0.0465** (audio 5.153 s).
