#
# Copyright (C) 2026 Amlogic, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Zipformer streaming ASR inference demo on AMLNN (three ADLA models).

Streaming protocol (identical to the C++ demo and sherpa-onnx):

  1. fbank with snip_edges=False (N+2 frames of 80 dims).
  2. A window runs only when processed + T < num_frames (strict IsReady);
     windows are always full T frames and advance `stride` frames per step
     (default stride = chunk_frames - 7, i.e. T=103/stride 96).
  3. Per frame of encoder_out, greedy transducer loop: decoder(y) -> joiner
     -> argmax; blank ends the frame; context rolls with the last two tokens.

Example:

  python zipformer_inference.py \
      --encoder ../model/encoder-epoch-99-avg-1_w8a16.adla \
      --decoder ../model/decoder-epoch-99-avg-1_w8a16.adla \
      --joiner  ../model/joiner-epoch-99-avg-1_w8a16.adla \
      --tokens  ../model/tokens.txt \
      --wav ../input/zh14m_1.wav
"""

import argparse
import os
import sys
import time
import wave

import numpy as np

try:
    import kaldi_native_fbank as knf
except ImportError as exc:
    raise ImportError(
        "kaldi_native_fbank is required. Install with: pip install kaldi-native-fbank"
    ) from exc

from amlnn.api import AMLNN

SAMPLE_RATE = 16000
FEATURE_DIM = 80
BLANK_ID = 0
MAX_TOKENS_PER_FRAME = 100


def parse_args():
    parser = argparse.ArgumentParser(description="Zipformer streaming ASR ADLA demo")
    parser.add_argument("--encoder", required=True, help="Path to encoder .adla")
    parser.add_argument("--decoder", required=True, help="Path to decoder .adla")
    parser.add_argument("--joiner", required=True, help="Path to joiner .adla")
    parser.add_argument("--tokens", required=True, help="Path to tokens.txt")
    parser.add_argument("--wav", required=True, help="Input wav file (16kHz PCM16)")
    parser.add_argument("--mode", default="native", choices=["nnserver", "native"],
                        help="Runtime mode (default: native)")
    parser.add_argument("--board-work-path", default="/data/nn",
                        help="Working directory on board (default: /data/nn)")
    parser.add_argument("--debug", action="store_true",
                        help="Print per-step diagnostics")
    return parser.parse_args()


def load_tokens(path):
    id2sym = {}
    with open(path, "rb") as f:
        for line in f:
            line = line.rstrip(b"\r\n")
            if not line:
                continue
            space = line.rfind(b" ")
            if space < 0:
                continue
            token_id = int(line[space + 1:])
            sym = line[:space].decode("utf-8", errors="replace")
            # sherpa-onnx rendering: a leading U+2581 becomes a space.
            if sym.startswith("\u2581"):
                sym = " " + sym[1:]
            id2sym[token_id] = sym
    return id2sym


def read_wav_pcm16(path):
    with wave.open(path, "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"wav sample rate is {sample_rate}, expected {SAMPLE_RATE}; "
            "resample the file first (the C++ demo resamples automatically)."
        )
    return pcm.astype(np.float32) / 32768.0


def extract_fbank(samples):
    """Full-utterance fbank, snip_edges=False -> N+2 frames of 80 dims."""
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.frame_shift_ms = 10.0
    opts.frame_opts.frame_length_ms = 25.0
    opts.frame_opts.dither = 0.0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = FEATURE_DIM
    opts.mel_opts.low_freq = 20.0
    opts.mel_opts.high_freq = -400.0

    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(SAMPLE_RATE, (samples * 32768.0).tolist())
    fbank.input_finished()

    num_frames = fbank.num_frames_ready
    return np.stack([fbank.get_frame(i) for i in range(num_frames)]).astype(np.float32)


def chunk_fbank(flat_feats, window_frames, stride_frames):
    """sherpa-onnx IsReady: processed + window < num_frames (strict)."""
    num_frames = flat_feats.shape[0]
    steps = 0
    p = 0
    while p + window_frames < num_frames:
        steps += 1
        p += stride_frames
    chunks = np.zeros((steps, window_frames, FEATURE_DIM), dtype=np.float32)
    p = 0
    for s in range(steps):
        chunks[s] = flat_feats[p:p + window_frames]
        p += stride_frames
    return chunks


def is_len_name(name):
    return "cached_len" in name


def is_kv_name(name):
    return "cached_key" in name or "cached_val" in name


def is_conv_name(name):
    return "cached_conv" in name


def to_adla_layout(array, name):
    """Canonical (N,A,L,B)/(N,C,H,W) -> ADLA (N,L,B,A)/(N,H,W,C)."""
    if array.ndim != 4:
        return array
    if is_kv_name(name) or is_conv_name(name):
        return np.ascontiguousarray(array.transpose(0, 2, 3, 1))
    return array


def to_canon_layout(array, name):
    """ADLA (N,L,B,A)/(N,H,W,C) -> canonical (N,A,L,B)/(N,C,H,W)."""
    if array.ndim != 4:
        return array
    if is_kv_name(name) or is_conv_name(name):
        return np.ascontiguousarray(array.transpose(0, 3, 1, 2))
    return array


class AdlaComponent:
    """One ADLA model with name-based input mapping and cache-state storage."""

    def __init__(self, amlnn, model_path):
        self.amlnn = amlnn
        self.amlnn.load_model(model_path)
        info = self.amlnn.get_tensor_info()
        self.inputs = info.get("inputs", [])
        self.outputs = info.get("outputs", [])
        self.states = {}  # input name -> np array (canonical layout, host side)

    def init_states(self):
        for info in self.inputs:
            name = info.get("name", "")
            if not is_len_name(name):
                continue
            shape = list(info.get("shape", []))
            self.states[name] = np.zeros(shape, dtype=np.int64)

    def build_inputs(self, features):
        arrays = []
        for info in self.inputs:
            name = info.get("name", "")
            shape = list(info.get("shape", []))
            if name == "x" or len(shape) == 3:
                array = features.reshape(shape)
            elif name in self.states:
                array = self.states[name]
            elif is_len_name(name):
                array = self.states.setdefault(name, np.zeros(shape, dtype=np.int64))
            else:
                array = np.zeros(shape, dtype=np.float32)
            arrays.append(to_adla_layout(array, name))
        return arrays

    def store_outputs(self, outputs):
        """ADLA out[i] -> state slot i-1 (ONNX export order); out[0] = encoder_out."""
        for i in range(1, len(outputs)):
            name = self.inputs[i - 1].get("name", "") if i - 1 < len(self.inputs) else ""
            array = np.asarray(outputs[i], dtype=np.float32)
            self.states[name] = to_canon_layout(array.reshape(
                list(self.inputs[i - 1].get("shape", [])) if i - 1 < len(self.inputs) else array.shape
            ), name)


def run_encoder(encoder, feats):
    outputs = encoder.amlnn.inference(
        inputs=encoder.build_inputs(feats),
        inputs_data_format="NHWC",
        outputs_data_format="NHWC",
    )
    encoder.store_outputs(outputs)
    return np.asarray(outputs[0], dtype=np.float32)


def main():
    args = parse_args()

    id2sym = load_tokens(args.tokens)
    samples = read_wav_pcm16(args.wav)
    audio_s = samples.size / SAMPLE_RATE

    feats = extract_fbank(samples)
    window_frames = 0
    chunks = None

    print("[1/4] Initializing runtime (mode=%s)" % args.mode)
    models = {}
    for role, path in (("encoder", args.encoder), ("decoder", args.decoder), ("joiner", args.joiner)):
        nn = AMLNN()
        nn.init_runtime(mode=args.mode, board_work_path=args.board_work_path)
        models[role] = AdlaComponent(nn, path)
        print(f"      loaded {role}: {path}")

    encoder = models["encoder"]
    decoder = models["decoder"]
    joiner = models["joiner"]
    encoder.init_states()

    print("[2/4] Extracting fbank features")
    print(f"      audio {audio_s:.2f}s -> {feats.shape[0]} frames")

    # Encoder input x fixes the window length T; stride is T - 7 (e.g. 103 / 96).
    for info in encoder.inputs:
        shape = list(info.get("shape", []))
        if len(shape) >= 2 and shape[-1] == FEATURE_DIM:
            window_frames = shape[1] if len(shape) == 3 else shape[-2]
    if window_frames <= 0:
        raise RuntimeError("cannot determine encoder window frames from model info")
    stride_frames = window_frames - 7
    if stride_frames <= 0 or stride_frames > window_frames:
        raise RuntimeError(f"invalid stride {stride_frames} for window {window_frames}")
    chunks = chunk_fbank(feats, window_frames, stride_frames)
    print(f"[3/4] Decoding: {chunks.shape[0]} steps x {window_frames} frames (stride {stride_frames})")

    context = [0, 0]
    emitted = []
    text_parts = []
    t0 = time.time()

    for step in range(chunks.shape[0]):
        enc_out = run_encoder(encoder, chunks[step])
        if enc_out.ndim == 3:          # (1, T, C)
            out_frames = enc_out.reshape(enc_out.shape[0] * enc_out.shape[1], -1)
        elif enc_out.ndim == 2:        # (T, C)
            out_frames = enc_out
        else:                          # (C,) single frame
            out_frames = enc_out.reshape(1, -1)

        for f in range(out_frames.shape[0]):
            frame = out_frames[f].reshape(1, -1).astype(np.float32)
            emitted_this_frame = 0
            while True:
                y = np.array([[context[0], context[1]]], dtype=np.int64)
                dec_out = decoder.amlnn.inference(
                    inputs=[y], inputs_data_format="NHWC", outputs_data_format="NHWC")
                dec_hidden = np.asarray(dec_out[0], dtype=np.float32).reshape(1, -1)

                logits = joiner.amlnn.inference(
                    inputs=[frame, dec_hidden],
                    inputs_data_format="NHWC", outputs_data_format="NHWC")
                logit = np.asarray(logits[0], dtype=np.float32).reshape(-1)

                best = int(np.argmax(logit))
                if best == BLANK_ID:
                    break
                emitted.append(best)
                sym = id2sym.get(best, "?")
                text_parts.append(sym)
                # streaming: append the new token text immediately, no newline
                sys.stdout.write(sym)
                sys.stdout.flush()
                context[0] = context[1]
                context[1] = best
                emitted_this_frame += 1
                if emitted_this_frame >= MAX_TOKENS_PER_FRAME:
                    break
        if args.debug:
            print(f"\n[debug] step {step}: enc_out shape {enc_out.shape}", file=sys.stderr)

    decode_s = time.time() - t0
    sys.stdout.write("\n")
    print(f"[4/4] done: decode {decode_s:.2f}s, rtf {decode_s / max(audio_s, 1e-9):.4f}")
    print("transcript:", "".join(text_parts))


if __name__ == "__main__":
    main()
