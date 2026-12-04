//
// Copyright (C) 2026 Amlogic, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
#include "zipformer_fbank.h"

#include <cstring>

#include "kaldi-native-fbank/csrc/online-feature.h"

bool compute_zipformer_fbank(const std::vector<float> &samples_16k,
                             std::vector<float> *flat_feats,
                             std::string *err)
{
    if (samples_16k.empty()) {
        if (err) *err = "empty waveform";
        return false;
    }
    knf::FbankOptions opts;
    opts.frame_opts.samp_freq = 16000.0f;
    opts.frame_opts.frame_shift_ms = 10.0f;
    opts.frame_opts.frame_length_ms = 25.0f;
    opts.frame_opts.dither = 0.0f;
    /* sherpa-onnx defaults to snip_edges=false: zero-padded tail,
     * ceil(n_samples/shift) frames; the streaming chunking depends on the
     * 2 extra tail frames. */
    opts.frame_opts.snip_edges = false;
    opts.mel_opts.num_bins = 80;
    opts.mel_opts.low_freq = 20.0f;
    opts.mel_opts.high_freq = -400.0f;

    knf::OnlineFbank fbank(opts);
    fbank.AcceptWaveform(16000.0f, samples_16k.data(), (int32_t)samples_16k.size());
    fbank.InputFinished();

    int32_t n = fbank.NumFramesReady();
    flat_feats->clear();
    flat_feats->reserve((size_t)n * 80);
    for (int32_t i = 0; i < n; i++) {
        const float *frame = fbank.GetFrame(i);
        flat_feats->insert(flat_feats->end(), frame, frame + 80);
    }
    return true;
}

bool chunk_fbank_for_encoder(const std::vector<float> &flat_feats,
                             int window_frames,
                             int stride_frames,
                             std::vector<float> *chunked,
                             int *n_steps,
                             std::string *err)
{
    if (window_frames <= 0 || stride_frames <= 0 || stride_frames > window_frames) {
        if (err) *err = "invalid window_frames / stride_frames";
        return false;
    }
    if (flat_feats.size() % 80 != 0) {
        if (err) *err = "fbank length not multiple of 80";
        return false;
    }
    int n_frames = (int)(flat_feats.size() / 80);
    /* sherpa-onnx IsReady: processed + window_frames < NumFramesReady (strict);
     * windows are always full (GetFrames never pads); advance stride per step. */
    int steps = 0;
    for (int p = 0; p + window_frames < n_frames; p += stride_frames) steps++;
    chunked->resize((size_t)steps * (size_t)window_frames * 80);
    for (int s = 0, p = 0; s < steps; s++, p += stride_frames) {
        memcpy(chunked->data() + (size_t)s * (size_t)window_frames * 80,
               flat_feats.data() + (size_t)p * 80,
               (size_t)window_frames * 80 * sizeof(float));
    }
    if (n_steps) *n_steps = steps;
    return true;
}