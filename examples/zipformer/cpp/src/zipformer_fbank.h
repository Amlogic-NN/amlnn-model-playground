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
#pragma once

#include <string>
#include <vector>

/* Kaldi fbank, 80-dim, same opts as make_golden.py (snip_edges=false, like
 * sherpa-onnx: buffer has ceil(n_samples/shift) frames). flat layout:
 * [frame0*80, frame1*80, ...] */
bool compute_zipformer_fbank(const std::vector<float> &samples_16k,
                             std::vector<float> *flat_feats,
                             std::string *err);

/* Frame the fbank into whole encoder windows, sherpa-onnx streaming semantics:
 * each step feeds window_frames (= x_elems / 80) and advances stride_frames
 * (= decode_chunk_len); a step runs only while p + window_frames < n_frames
 * (strict), windows are always full — no zero-padding, no tail flush. */
bool chunk_fbank_for_encoder(const std::vector<float> &flat_feats,
                             int window_frames,
                             int stride_frames,
                             std::vector<float> *chunked,
                             int *n_steps,
                             std::string *err);