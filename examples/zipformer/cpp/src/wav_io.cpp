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
#include "wav_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t u32le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t u16le(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static void resample_linear(const std::vector<float> &in, int in_rate, std::vector<float> *out)
{
    const int out_rate = 16000;
    if (in_rate == out_rate || in.empty()) {
        *out = in;
        return;
    }
    if (in_rate <= 0) {
        *out = in;
        return;
    }
    size_t out_len = (size_t)std::llround((double)in.size() * out_rate / in_rate);
    if (out_len == 0) {
        out->clear();
        return;
    }
    out->resize(out_len);
    const double denom = (out_len > 1) ? (double)(out_len - 1) : 1.0;
    const double scale = (double)(in.size() - 1) / denom;
    for (size_t i = 0; i < out_len; i++) {
        double pos = i * scale;
        size_t i0 = (size_t)pos;
        size_t i1 = std::min(i0 + 1, in.size() - 1);
        double t = pos - (double)i0;
        (*out)[i] = (float)((1.0 - t) * in[i0] + t * in[i1]);
    }
}

static bool chunk_id_is(const uint8_t *p, const char *id4)
{
    return memcmp(p, id4, 4) == 0;
}

bool read_wav_mono_16k(const char *path, std::vector<float> *samples, std::string *err)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (err) *err = std::string("open: ") + path;
        return false;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        if (err) *err = "seek end";
        return false;
    }
    long flen = ftell(fp);
    if (flen < 44) {
        fclose(fp);
        if (err) *err = "file too small";
        return false;
    }
    rewind(fp);

    std::vector<uint8_t> file((size_t)flen);
    if (fread(file.data(), 1, file.size(), fp) != file.size()) {
        fclose(fp);
        if (err) *err = "short read";
        return false;
    }
    fclose(fp);

    const uint8_t *buf = file.data();
    const size_t len = file.size();

    if (!chunk_id_is(buf, "RIFF") || !chunk_id_is(buf + 8, "WAVE")) {
        if (err) *err = "not RIFF/WAVE";
        return false;
    }

    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sample_rate = 0;
    bool have_fmt = false;
    size_t data_off = 0, data_sz = 0;

    auto advance_chunk = [&](size_t hdr_off, uint32_t chunk_sz) -> size_t {
        size_t body = hdr_off + 8;
        size_t next = body + chunk_sz + (chunk_sz & 1u);
        return next > len ? len : next;
    };

    for (size_t pos = 12; pos + 8 <= len;) {
        const uint8_t *hdr = buf + pos;
        uint32_t chunk_sz = u32le(hdr + 4);
        size_t body = pos + 8;

        if (chunk_id_is(hdr, "fmt ") && chunk_sz >= 16 && body + 16 <= len) {
            audio_fmt = u16le(buf + body);
            channels = u16le(buf + body + 2);
            sample_rate = u32le(buf + body + 4);
            bits = u16le(buf + body + 14);
            if (audio_fmt == 0xFFFEu && chunk_sz >= 40 && body + 40 <= len) {
                bits = u16le(buf + body + 18);
                if (u16le(buf + body + 24) == 1) audio_fmt = 1;
            }
            if (channels == 0) channels = 1;
            have_fmt = true;
        } else if (chunk_id_is(hdr, "data")) {
            data_off = body;
            if (chunk_sz == 0xFFFFFFFFu || chunk_sz == 0)
                data_sz = len > body ? len - body : 0;
            else
                data_sz = chunk_sz;
            if (data_off + data_sz > len) data_sz = len - data_off;
        }

        size_t next = advance_chunk(pos, chunk_sz);
        if (next <= pos) break;
        pos = next;
    }

    if (!data_sz) {
        for (size_t pos = 12; pos + 8 <= len;) {
            const uint8_t *hdr = buf + pos;
            uint32_t chunk_sz = u32le(hdr + 4);
            if (chunk_id_is(hdr, "data")) {
                data_off = pos + 8;
                data_sz = (chunk_sz == 0xFFFFFFFFu || chunk_sz == 0 || chunk_sz > len - data_off)
                              ? len - data_off
                              : chunk_sz;
                break;
            }
            size_t next = advance_chunk(pos, chunk_sz);
            if (next <= pos) break;
            pos = next;
        }
    }

    if (!data_sz) {
        if (err) {
            char msg[160];
            snprintf(msg, sizeof(msg), have_fmt
                                    ? "no data chunk (read %zu bytes, fmt ok; rebuild zipformer_demo?)"
                                    : "no data/fmt chunk (read %zu bytes)",
                     len);
            *err = msg;
        }
        return false;
    }
    if (!have_fmt || sample_rate == 0) {
        if (err) *err = "missing fmt chunk";
        return false;
    }
    if (audio_fmt != 1 && audio_fmt != 3) {
        if (err) *err = "need PCM (fmt=1) or float (fmt=3) wav";
        return false;
    }

    size_t frame_bytes = (size_t)(bits / 8) * channels;
    if (frame_bytes == 0) {
        if (err) *err = "bad bits/channels";
        return false;
    }
    size_t nframes = data_sz / frame_bytes;
    if (nframes == 0) {
        if (err) *err = "empty data";
        return false;
    }

    const uint8_t *pcm = buf + data_off;
    std::vector<float> mono(nframes);

    if (audio_fmt == 1 && bits == 16) {
        if (data_off + nframes * channels * 2 > len) {
            if (err) *err = "data truncated";
            return false;
        }
        for (size_t i = 0; i < nframes; i++) {
            int32_t acc = 0;
            for (uint16_t c = 0; c < channels; c++) {
                size_t off = (i * channels + c) * 2;
                int16_t v = (int16_t)u16le(pcm + off);
                acc += v;
            }
            mono[i] = (float)acc / (32768.0f * channels);
        }
    } else if (audio_fmt == 1 && bits == 8) {
        for (size_t i = 0; i < nframes; i++) {
            int acc = 0;
            for (uint16_t c = 0; c < channels; c++)
                acc += (int)pcm[i * channels + c] - 128;
            mono[i] = (float)acc / (128.0f * channels);
        }
    } else if (audio_fmt == 1 && bits == 32) {
        for (size_t i = 0; i < nframes; i++) {
            double acc = 0;
            for (uint16_t c = 0; c < channels; c++) {
                size_t off = (i * channels + c) * 4;
                int32_t v = (int32_t)u32le(pcm + off);
                acc += v;
            }
            mono[i] = (float)(acc / (2147483648.0 * channels));
        }
    } else if (audio_fmt == 3 && bits == 32) {
        for (size_t i = 0; i < nframes; i++) {
            double acc = 0;
            for (uint16_t c = 0; c < channels; c++) {
                size_t off = (i * channels + c) * 4;
                float v;
                memcpy(&v, pcm + off, 4);
                acc += v;
            }
            mono[i] = (float)(acc / channels);
        }
    } else {
        if (err) *err = "unsupported bits (use 16-bit PCM wav)";
        return false;
    }

    std::vector<float> at16k;
    resample_linear(mono, (int)sample_rate, &at16k);
    *samples = std::move(at16k);
    return true;
}