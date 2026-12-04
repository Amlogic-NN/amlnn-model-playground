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
/****************************************************************************
 * Zipformer streaming ASR on device (encoder + decoder + joiner ADLA, nnsdk2).
 *
 *   zipformer_demo --encoder encoder.adla --decoder decoder.adla \
 *                  --joiner joiner.adla --tokens tokens.txt --wav audio.wav
 *
 * Encoder outputs use the default ONNX export order (index 0 = encoder_out,
 * index i = new state slot i-1).
 ***************************************************************************/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include <string>
#include <unordered_map>
#include <vector>

#include "nnsdk2.h"
#include "wav_io.h"
#include "zipformer_fbank.h"

#define N_STATE 35
#define N_ENC_IO 36
#define ENC_OUT_INDEX 0

static double monotonic_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

struct Buf {
    std::vector<uint8_t> data;
};

struct Model {
    void *ctx = NULL;
    uint32_t n_in = 0, n_out = 0;
    std::vector<amlnn_tensor_attr> in_attrs, out_attrs;
};

struct AsrArgs {
    std::string encoder;
    std::string decoder;
    std::string joiner;
    std::string tokens;
    std::string wav;
};

static const char *kEncInNames[N_ENC_IO] = {
    "x",
    "cached_len_0", "cached_len_1", "cached_len_2", "cached_len_3", "cached_len_4",
    "cached_avg_0", "cached_avg_1", "cached_avg_2", "cached_avg_3", "cached_avg_4",
    "cached_key_0", "cached_key_1", "cached_key_2", "cached_key_3", "cached_key_4",
    "cached_val_0", "cached_val_1", "cached_val_2", "cached_val_3", "cached_val_4",
    "cached_val2_0", "cached_val2_1", "cached_val2_2", "cached_val2_3", "cached_val2_4",
    "cached_conv1_0", "cached_conv1_1", "cached_conv1_2", "cached_conv1_3", "cached_conv1_4",
    "cached_conv2_0", "cached_conv2_1", "cached_conv2_2", "cached_conv2_3", "cached_conv2_4",
};

static bool load_model(const char *path, Model *m)
{
    amlnn_init_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backend_type = AMLNN_BACKEND_ADLA_NPU;
    if (amlnn_init(&m->ctx, (void *)path, 0, &cfg) < 0) {
        printf("amlnn_init fail %s\n", path);
        return false;
    }
    amlnn_input_output_num io;
    if (amlnn_query(m->ctx, AMLNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != AMLNN_SUCCESS) {
        printf("query io fail: %s\n", path);
        return false;
    }
    m->n_in = io.n_input;
    m->n_out = io.n_output;
    m->in_attrs.resize(m->n_in);
    m->out_attrs.resize(m->n_out);
    for (uint32_t i = 0; i < m->n_in; i++) {
        memset(&m->in_attrs[i], 0, sizeof(amlnn_tensor_attr));
        m->in_attrs[i].index = i;
        amlnn_query(m->ctx, AMLNN_QUERY_INPUT_ATTR, &m->in_attrs[i], sizeof(amlnn_tensor_attr));
    }
    for (uint32_t i = 0; i < m->n_out; i++) {
        memset(&m->out_attrs[i], 0, sizeof(amlnn_tensor_attr));
        m->out_attrs[i].index = i;
        amlnn_query(m->ctx, AMLNN_QUERY_OUTPUT_ATTR, &m->out_attrs[i], sizeof(amlnn_tensor_attr));
    }
    return true;
}

/* The shipped zipformer models only use FLOAT32 tensors and INT64 indices
 * (decoder y, cached_len). Anything else is rejected up front. */
static uint32_t type_bytes(uint8_t type)
{
    return (type == AMLNN_TENSOR_INT64 || type == AMLNN_TENSOR_UINT64) ? 8 : 4;
}

static bool type_supported(uint8_t type)
{
    return type == AMLNN_TENSOR_FLOAT32 ||
           type == AMLNN_TENSOR_INT64 || type == AMLNN_TENSOR_UINT64;
}

static int find_by_substring(const std::vector<amlnn_tensor_attr> &attrs,
                             const std::string &key, std::vector<bool> &used)
{
    for (size_t i = 0; i < attrs.size(); i++) {
        if (used[i]) continue;
        if (strstr(attrs[i].name, key.c_str()) != NULL) {
            used[i] = true;
            return (int)i;
        }
    }
    return -1;
}

/* The ADLA compiler hands cache tensors over in NHWC-like layouts while the
 * demo keeps them canonical on the host side: (N,A,L,B) for attention KV and
 * (N,C,H,W) for conv caches. These two functions convert in place. */

static bool is_kv_name(const char *name)
{
    return strstr(name, "cached_key") != NULL || strstr(name, "cached_val") != NULL;
}

static bool is_conv_name(const char *name)
{
    return strstr(name, "cached_conv") != NULL;
}

static bool is_len_name(const char *name)
{
    return strstr(name, "cached_len") != NULL;
}

static bool kv_shape(const amlnn_tensor_attr *a, int *N, int *A, int *L, int *B)
{
    if (a->n_dims != 4) return false;
    *N = a->dims[0]; *L = a->dims[1]; *B = a->dims[2]; *A = a->dims[3];
    return *N > 0 && *A > 0 && *L > 0 && *B > 0 &&
           (uint32_t)(*N) * (*A) * (*L) * (*B) == a->n_elems;
}

static bool conv_shape_adla(const amlnn_tensor_attr *a, int *N, int *C, int *H, int *W)
{
    if (a->n_dims != 4) return false;
    *N = (int)a->dims[0];
    *H = (int)a->dims[1];
    *W = (int)a->dims[2];
    *C = (int)a->dims[3];
    return *N > 0 && *C > 0 && *H > 0 && *W > 0 &&
           (uint32_t)(*N) * (*C) * (*H) * (*W) == a->n_elems;
}

static void fix_kv_layout(float *buf, int N, int A, int L, int B, bool to_adla)
{
    static std::vector<float> tmp;
    size_t total = (size_t)N * A * L * B;
    tmp.resize(total);
    memcpy(tmp.data(), buf, total * sizeof(float));
    for (int n = 0; n < N; n++) {
        for (int a = 0; a < A; a++) {
            for (int l = 0; l < L; l++) {
                for (int b = 0; b < B; b++) {
                    size_t canon = (((size_t)n * A + a) * L + l) * B + b;
                    size_t adla = (((size_t)n * L + l) * B + b) * A + a;
                    if (to_adla) buf[adla] = tmp[canon];
                    else buf[canon] = tmp[adla];
                }
            }
        }
    }
}

static void fix_conv_layout(float *buf, int N, int C, int H, int W, bool to_adla)
{
    static std::vector<float> tmp;
    size_t total = (size_t)N * C * H * W;
    tmp.resize(total);
    memcpy(tmp.data(), buf, total * sizeof(float));
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    size_t canon = (((size_t)n * C + c) * H + h) * W + w;
                    size_t adla = (((size_t)n * H + h) * W + w) * C + c;
                    if (to_adla) buf[adla] = tmp[canon];
                    else buf[canon] = tmp[adla];
                }
            }
        }
    }
}

static void to_adla_layout(float *buf, const char *key, const amlnn_tensor_attr *attr)
{
    int N, A, L, B;
    if (is_kv_name(key) && kv_shape(attr, &N, &A, &L, &B)) {
        fix_kv_layout(buf, N, A, L, B, true);
        return;
    }
    int nC, nH, nW;
    if (is_conv_name(key) && conv_shape_adla(attr, &N, &nC, &nH, &nW)) {
        fix_conv_layout(buf, N, nC, nH, nW, true);
    }
}

static void to_canonical_layout(float *buf, const char *key, const amlnn_tensor_attr *attr)
{
    int N, A, L, B;
    if (is_kv_name(key) && kv_shape(attr, &N, &A, &L, &B)) {
        fix_kv_layout(buf, N, A, L, B, false);
        return;
    }
    int nC, nH, nW;
    if (is_conv_name(key) && conv_shape_adla(attr, &N, &nC, &nH, &nW)) {
        fix_conv_layout(buf, N, nC, nH, nW, false);
    }
}

static const char *cache_name_for_out_index(uint32_t out_idx)
{
    if (out_idx == 0) return "encoder_out";
    return kEncInNames[out_idx];
}

/* Default routing: ADLA out[i] -> state slot i-1 (ONNX export order). */
static bool default_encoder_routes(uint32_t n_out, std::vector<int> *out_route)
{
    if (n_out != N_ENC_IO) {
        printf("encoder: expected %d outputs, got %u\n", N_ENC_IO, n_out);
        return false;
    }
    out_route->resize(n_out);
    for (uint32_t i = 0; i < n_out; i++) {
        if (i == (uint32_t)ENC_OUT_INDEX) (*out_route)[i] = -1;
        else (*out_route)[i] = (int)i - 1;
    }
    return true;
}

static bool fill_input(Buf *dst, const amlnn_tensor_attr *attr, const Buf *src,
                       const char *canon_name = nullptr)
{
    const char *key = (canon_name && canon_name[0]) ? canon_name : attr->name;
    uint32_t n = attr->n_elems;
    dst->data.resize(n * type_bytes(attr->type));
    if (attr->type == AMLNN_TENSOR_FLOAT32) {
        memcpy(dst->data.data(), src->data.data(), n * 4);
        to_adla_layout((float *)dst->data.data(), key, attr);
        return true;
    }
    /* INT64/UINT64: cached_len and the decoder y indices, plain memcpy. */
    memcpy(dst->data.data(), src->data.data(), n * 8);
    return true;
}

static void store_output(Buf *dst, const amlnn_output *out, const amlnn_tensor_attr *out_attr,
                         const amlnn_tensor_attr *in_attr, const char *canon_name)
{
    uint32_t n = out_attr->n_elems;
    if (is_len_name(canon_name)) {
        /* cached_len: host side keeps int64. */
        dst->data.resize(n * 8);
        int64_t *d = (int64_t *)dst->data.data();
        if (out_attr->type == AMLNN_TENSOR_INT64 || out_attr->type == AMLNN_TENSOR_UINT64) {
            memcpy(d, out->buf, n * 8);
        } else if (out->is_float) {
            const float *s = (const float *)out->buf;
            for (uint32_t i = 0; i < n; i++) d[i] = (int64_t)llroundf(s[i]);
        } else {
            const int32_t *s = (const int32_t *)out->buf;
            for (uint32_t i = 0; i < n; i++) d[i] = (int64_t)s[i];
        }
        return;
    }
    dst->data.resize(n * 4);
    float *d = (float *)dst->data.data();
    memcpy(d, out->buf, n * 4);
    to_canonical_layout(d, canon_name, in_attr);
}

static std::unordered_map<int, std::string> load_tokens(const char *path)
{
    std::unordered_map<int, std::string> tokens;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        printf("open tokens: %s\n", path);
        return tokens;
    }
    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (!len) continue;
        char *space = strrchr(line, ' ');
        if (!space) continue;
        int id = atoi(space + 1);
        *space = 0;
        std::string sym(line);
        /* a leading "▁" (U+2581, UTF-8 e2 96 81) in a
         * piece becomes a space. */
        if (sym.size() >= 3 && (unsigned char)sym[0] == 0xe2 &&
            (unsigned char)sym[1] == 0x96 && (unsigned char)sym[2] == 0x81) {
            sym[0] = ' ';
            sym.erase(1, 2);
        }
        tokens[id] = sym;
    }
    fclose(fp);
    return tokens;
}

static void print_usage(const char *prog)
{
    printf(
        "Usage:\n"
        "  %s --encoder <encoder.adla> --decoder <decoder.adla> \\\n"
        "     --joiner <joiner.adla> --tokens <tokens.txt> --wav <audio.wav>\n",
        prog);
}

static bool parse_args(int argc, char **argv, AsrArgs *args)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto take = [&](std::string *dst) -> bool {
            if (i + 1 >= argc) {
                printf("missing value after %s\n", a);
                return false;
            }
            *dst = argv[++i];
            return true;
        };
        if (!strcmp(a, "--encoder")) {
            if (!take(&args->encoder)) return false;
        } else if (!strcmp(a, "--decoder")) {
            if (!take(&args->decoder)) return false;
        } else if (!strcmp(a, "--joiner")) {
            if (!take(&args->joiner)) return false;
        } else if (!strcmp(a, "--tokens")) {
            if (!take(&args->tokens)) return false;
        } else if (!strcmp(a, "--wav")) {
            if (!take(&args->wav)) return false;
        } else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            print_usage(argv[0]);
            exit(0);
        } else {
            printf("unknown argument: %s\n", a);
            return false;
        }
    }
    if (args->encoder.empty() || args->decoder.empty() || args->joiner.empty() ||
        args->tokens.empty() || args->wav.empty()) {
        printf("required: --encoder --decoder --joiner --tokens --wav\n");
        return false;
    }
    return true;
}

int main(int argc, char **argv)
{
    AsrArgs args;
    if (!parse_args(argc, argv, &args)) {
        print_usage(argv[0]);
        return 1;
    }

    auto tokens = load_tokens(args.tokens.c_str());
    if (tokens.empty()) return 1;

    Model enc, dec, join;
    if (!load_model(args.encoder.c_str(), &enc)) return 1;
    if (!load_model(args.decoder.c_str(), &dec)) return 1;
    if (!load_model(args.joiner.c_str(), &join)) return 1;

    /* Reject anything beyond the fp32 / int64 types this demo implements. */
    auto check_types = [](const char *what, const std::vector<amlnn_tensor_attr> &attrs) {
        for (const auto &a : attrs) {
            if (!type_supported(a.type)) {
                printf("unsupported tensor type %s (%s %s)\n",
                       get_type_string((amlnn_tensor_type)a.type), what, a.name);
                return false;
            }
        }
        return true;
    };
    if (!check_types("encoder input", enc.in_attrs) ||
        !check_types("encoder output", enc.out_attrs) ||
        !check_types("decoder input", dec.in_attrs) ||
        !check_types("decoder output", dec.out_attrs) ||
        !check_types("joiner input", join.in_attrs) ||
        !check_types("joiner output", join.out_attrs)) {
        return 1;
    }

    std::vector<int> out_route;
    if (!default_encoder_routes(enc.n_out, &out_route)) return 1;

    std::vector<bool> used_in(enc.n_in, false);
    std::vector<int> enc_slot(N_ENC_IO, -1);
    for (int k = 0; k < N_ENC_IO; k++) {
        enc_slot[k] = find_by_substring(enc.in_attrs, kEncInNames[k], used_in);
        if (enc_slot[k] < 0 && k == 0) {
            printf("encoder missing input %s\n", kEncInNames[k]);
            return 1;
        }
    }

    std::vector<Buf> staged(N_ENC_IO);
    for (int k = 0; k < N_ENC_IO; k++) {
        if (enc_slot[k] < 0) continue;
        const amlnn_tensor_attr *a = &enc.in_attrs[enc_slot[k]];
        staged[k].data.resize(a->n_elems * type_bytes(a->type));
    }
    Buf x_float;
    x_float.data.resize(enc.in_attrs[enc_slot[0]].n_elems * 4);
    uint32_t x_elems = enc.in_attrs[enc_slot[0]].n_elems;

    std::vector<Buf> state(N_STATE);
    for (int k = 0; k < N_STATE; k++) {
        if (enc_slot[k + 1] < 0) continue;
        const amlnn_tensor_attr *a = &enc.in_attrs[enc_slot[k + 1]];
        state[k].data.assign(a->n_elems * type_bytes(a->type), 0);
    }

    std::vector<float> samples;
    std::string err;
    double frontend_s = 0;
    double t_frontend0 = monotonic_sec();
    if (!read_wav_mono_16k(args.wav.c_str(), &samples, &err)) {
        printf("wav: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> flat;
    if (!compute_zipformer_fbank(samples, &flat, &err)) {
        printf("fbank: %s\n", err.c_str());
        return 1;
    }
    int chunk_frames = (int)(x_elems / 80);
    if (chunk_frames <= 0 || x_elems % 80 != 0) {
        printf("encoder x elems %u not divisible by 80\n", x_elems);
        return 1;
    }
    /* zipformer streaming export: T = decode_chunk_len + 7 right-context
     * frames (bilingual-96: T=103/stride 96, zh-14M: T=39/stride 32). */
    int stride_frames = chunk_frames - 7;
    if (stride_frames <= 0 || stride_frames > chunk_frames) {
        printf("bad stride %d for window %d\n", stride_frames, chunk_frames);
        return 1;
    }
    std::vector<float> feats_owned;
    int n_steps = 0;
    if (!chunk_fbank_for_encoder(flat, chunk_frames, stride_frames,
                                 &feats_owned, &n_steps, &err)) {
        printf("chunk: %s\n", err.c_str());
        return 1;
    }
    frontend_s = monotonic_sec() - t_frontend0;
    float *feats = feats_owned.data();

    std::vector<int64_t> context(2, 0);
    int vocab = (int)join.out_attrs[0].n_elems;

    double enc_run_s = 0, dec_run_s = 0, join_run_s = 0;
    uint64_t dec_runs = 0, join_runs = 0;

    double infer_s = 0;
    double t_infer0 = monotonic_sec();
    for (int step = 0; step < n_steps; step++) {
        memcpy(x_float.data.data(), feats + (size_t)step * x_elems, x_elems * 4);
        if (!fill_input(&staged[0], &enc.in_attrs[enc_slot[0]], &x_float, kEncInNames[0])) return 1;
        for (int k = 0; k < N_STATE; k++) {
            if (enc_slot[k + 1] < 0) continue;
            if (!fill_input(&staged[k + 1], &enc.in_attrs[enc_slot[k + 1]], &state[k],
                            kEncInNames[k + 1])) return 1;
        }
        std::vector<amlnn_input> inputs;
        inputs.reserve(N_ENC_IO);
        for (int k = 0; k < N_ENC_IO; k++) {
            if (enc_slot[k] < 0) continue;
            const amlnn_tensor_attr *a = &enc.in_attrs[enc_slot[k]];
            amlnn_input in;
            in.index = a->index;
            in.buf = staged[k].data.data();
            in.size = a->n_elems * type_bytes(a->type);
            inputs.push_back(in);
        }
        if (amlnn_inputs_set(enc.ctx, (uint32_t)inputs.size(), inputs.data()) < 0) return 1;
        {
            double t0 = monotonic_sec();
            if (amlnn_run(enc.ctx, NULL) < 0) return 1;
            enc_run_s += monotonic_sec() - t0;
        }

        std::vector<amlnn_output> outs(enc.n_out);
        for (uint32_t i = 0; i < enc.n_out; i++) {
            outs[i].index = i;
            outs[i].is_float = 1;
        }
        if (amlnn_outputs_get(enc.ctx, enc.n_out, outs.data()) < 0) return 1;

        for (uint32_t i = 0; i < enc.n_out; i++) {
            if ((int)i == ENC_OUT_INDEX) continue;
            int sk = out_route[i];
            if (enc_slot[sk + 1] < 0) continue;
            const char *canon = cache_name_for_out_index(i);
            store_output(&state[sk], &outs[i], &enc.out_attrs[i],
                         &enc.in_attrs[enc_slot[sk + 1]], canon);
        }

        int frame_elems = (int)join.in_attrs[0].n_elems;
        float *enc_out = (float *)outs[ENC_OUT_INDEX].buf;
        int frames = (int)(outs[ENC_OUT_INDEX].size / 4 / (uint32_t)frame_elems);
        Buf y_can, y_stage;
        y_can.data.resize(2 * sizeof(int64_t));
        for (int f = 0; f < frames; f++) {
            const float *frame = enc_out + (size_t)f * frame_elems;
            int emitted_this_frame = 0;
            while (true) {
                int64_t *y = (int64_t *)y_can.data.data();
                y[0] = context[0];
                y[1] = context[1];
                if (!fill_input(&y_stage, &dec.in_attrs[0], &y_can, nullptr)) return 1;
                amlnn_input din[1];
                din[0].index = dec.in_attrs[0].index;
                din[0].buf = y_stage.data.data();
                din[0].size = dec.in_attrs[0].n_elems * type_bytes(dec.in_attrs[0].type);
                if (amlnn_inputs_set(dec.ctx, 1, din) < 0) return 1;
                {
                    double t0 = monotonic_sec();
                    if (amlnn_run(dec.ctx, NULL) < 0) return 1;
                    dec_run_s += monotonic_sec() - t0;
                    dec_runs++;
                }
                amlnn_output dout[1];
                dout[0].index = 0;
                dout[0].is_float = 1;
                if (amlnn_outputs_get(dec.ctx, 1, dout) < 0) return 1;

                amlnn_input jin[2];
                jin[0].index = join.in_attrs[0].index;
                jin[0].buf = (void *)frame;
                jin[0].size = (uint32_t)frame_elems * 4;
                jin[1].index = join.in_attrs[1].index;
                jin[1].buf = dout[0].buf;
                jin[1].size = join.in_attrs[1].n_elems * 4;
                if (amlnn_inputs_set(join.ctx, 2, jin) < 0) return 1;
                {
                    double t0 = monotonic_sec();
                    if (amlnn_run(join.ctx, NULL) < 0) return 1;
                    join_run_s += monotonic_sec() - t0;
                    join_runs++;
                }
                amlnn_output jout[1];
                jout[0].index = 0;
                jout[0].is_float = 1;
                if (amlnn_outputs_get(join.ctx, 1, jout) < 0) return 1;

                float *logit = (float *)jout[0].buf;
                int best = 0;
                for (int v = 1; v < vocab; v++) {
                    if (logit[v] > logit[best]) best = v;
                }
                if (best == 0) break;
                context[0] = context[1];
                context[1] = best;
                /* streaming: append the new token text immediately, no newline */
                fputs(tokens.count(best) ? tokens[best].c_str() : "?", stdout);
                fflush(stdout);
                if (++emitted_this_frame >= 100) break;
            }
        }
    }
    printf("\n"); /* terminate the streamed transcript line */
    infer_s = monotonic_sec() - t_infer0;

    const double wav_rate_hz = 16000.0; /* read_wav_mono_16k */
    double audio_s = (double)samples.size() / wav_rate_hz;
    double model_s = enc_run_s + dec_run_s + join_run_s;
    double rtf = audio_s > 0 ? model_s / audio_s : 0;
    printf("model_rtf: audio %.3f s, model %.3f ms (enc %.3f, dec %.3f x%llu, join %.3f x%llu), "
           "RTF %.4f\n",
           audio_s, model_s * 1000.0, enc_run_s * 1000.0, dec_run_s * 1000.0,
           (unsigned long long)dec_runs, join_run_s * 1000.0,
           (unsigned long long)join_runs, rtf);

    double pipeline_s = frontend_s + infer_s;
    double pipeline_rtf = audio_s > 0 ? pipeline_s / audio_s : 0;
    double io_s = infer_s - model_s;
    if (io_s < 0) io_s = 0;
    printf("pipeline_rtf: audio %.3f s, total %.3f ms (frontend %.3f, infer %.3f = model %.3f + "
           "io %.3f), RTF %.4f\n",
           audio_s, pipeline_s * 1000.0, frontend_s * 1000.0, infer_s * 1000.0, model_s * 1000.0,
           io_s * 1000.0, pipeline_rtf);

    amlnn_destroy(enc.ctx);
    amlnn_destroy(dec.ctx);
    amlnn_destroy(join.ctx);
    return 0;
}
