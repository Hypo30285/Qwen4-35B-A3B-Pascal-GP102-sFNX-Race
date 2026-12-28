// CPU-only unit test for Pascal-clean linear 4-bit Q4_1 Engram (per_layer_token_embd.weight):
//   1. Writes a synthetic GGUF v3 backbone + external FNX_ENGRAM_GGUF file with [128, 256] T_Q4_1 rows (80 B/row).
//   2. Verifies Gguf + GgufOpts::engram_gguf loads T_Q4_1 with row_bytes() == 80.
//   3. Verifies PleRows::Mode::RAM vs PleRows::Mode::DISK (O_DIRECT / page-cache fallback + CLOCK cache) byte-for-byte
//      across multi-head ple_window_rows lookups in both prompt-batch and single-token decode patterns.
//   4. Verifies exact block_q4_1 dequantization (d * nibble + m, low nibble -> [0..15], high nibble -> [16..31])
//      to 0.0 ULP against an IEEE-754 fp16->fp32 reference.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "../src/gguf.hpp"
#include "../src/ple_io.hpp"

using namespace fnx;

namespace {

constexpr int64_t PLE_DIM_TEST = 128;
constexpr int64_t N_ROWS_TEST = 256;
constexpr int HEADS_TEST = 16;
constexpr size_t Q4_1_BLOCK_BYTES = 20;
constexpr size_t Q4_1_ROW_BYTES = (PLE_DIM_TEST / 32) * Q4_1_BLOCK_BYTES;  // 80 bytes

float ref_h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1F;
    const uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            uint32_t mm = m;
            int shift = -1;
            do {
                shift++;
                mm <<= 1;
            } while ((mm & 0x400) == 0);
            f = s | ((uint32_t)(127 - 15 - shift) << 23) | ((mm & 0x3FF) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t ref_f2h_simple(float x) {
    // Exact conversion for clean power-of-two/dyadic test values.
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint16_t s = (uint16_t)((u >> 16) & 0x8000u);
    const int32_t e = (int32_t)((u >> 23) & 0xFF) - 127 + 15;
    const uint32_t m = u & 0x7FFFFFu;
    if (x == 0.0f) return s;
    if (e <= 0) return s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint16_t)e << 10) | (uint16_t)(m >> 13));
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 8);
}
void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u64(buf, (uint64_t)s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}
void write_kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
    write_str(buf, k);
    write_u32(buf, 8);  // GGUF_TYPE_STRING
    write_str(buf, v);
}
void write_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    write_str(buf, k);
    write_u32(buf, 4);  // GGUF_TYPE_UINT32
    write_u32(buf, v);
}
void write_kv_i64_arr(std::vector<uint8_t>& buf, const std::string& k, const std::vector<int64_t>& vals) {
    write_str(buf, k);
    write_u32(buf, 9);  // GGUF_TYPE_ARRAY
    write_u32(buf, 11); // GGUF_TYPE_INT64
    write_u64(buf, (uint64_t)vals.size());
    for (int64_t x : vals) write_u64(buf, (uint64_t)x);
}

void write_aligned_file(const std::string& path, const std::vector<uint8_t>& header, const std::vector<uint8_t>& payload) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char*>(header.data()), (std::streamsize)header.size());
    const size_t pad = (32 - (header.size() % 32)) % 32;
    if (pad) {
        std::vector<uint8_t> zeros(pad, 0);
        out.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize)pad);
    }
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
    }
    if (!out) throw std::runtime_error("write failed for " + path);
}

std::vector<uint8_t> build_q4_1_payload(std::vector<float>& ref_out) {
    std::vector<uint8_t> data((size_t)N_ROWS_TEST * Q4_1_ROW_BYTES, 0);
    ref_out.assign((size_t)N_ROWS_TEST * PLE_DIM_TEST, 0.0f);
    for (int64_t r = 0; r < N_ROWS_TEST; ++r) {
        for (int b = 0; b < PLE_DIM_TEST / 32; ++b) {
            uint8_t* blk = &data[(size_t)r * Q4_1_ROW_BYTES + (size_t)b * Q4_1_BLOCK_BYTES];
            const float d_src = 0.0625f * (float)(1 + ((r + b) % 4));  // exact in fp16
            const float m_src = -0.5f + 0.125f * (float)((r * 3 + b) % 8);  // exact in fp16
            const uint16_t dh = ref_f2h_simple(d_src);
            const uint16_t mh = ref_f2h_simple(m_src);
            const float d = ref_h2f(dh);
            const float m = ref_h2f(mh);
            std::memcpy(blk, &dh, 2);
            std::memcpy(blk + 2, &mh, 2);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = (uint8_t)((r * 5 + b * 7 + j) & 15);
                const uint8_t hi = (uint8_t)((r * 3 + b * 11 + j + 5) & 15);
                blk[4 + j] = (uint8_t)(lo | (hi << 4));
                const size_t base = (size_t)r * PLE_DIM_TEST + (size_t)b * 32;
                ref_out[base + j] = d * (float)lo + m;
                ref_out[base + j + 16] = d * (float)hi + m;
            }
        }
    }
    return data;
}

void write_backbone_gguf(const std::string& path) {
    std::vector<uint8_t> h;
    h.insert(h.end(), {'G', 'G', 'U', 'F'});
    write_u32(h, 3);  // version 3
    write_u64(h, 0);  // tensor_count (engram supplied externally via FNX_ENGRAM_GGUF)
    write_u64(h, 6);  // kv_count
    write_kv_str(h, "general.architecture", "qwen4exp");
    write_kv_u32(h, "general.alignment", 32);
    write_kv_u32(h, "qwen4exp.ple.eos_token_id", 248044);
    write_kv_i64_arr(h, "qwen4exp.ple.layer_multipliers", {1000003LL, 2000003LL, 3000037LL});
    std::vector<int64_t> offs(HEADS_TEST), vocabs(HEADS_TEST, 16);
    for (int i = 0; i < HEADS_TEST; ++i) offs[i] = i * 16;
    write_kv_i64_arr(h, "qwen4exp.ple.head_offsets", offs);
    write_kv_i64_arr(h, "qwen4exp.ple.head_vocab_sizes", vocabs);
    write_aligned_file(path, h, {});
}

void write_engram_gguf(const std::string& path, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> h;
    h.insert(h.end(), {'G', 'G', 'U', 'F'});
    write_u32(h, 3);  // version 3
    write_u64(h, 1);  // tensor_count
    write_u64(h, 2);  // kv_count
    write_kv_str(h, "general.architecture", "qwen4exp");
    write_kv_u32(h, "general.alignment", 32);
    // Tensor info: per_layer_token_embd.weight [128, 256], T_Q4_1 (3)
    write_str(h, "per_layer_token_embd.weight");
    write_u32(h, 2);
    write_u64(h, (uint64_t)PLE_DIM_TEST);
    write_u64(h, (uint64_t)N_ROWS_TEST);
    write_u32(h, (uint32_t)T_Q4_1);
    write_u64(h, 0);  // offset within data section
    write_aligned_file(path, h, payload);
}

void dequant_q4_1_row(const uint8_t* src, float* dst) {
    for (int b = 0; b < PLE_DIM_TEST / 32; ++b) {
        uint16_t dh, mh;
        std::memcpy(&dh, src + b * 20, 2);
        std::memcpy(&mh, src + b * 20 + 2, 2);
        const float d = ref_h2f(dh), m = ref_h2f(mh);
        const uint8_t* qs = src + b * 20 + 4;
        for (int j = 0; j < 16; ++j) {
            dst[b * 32 + j] = d * (float)(qs[j] & 15) + m;
            dst[b * 32 + j + 16] = d * (float)(qs[j] >> 4) + m;
        }
    }
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / ("pf_ple_q4_1_" + std::to_string(::getpid()))).string();
    fs::create_directories(dir);
    const std::string bb_path = dir + "/backbone.gguf";
    const std::string eg_path = dir + "/engram_q4_1.gguf";
    int rc = 1;
    try {
        std::vector<float> ref_vals;
        const std::vector<uint8_t> payload = build_q4_1_payload(ref_vals);
        write_backbone_gguf(bb_path);
        write_engram_gguf(eg_path, payload);

        ::setenv("FNX_NGRAM_CACHE_MIB", "1", 1);
        ::setenv("FNX_NGRAM_THREADS", "4", 1);
        GgufOpts opts;
        opts.engram_gguf = eg_path;
        Gguf g(bb_path, opts);
        if (!g.has_engram_override()) throw std::runtime_error("expected engram override");
        const Tensor& t = g.t("per_layer_token_embd.weight");
        if (t.type != T_Q4_1) throw std::runtime_error("expected T_Q4_1 tensor type");
        if (t.row_bytes() != Q4_1_ROW_BYTES) {
            throw std::runtime_error("expected row_bytes == 80, got " + std::to_string(t.row_bytes()));
        }

        PleHash ph;
        for (int64_t v : g.ia("qwen4exp.ple.layer_multipliers")) ph.mult.push_back((uint64_t)v);
        for (int64_t v : g.ia("qwen4exp.ple.head_offsets")) ph.off.push_back((uint64_t)v);
        for (int64_t v : g.ia("qwen4exp.ple.head_vocab_sizes")) ph.vocab.push_back((uint64_t)v);
        ph.eos = g.i("qwen4exp.ple.eos_token_id");

        PleRows ram(g, t, PleRows::Mode::RAM);
        PleRows disk(g, t, PleRows::Mode::DISK);
        std::vector<int> toks(512);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = (i % 97 == 50) ? (int)ph.eos : (int)((i * 131 + 17) % 50000);

        // Prompt-batch + decode-step RAM vs DISK byte-for-byte identity
        for (int step : {64, 1}) {
            std::vector<uint64_t> rows;
            std::vector<uint8_t> a, b;
            for (int p0 = 0; p0 < (int)toks.size(); p0 += step) {
                const int n = std::min(step, (int)toks.size() - p0);
                rows.resize((size_t)n * HEADS_TEST);
                ple_window_rows(ph, p0, n, [&](int q) -> int64_t { return toks[(size_t)q]; }, rows.data());
                a.resize(rows.size() * Q4_1_ROW_BYTES);
                b.resize(rows.size() * Q4_1_ROW_BYTES);
                ram.gather(rows.data(), rows.size(), a.data());
                disk.gather(rows.data(), rows.size(), b.data());
                if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
                    throw std::runtime_error("RAM vs DISK mismatch at p0=" + std::to_string(p0));
                }
            }
        }

        // Exact 0.0 ULP block_q4_1 dequantization verification across all 256 rows
        std::vector<float> got(PLE_DIM_TEST);
        for (int64_t r = 0; r < N_ROWS_TEST; ++r) {
            dequant_q4_1_row(ram.ram_row((uint64_t)r), got.data());
            for (int64_t c = 0; c < PLE_DIM_TEST; ++c) {
                const float expect = ref_vals[(size_t)r * PLE_DIM_TEST + (size_t)c];
                if (std::memcmp(&got[(size_t)c], &expect, 4) != 0) {
                    throw std::runtime_error("dequant ULP mismatch at row=" + std::to_string(r) + " col=" + std::to_string(c));
                }
            }
        }

        std::printf("PASS: T_Q4_1 FNX_ENGRAM_GGUF row_bytes=80 RAM==DISK exact 0.0-ULP dequant (%lld rows)\n",
                    (long long)N_ROWS_TEST);
        rc = 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
    }
    fs::remove_all(dir);
    return rc;
}
