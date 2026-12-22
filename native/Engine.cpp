#define ACCELERATE_NEW_LAPACK
#include "Engine.h"
#include <Accelerate/Accelerate.h>
#if defined(__aarch64__) && __has_include(<arm_sme.h>)
#define TDT_HAS_SME 1
#include <arm_sme.h>
#include <sys/sysctl.h>
#endif
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

namespace {
struct MelBank {
    FFTSetup fft = vDSP_create_fftsetup(9, kFFTRadix2);
    float window[400]{};
    struct Tap {
        int band;
        float weight;
    };
    vector<Tap> taps[257];
    static double hz(double mel) {
        return mel < 15 ? mel * (200. / 3.) : 1000. * exp(log(6.4) * ((mel - 15.) / 27.));
    }
    MelBank() {
        for (int i = 0; i < 400; ++i)
            window[i] = 0.5 - 0.5 * cos(2 * M_PI * i / 400);
        double step = (15 + log(8.) * (27 / log(6.4))) / 129;
        for (int i = 0; i < 128; ++i) {
            double lo = hz(step * i), mid = hz(step * (i + 1)), hi = hz(step * (i + 2));
            for (int k = 0; k <= 256; ++k) {
                double x = k * 31.25;
                float w = min((x - lo) / (mid - lo), (hi - x) / (hi - mid));
                if (w > 0)
                    taps[k].push_back({i, float(w * 2 / (hi - lo))});
            }
        }
    }
    ~MelBank() { vDSP_destroy_fftsetup(fft); }
};
} // namespace
// 16 kHz, periodic Hann, 10 ms hop. Match the abs(real)+abs(imag)
// spectrum used by parakeet-mlx before applying the squared magnitude.
void mel_features(const float *pcm, int n, float *mel, int power_spectrum) {
    static const MelBank bank;
    const int frames = n / 160 + 1;
    vector<float> x(n + 512);
    x[256] = pcm[0];
    for (int i = 1; i < n; i++)
        x[256 + i] = pcm[i] - 0.97f * pcm[i - 1];
    for (int j = 1; j <= 256 && j < n; j++) {
        x[256 - j] = x[256 + j];
        x[255 + n + j] = x[255 + n - j];
    }
    vector<float> spec(frames * 128);
    for (int t = 0; t < frames; ++t) {
        alignas(64) float sig[512] = {}, r[257], im[257];
        DSPSplitComplex z = {r, im};
        vDSP_vmul(x.data() + 160 * t, 1, bank.window, 1, sig, 1, 400);
        vDSP_ctoz((DSPComplex *)sig, 2, &z, 1, 256);
        vDSP_fft_zrip(bank.fft, &z, 1, 9, kFFTDirection_Forward);
        r[256] = im[0];
        im[0] = im[256] = 0;
        for (int k = 0; k < 257; ++k) {
            float s = fabs(r[k]) + fabs(im[k]);
            float p = power_spectrum ? 0.25f * (r[k] * r[k] + im[k] * im[k]) : 0.25f * s * s;
            for (auto tap : bank.taps[k])
                spec[128 * t + tap.band] += tap.weight * p;
        }
    }
    const int count = frames * 128;
    const float floor = power_spectrum ? 5.96e-8f : 1e-5f;
    vDSP_vsadd(spec.data(), 1, &floor, spec.data(), 1, count);
    vvlogf(spec.data(), spec.data(), &count);
    fill_n(mel, 1501 * 128, 0);
    vector<float> tmp(count);
    vDSP_mtrans(spec.data(), 1, tmp.data(), 1, 128, frames);
    for (int b = 0; b < 128; ++b) {
        float mean, dev;
        vDSP_normalize(tmp.data() + b * frames, 1, mel + b * 1501, 1, &mean, &dev, frames);
        if (!isfinite(dev) || dev < 1e-5f)
            fill_n(mel + b * 1501, frames, 0);
    }
}

namespace {
using Floats = vector<float>;
constexpr int H = 640, G = 4 * H, E = 1024, T = 188, Blank = 8192, L = 8198;
constexpr int MaxTokens = T * 10;
// Tensor order in the pinned FP16 Core ML blobs. Verify the header, format
// and element count before using each tensor. No model conversion at runtime.
struct Blob {
    FILE *f;
    explicit Blob(const string &path) : f(fopen(path.c_str(), "rb")) {
        if (!f)
            throw runtime_error("weights");
    }
    ~Blob() { fclose(f); }
    Floats tensor(int size) {
        uint64_t header[8];
        if (fseeko(f, (ftello(f) + 63) & ~63, SEEK_SET) ||
            fread(header, sizeof(header), 1, f) != 1 || header[0] != 0x1deadbeefULL ||
            header[1] != size * 2ULL || header[2] != (uint64_t)ftello(f))
            throw runtime_error("bad weight layout");
        vector<__fp16> raw(size);
        if (fread(raw.data(), 2, size, f) != size_t(size))
            throw runtime_error("truncated");
        return Floats(raw.begin(), raw.end());
    }
    void start() { fseek(f, 64, SEEK_SET); }
};
void project(int batch, int in, int out, const float *x, const Floats &w, float *z,
             float beta = 0) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                batch, out, in, 1, x, in, w.data(), out,
                beta, z, out);
}
void transposeWeight(Floats &w, int in) {
    Floats t(w.size());
    vDSP_mtrans(w.data(), 1, t.data(), 1, in, w.size() / in);
    w.swap(t);
}
#if TDT_HAS_SME
// Each tile holds 32 windows by 32 outputs. Each lane consumes a pair
// of FP16 values and accumulates their products in FP32.
__arm_new("za") __arm_locally_streaming __attribute__((target("sme")))
static void tiles(const __fp16 *a, const __fp16 *w, float *z, int rows, int cols, int stride) {
    auto all = svptrue_b16();
    for (int col = 0; col < cols; col += 32, w += 32 * H) {
        svzero_za();
        for (int k = 0; k < H * 32; k += 64) {
            auto a0 = svld1_f16(all, a + k), a1 = svld1_f16(all, a + k + 32);
            auto w0 = svld1_f16(all, w + k), w1 = svld1_f16(all, w + k + 32);
            svmopa_za32_f16_m(0, all, all, a0, w0);
            svmopa_za32_f16_m(1, all, all, a0, w1);
            svmopa_za32_f16_m(2, all, all, a1, w0);
            svmopa_za32_f16_m(3, all, all, a1, w1);
        }
        for (int i = 0; i < 16 && i < rows; i++) {
            svst1_hor_za32(0, i, svptrue_b32(), z + i * stride + col);
            svst1_hor_za32(1, i, svptrue_b32(), z + i * stride + col + 16);
        }
        for (int i = 16; i < rows; i++) {
            svst1_hor_za32(2, i - 16, svptrue_b32(), z + i * stride + col);
            svst1_hor_za32(3, i - 16, svptrue_b32(), z + i * stride + col + 16);
        }
    }
}

__attribute__((target("sme"))) static bool tileWidthSupported() { return svcntsw() == 16; }

bool supportsTiles() {
    int available = 0;
    size_t size = sizeof(available);
    return sysctlbyname("hw.optional.arm.FEAT_SME", &available, &size, nullptr, 0) == 0 &&
           available && sysctlbyname("hw.optional.arm.SME_F16F32", &available, &size, nullptr, 0) == 0 &&
           available && tileWidthSupported();
}

struct Packed {
    vector<__fp16> weights;
    void pack(const Floats &w, int cols, int stride) {
        weights.resize(H * cols);
        for (int col = 0; col < cols; col += 32)
            for (int k = 0; k < H; k += 2)
                for (int i = 0; i < 32; i++)
                    for (int j = 0; j < 2; j++)
                        weights[col * H + k * 32 + i * 2 + j] = w[(k + j) * stride + col + i];
    }
    void run(int batch, const float *x, float *z, int stride) const {
        alignas(64) __fp16 input[32 * H] = {};
        for (int row = 0; row < batch; row += 32) {
            int n = min(32, batch - row);
            for (int i = 0; i < n; i++)
                for (int k = 0; k < H; k += 2) {
                    input[k * 32 + i * 2] = x[(row + i) * H + k];
                    input[k * 32 + i * 2 + 1] = x[(row + i) * H + k + 1];
                }
            tiles(input, weights.data(), z + row * stride, n, int(weights.size() / H), stride);
        }
    }
};
#endif

struct LSTM {
#if TDT_HAS_SME
    Packed inputWeights, recurrentWeights;
#endif
    Floats wi, wh, bias;
    void read(Blob &d) {
        wi = d.tensor(G * H);
        wh = d.tensor(G * H);
        bias = d.tensor(G);
    }
    void run(int batch, float *input, float *hidden, float *cell, float *gates,
             float *scratch) const {
#if TDT_HAS_SME
        if (scratch) {
            if (input)
                inputWeights.run(batch, input, gates, G);
            recurrentWeights.run(batch, hidden, scratch, G);
            vDSP_vadd(gates, 1, scratch, 1, gates, 1, batch * G);
        } else
#endif
        {
            if (input)
                project(batch, H, G, input, wi, gates);
            project(batch, H, G, hidden, wh, gates, 1);
        }
        for (int i = 0; i < batch; i++) {
            float *p = gates + G * i, *c = cell + H * i, *h = hidden + H * i;
            vDSP_vadd(p, 1, bias.data(), 1, p, 1, G);
            // Core ML gate order: input, forget, output, cell.
            constexpr int N = H, three = 3 * H;
            vvexpf(p, p, &three);
            vvtanhf(p + three, p + three, &N);
            for (int j = 0; j < H; j++)
                c[j] = c[j] * p[H + j] / (1 + p[H + j]) + p[three + j] * p[j] / (1 + p[j]);
            vvtanhf(h, c, &N);
            for (int j = 0; j < H; j++)
                h[j] *= p[2 * H + j] / (1 + p[2 * H + j]);
        }
    }
};
} // namespace
struct Decoder {
    LSTM lstm[2];
    bool mixed = false;
#if TDT_HAS_SME
    Packed vocabulary;
#endif
    Floats embeddings, we, be, wp, bp, wo, bo;
    explicit Decoder(const string &dir) {
        Blob d(dir + "/Decoder.mlmodelc/weights/weight.bin");
        d.start();
        embeddings = d.tensor((Blank + 1) * H);
        for (auto &layer : lstm)
            layer.read(d);
        Blob j(dir + "/JointDecisionv3.mlmodelc/weights/weight.bin");
        j.start();
        we = j.tensor(H * E);
        be = j.tensor(H);
        wp = j.tensor(H * H);
        bp = j.tensor(H);
        wo = j.tensor(L * H);
        bo = j.tensor(L);
        // Reorder once at load time so the wider batches use contiguous rows.
        for (auto &layer : lstm) {
            transposeWeight(layer.wi, H);
            transposeWeight(layer.wh, H);
        }
        transposeWeight(we, E);
        transposeWeight(wp, H);
        transposeWeight(wo, H);
        // The input to the first LSTM is always a vocabulary embedding.
        // Cache its projection once, including the initial blank token.
        Floats projected((Blank + 1) * G);
        project(Blank + 1, H, G, embeddings.data(), lstm[0].wi, projected.data());
        embeddings.swap(projected);
        Floats().swap(lstm[0].wi);
#if TDT_HAS_SME
        if (supportsTiles()) {
            for (auto &layer : lstm) {
                layer.recurrentWeights.pack(layer.wh, G, G);
                Floats().swap(layer.wh);
            }
            lstm[1].inputWeights.pack(lstm[1].wi, G, G);
            Floats().swap(lstm[1].wi);
            vocabulary.pack(wo, Blank, L);
            Floats heads(H * (L - Blank));
            for (int k = 0; k < H; k++)
                copy_n(wo.data() + k * L + Blank, L - Blank, heads.data() + k * (L - Blank));
            wo.swap(heads);
            mixed = true;
        }
#endif
        for (int k = 0; k < H; ++k)
            be[k] += bp[k];
    }
};

Decoder *create_decoder(const char *directory) {
    try {
        return new Decoder(directory);
    } catch (...) {
        return nullptr;
    }
}
void release_decoder(Decoder *decoder) { delete decoder; }
void decode(Decoder *d, int b, const float *features, const int32_t *frames, Piece *output,
            int32_t *counts) {
    auto prior = BLASGetThreading();
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    Floats acoustic(b * T * H), hidden(b * 2 * H), cell(b * 2 * H), pred(b * H);
    Floats scratch(d->mixed ? b * G : 0);
    Floats g(b * G), h(b * H), c(b * H), x(b * H), z(b * L);
    project(b * T, E, H, features, d->we, acoustic.data());
    vector<int> step(b), zero(b), last(b, Blank), active, updates;
    active.reserve(b);
    updates.reserve(b);
    fill_n(counts, b, 0);
    for (;;) {
        active.clear();
        updates.clear();
        for (int i = 0; i < b; i++)
            if (step[i] < frames[i]) {
                active.push_back(i);
                if (last[i] >= 0)
                    updates.push_back(i);
            }
        int a = int(active.size()), u = int(updates.size());
        if (!a)
            break;
        // Only nonblank emissions advance the recurrent state. Compact the
        // active rows and share each weight read across independent windows.
        if (u) {
            for (int j = 0; j < u; j++) {
                int i = updates[j];
                copy_n(d->embeddings.data() + G * last[i], G, g.data() + G * j);
                last[i] = -1;
            }
            for (int layer = 0; layer < 2; layer++) {
                for (int j = 0; j < u; j++) {
                    int off = H * (2 * updates[j] + layer);
                    copy_n(hidden.data() + off, H, h.data() + j * H);
                    copy_n(cell.data() + off, H, c.data() + j * H);
                }
                auto input = layer == 0 ? nullptr : x.data();
                d->lstm[layer].run(u, input, h.data(), c.data(), g.data(),
                                   d->mixed ? scratch.data() : nullptr);
                for (int j = 0; j < u; j++) {
                    int off = H * (2 * updates[j] + layer);
                    copy_n(h.data() + j * H, H, hidden.data() + off);
                    copy_n(c.data() + j * H, H, cell.data() + off);
                }
                h.swap(x);
            }
            project(u, H, H, x.data(), d->wp, h.data());
            for (int j = 0; j < u; j++)
                copy_n(h.data() + j * H, H, pred.data() + updates[j] * H);
        }
        for (int j = 0; j < a; j++) {
            int i = active[j];
            for (int k = 0; k < H; k++)
                x[j * H + k] =
                    max(0.f, acoustic[(i * T + step[i]) * H + k] + pred[i * H + k] + d->be[k]);
        }
#if TDT_HAS_SME
        if (d->mixed) {
            d->vocabulary.run(a, x.data(), z.data(), L);
            // Keep the blank and all five duration scores in FP32.
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, a, L - Blank, H, 1,
                        x.data(), H, d->wo.data(), L - Blank, 0, z.data() + Blank, L);
        } else
#endif
            project(a, H, L, x.data(), d->wo, z.data());
        for (int j = 0; j < a; j++) {
            int i = active[j];
            float *row = z.data() + j * L;
            vDSP_vadd(row, 1, d->bo.data(), 1, row, 1, L);
            vDSP_Length id, dt;
            float best, score;
            vDSP_maxvi(row, 1, &best, &id, Blank + 1);
            vDSP_maxvi(row + Blank + 1, 1, &score, &dt, 5);
            if (id < Blank) {
                constexpr int n = Blank + 1;
                float shift = -best, sum;
                vDSP_vsadd(row, 1, &shift, row, 1, n);
                vvexpf(row, row, &n);
                vDSP_sve(row, 1, &sum, n);
                output[i * MaxTokens + counts[i]++] = {int(id), step[i], int(dt), 1.f / sum};
                last[i] = int(id);
            }
            if (dt || id == Blank || ++zero[i] >= 10) {
                step[i] += max(1, int(dt));
                zero[i] = 0;
            }
        }
    }
    BLASSetThreading(prior);
}
