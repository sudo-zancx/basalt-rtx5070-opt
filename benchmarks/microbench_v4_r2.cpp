#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <vector>
#include <thread>
#include <chrono>
#include <bit>
#include <algorithm>
#include <cstring>

struct block_nvfp4 { uint8_t d[4]; uint8_t qs[32]; };
static const int8_t kvalues_fp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static const int8_t kabs_fp4[16]    = { 0, 1, 2, 3, 4, 6, 8, 12, 0,  1,  2,  3,  4,  6,  8,  12 };

struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
constexpr ScaleLut kLut{};

static inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m128 decode_ue4m3_x4_simd(const uint8_t d[4]) {
    uint32_t raw;
    std::memcpy(&raw, d, 4);
    const __m128i v = _mm_and_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) raw)), _mm_set1_epi32(0x7F));
    const __m128i norm_i = _mm_add_epi32(_mm_slli_epi32(v, 20), _mm_set1_epi32(119 << 23));
    const __m128 sub = _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(1.0f / 1024.0f));
    const __m128 is_sub = _mm_castsi128_ps(_mm_cmplt_epi32(v, _mm_set1_epi32(8)));
    const __m128 is_nan = _mm_castsi128_ps(_mm_cmpeq_epi32(v, _mm_set1_epi32(0x7F)));
    return _mm_andnot_ps(is_nan, _mm_blendv_ps(_mm_castsi128_ps(norm_i), sub, is_sub));
}

struct alignas(32) TokBlk { __m256i ya, yb; __m256 d; };
struct alignas(32) TokPair { __m256i ya0, yb0, ya1, yb1; __m256 dp; };

template <int R, int NT>
static void v0_rows_dot(const block_nvfp4* const* w, int nb, const TokBlk* tb, float (*res)[8]) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    __m256 acc1[R][NT], acc2[R][NT];
    for (int k = 0; k < R; ++k) for (int t = 0; t < NT; ++t) acc1[k][t] = acc2[k][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        __m256i wa[R], wb[R], aa[R], ab[R];
        __m256 sa[R], sb[R];
        for (int k = 0; k < R; ++k) {
            const block_nvfp4* x = w[k] + ib;
            const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
            const __m256i lo = _mm256_and_si256(q, m4b), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
            wa[k] = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
            wb[k] = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
            aa[k] = _mm256_sign_epi8(wa[k], wa[k]);
            ab[k] = _mm256_sign_epi8(wb[k], wb[k]);
            const float s0 = kLut.v[x->d[0] & 0x7F], s1 = kLut.v[x->d[1] & 0x7F],
                        s2 = kLut.v[x->d[2] & 0x7F], s3 = kLut.v[x->d[3] & 0x7F];
            sa[k] = _mm256_setr_ps(s0, s0, s0, s0, s2, s2, s2, s2);
            sb[k] = _mm256_setr_ps(s1, s1, s1, s1, s3, s3, s3, s3);
        }
        const TokBlk* tk = tb + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            for (int k = 0; k < R; ++k) {
                const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(aa[k], _mm256_sign_epi8(tk[t].ya, wa[k])), ones);
                const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(ab[k], _mm256_sign_epi8(tk[t].yb, wb[k])), ones);
                acc1[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(tk[t].d, sa[k]), _mm256_cvtepi32_ps(pa), acc1[k][t]);
                acc2[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(tk[t].d, sb[k]), _mm256_cvtepi32_ps(pb), acc2[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
}

// Fast unpacklo/unpackhi + add (zero vphaddd!) for R=2, NT=1
static void v4_r2_nt1(const block_nvfp4* w0, const block_nvfp4* w1, int nb, const TokBlk* tb, float* r0, float* r1) {
    const __m256i values   = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    const __m256i abs_vals = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kabs_fp4));
    const __m256i m4b      = _mm256_set1_epi8(0x0f);
    const __m256i ones     = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) { _mm_prefetch((const char*)(w0 + ib + 4), _MM_HINT_T0); _mm_prefetch((const char*)(w1 + ib + 4), _MM_HINT_T0); }
        const __m256i ya = tb[ib].ya, yb = tb[ib].yb;
        const __m256 d = tb[ib].d;

        const block_nvfp4* x0 = w0 + ib;
        const __m256i q0 = _mm256_loadu_si256((const __m256i*) x0->qs);
        const __m256i lo0 = _mm256_and_si256(q0, m4b), hi0 = _mm256_and_si256(_mm256_srli_epi16(q0, 4), m4b);
        const __m256i ia0 = _mm256_unpacklo_epi64(lo0, hi0), ib0 = _mm256_unpackhi_epi64(lo0, hi0);
        const __m256i pa0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(abs_vals, ia0), _mm256_sign_epi8(ya, _mm256_shuffle_epi8(values, ia0))), ones);
        const __m256i pb0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(abs_vals, ib0), _mm256_sign_epi8(yb, _mm256_shuffle_epi8(values, ib0))), ones);
        const __m256i p0 = _mm256_add_epi32(_mm256_unpacklo_epi32(pa0, pb0), _mm256_unpackhi_epi32(pa0, pb0));

        const block_nvfp4* x1 = w1 + ib;
        const __m256i q1 = _mm256_loadu_si256((const __m256i*) x1->qs);
        const __m256i lo1 = _mm256_and_si256(q1, m4b), hi1 = _mm256_and_si256(_mm256_srli_epi16(q1, 4), m4b);
        const __m256i ia1 = _mm256_unpacklo_epi64(lo1, hi1), ib1 = _mm256_unpackhi_epi64(lo1, hi1);
        const __m256i pa1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(abs_vals, ia1), _mm256_sign_epi8(ya, _mm256_shuffle_epi8(values, ia1))), ones);
        const __m256i pb1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(abs_vals, ib1), _mm256_sign_epi8(yb, _mm256_shuffle_epi8(values, ib1))), ones);
        const __m256i p1 = _mm256_add_epi32(_mm256_unpacklo_epi32(pa1, pb1), _mm256_unpackhi_epi32(pa1, pb1));

        const __m256i sums = _mm256_add_epi32(_mm256_unpacklo_epi64(p0, p1), _mm256_unpackhi_epi64(p0, p1));
        const __m128 sc0 = decode_ue4m3_x4_simd(x0->d), sc1 = decode_ue4m3_x4_simd(x1->d);
        const __m256 sc = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_movelh_ps(sc0, sc1)), _mm_movehl_ps(sc1, sc0), 1);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, sc), _mm256_cvtepi32_ps(sums), acc);
    }
    const __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    alignas(16) float f[4]; _mm_store_ps(f, v);
    *r0 = f[0] + f[1]; *r1 = f[2] + f[3];
}

// Fast unpacklo/unpackhi + add for R=2, NT=2 (shares ya0/yb0/ya1/yb1/dp across BOTH rows!)
static void v4_r2_nt2(const block_nvfp4* w0, const block_nvfp4* w1, int nb, const TokPair* tp, float* r0, float* r1) {
    const __m256i values   = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    const __m256i abs_vals = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kabs_fp4));
    const __m256i m4b      = _mm256_set1_epi8(0x0f);
    const __m256i ones     = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) { _mm_prefetch((const char*)(w0 + ib + 4), _MM_HINT_T0); _mm_prefetch((const char*)(w1 + ib + 4), _MM_HINT_T0); }
        const TokPair& pr = tp[ib];
        const __m256i ya0 = pr.ya0, yb0 = pr.yb0, ya1 = pr.ya1, yb1 = pr.yb1;
        const __m256 dp = pr.dp;
        auto step = [&](const block_nvfp4* x, __m256& acc) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
            const __m256i lo = _mm256_and_si256(q, m4b), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
            const __m256i ia = _mm256_unpacklo_epi64(lo, hi), ib_ = _mm256_unpackhi_epi64(lo, hi);
            const __m256i wa = _mm256_shuffle_epi8(values, ia), aa = _mm256_shuffle_epi8(abs_vals, ia);
            const __m256i wb = _mm256_shuffle_epi8(values, ib_), ab = _mm256_shuffle_epi8(abs_vals, ib_);
            const __m256i pa0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(ya0, wa)), ones);
            const __m256i pb0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(yb0, wb)), ones);
            const __m256i pa1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(ya1, wa)), ones);
            const __m256i pb1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(yb1, wb)), ones);
            const __m256i t0p = _mm256_add_epi32(_mm256_unpacklo_epi32(pa0, pb0), _mm256_unpackhi_epi32(pa0, pb0));
            const __m256i t1p = _mm256_add_epi32(_mm256_unpacklo_epi32(pa1, pb1), _mm256_unpackhi_epi32(pa1, pb1));
            const __m256i sums = _mm256_add_epi32(_mm256_unpacklo_epi64(t0p, t1p), _mm256_unpackhi_epi64(t0p, t1p));
            const __m128 sc = decode_ue4m3_x4_simd(x->d);
            const __m256 sc_w = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_movelh_ps(sc, sc)), _mm_movehl_ps(sc, sc), 1);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(dp, sc_w), _mm256_cvtepi32_ps(sums), acc);
        };
        step(w0 + ib, acc0);
        step(w1 + ib, acc1);
    }
    auto fin = [&](__m256 a, float* r) {
        const __m128 v = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        alignas(16) float f[4]; _mm_store_ps(f, v);
        r[0] = f[0] + f[1]; r[1] = f[2] + f[3];
    };
    fin(acc0, r0); fin(acc1, r1);
}

template <int NT>
static void v4_r1(const block_nvfp4* w, int nb, const TokPair* tp, float* res) {
    constexpr int NP = (NT + 1) / 2;
    const __m256i values   = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
    const __m256i abs_vals = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kabs_fp4));
    const __m256i m4b      = _mm256_set1_epi8(0x0f);
    const __m256i ones     = _mm256_set1_epi16(1);
    __m256 acc[NP];
    for (int p = 0; p < NP; ++p) acc[p] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const block_nvfp4* x = w + ib;
        if (ib + 4 < nb) _mm_prefetch((const char*)(x + 4), _MM_HINT_T0);
        const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
        const __m256i lo = _mm256_and_si256(q, m4b), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
        const __m256i ia = _mm256_unpacklo_epi64(lo, hi), ib_ = _mm256_unpackhi_epi64(lo, hi);
        const __m256i wa = _mm256_shuffle_epi8(values, ia), aa = _mm256_shuffle_epi8(abs_vals, ia);
        const __m256i wb = _mm256_shuffle_epi8(values, ib_), ab = _mm256_shuffle_epi8(abs_vals, ib_);
        const __m128 sc = decode_ue4m3_x4_simd(x->d);
        const __m256 sc_w = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_movelh_ps(sc, sc)), _mm_movehl_ps(sc, sc), 1);
        const TokPair* pr = tp + (size_t) ib * NP;
        for (int p = 0; p < NP; ++p) {
            const __m256i pa0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(pr[p].ya0, wa)), ones);
            const __m256i pb0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(pr[p].yb0, wb)), ones);
            const __m256i pa1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aa, _mm256_sign_epi8(pr[p].ya1, wa)), ones);
            const __m256i pb1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ab, _mm256_sign_epi8(pr[p].yb1, wb)), ones);
            const __m256i t0p = _mm256_add_epi32(_mm256_unpacklo_epi32(pa0, pb0), _mm256_unpackhi_epi32(pa0, pb0));
            const __m256i t1p = _mm256_add_epi32(_mm256_unpacklo_epi32(pa1, pb1), _mm256_unpackhi_epi32(pa1, pb1));
            const __m256i sums = _mm256_add_epi32(_mm256_unpacklo_epi64(t0p, t1p), _mm256_unpackhi_epi64(t0p, t1p));
            acc[p] = _mm256_fmadd_ps(_mm256_mul_ps(pr[p].dp, sc_w), _mm256_cvtepi32_ps(sums), acc[p]);
        }
    }
    for (int p = 0; p < NP; ++p) {
        const __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[p]), _mm256_extractf128_ps(acc[p], 1));
        alignas(16) float f[4]; _mm_store_ps(f, v);
        res[2 * p] = f[0] + f[1];
        if (2 * p + 1 < NT) res[2 * p + 1] = f[2] + f[3];
    }
}

int main() {
    const int n_rows = 49152, nb = 40;
    std::vector<block_nvfp4> W((size_t) n_rows * nb);
    uint32_t rng = 12345;
    auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& b : W) {
        for (int i = 0; i < 4; ++i) b.d[i] = (uint8_t)(rnd() & 0x7E);
        for (int i = 0; i < 32; ++i) b.qs[i] = (uint8_t)rnd();
    }
    std::vector<TokBlk> tb(nb * 8);
    for (int ib = 0; ib < nb; ++ib) for (int t = 0; t < 8; ++t) {
        int8_t tmp[32];
        for (int i = 0; i < 32; ++i) tmp[i] = (int8_t)((rnd() % 255) - 127);
        tb[ib * 8 + t].ya = _mm256_loadu_si256((const __m256i*) tmp);
        for (int i = 0; i < 32; ++i) tmp[i] = (int8_t)((rnd() % 255) - 127);
        tb[ib * 8 + t].yb = _mm256_loadu_si256((const __m256i*) tmp);
        float d0 = 0.01f * (1 + (rnd() & 15)), d1 = 0.01f * (1 + (rnd() & 15));
        tb[ib * 8 + t].d = _mm256_setr_ps(d0, d0, d0, d0, d1, d1, d1, d1);
    }
    auto make_pairs = [&](int nt) {
        int np = (nt + 1) / 2;
        std::vector<TokPair> tp(nb * np);
        for (int ib = 0; ib < nb; ++ib) for (int p = 0; p < np; ++p) {
            int t0 = 2 * p, t1 = std::min(t0 + 1, nt - 1);
            tp[ib * np + p].ya0 = tb[ib * 8 + t0].ya; tp[ib * np + p].yb0 = tb[ib * 8 + t0].yb;
            tp[ib * np + p].ya1 = tb[ib * 8 + t1].ya; tp[ib * np + p].yb1 = tb[ib * 8 + t1].yb;
            tp[ib * np + p].dp  = _mm256_blend_ps(tb[ib * 8 + t0].d, tb[ib * 8 + t1].d, 0xCC);
        }
        return tp;
    };
    auto bench = [&](const char* name, int nt, auto fn) {
        const int nthr = 4, chunk = (n_rows / 2) / nthr * 2;
        volatile float sink = 0;
        auto run_once = [&]() {
            std::vector<std::thread> th;
            for (int i = 0; i < nthr; ++i) th.emplace_back([&, i]() { float s = 0; fn(i * chunk, (i + 1) * chunk, s); if (i == 0) sink = s; });
            for (auto& t : th) t.join();
        };
        run_once();
        double best = 1e9;
        for (int it = 0; it < 5; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            run_once();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best) best = ms;
        }
        double gb = (double) n_rows * nb * sizeof(block_nvfp4) / 1e9;
        std::printf("%-10s NT=%d: %6.2f ms (%5.2f GB/s)\n", name, nt, best, gb / (best / 1e3));
        return best;
    };
    std::vector<TokBlk> tb1(nb), tb2(nb * 2), tb4(nb * 4), tb8(nb * 8);
    for (int ib = 0; ib < nb; ++ib) {
        tb1[ib] = tb[ib * 8];
        for (int t = 0; t < 2; ++t) tb2[ib * 2 + t] = tb[ib * 8 + t];
        for (int t = 0; t < 4; ++t) tb4[ib * 4 + t] = tb[ib * 8 + t];
        for (int t = 0; t < 8; ++t) tb8[ib * 8 + t] = tb[ib * 8 + t];
    }
    auto tp2 = make_pairs(2), tp4 = make_pairs(4), tp8 = make_pairs(8);

    double b1 = bench("V0_R2", 1, [&](int r0, int r1, float& s){ float res[2][8]; for (int r=r0;r<r1;r+=2){ const block_nvfp4* wp[2]={&W[(size_t)r*nb],&W[(size_t)(r+1)*nb]}; v0_rows_dot<2,1>(wp,nb,tb1.data(),res); s+=res[0][0]; }});
    double n1 = bench("V4_R2", 1, [&](int r0, int r1, float& s){ float a,b; for (int r=r0;r<r1;r+=2){ v4_r2_nt1(&W[(size_t)r*nb],&W[(size_t)(r+1)*nb],nb,tb1.data(),&a,&b); s+=a; }});
    std::printf("  NT=1 R=2: %+.1f%%\n", (b1/n1 - 1)*100);

    double b2 = bench("V0_R2", 2, [&](int r0, int r1, float& s){ float res[2][8]; for (int r=r0;r<r1;r+=2){ const block_nvfp4* wp[2]={&W[(size_t)r*nb],&W[(size_t)(r+1)*nb]}; v0_rows_dot<2,2>(wp,nb,tb2.data(),res); s+=res[0][0]; }});
    double n2 = bench("V4_R2", 2, [&](int r0, int r1, float& s){ float a[2],b[2]; for (int r=r0;r<r1;r+=2){ v4_r2_nt2(&W[(size_t)r*nb],&W[(size_t)(r+1)*nb],nb,tp2.data(),a,b); s+=a[0]; }});
    std::printf("  NT=2 R=2: %+.1f%%\n", (b2/n2 - 1)*100);

    double b4 = bench("V0_R1", 4, [&](int r0, int r1, float& s){ float res[1][8]; for (int r=r0;r<r1;++r){ const block_nvfp4* wp[1]={&W[(size_t)r*nb]}; v0_rows_dot<1,4>(wp,nb,tb4.data(),res); s+=res[0][0]; }});
    double n4 = bench("V4_R1", 4, [&](int r0, int r1, float& s){ float res[8]; for (int r=r0;r<r1;++r){ v4_r1<4>(&W[(size_t)r*nb],nb,tp4.data(),res); s+=res[0]; }});
    std::printf("  NT=4 R=1: %+.1f%%\n", (b4/n4 - 1)*100);

    double b8 = bench("V0_R1", 8, [&](int r0, int r1, float& s){ float res[1][8]; for (int r=r0;r<r1;++r){ const block_nvfp4* wp[1]={&W[(size_t)r*nb]}; v0_rows_dot<1,8>(wp,nb,tb8.data(),res); s+=res[0][0]; }});
    double n8 = bench("V4_R1", 8, [&](int r0, int r1, float& s){ float res[8]; for (int r=r0;r<r1;++r){ v4_r1<8>(&W[(size_t)r*nb],nb,tp8.data(),res); s+=res[0]; }});
    std::printf("  NT=8 R=1: %+.1f%%\n", (b8/n8 - 1)*100);
    return 0;
}
