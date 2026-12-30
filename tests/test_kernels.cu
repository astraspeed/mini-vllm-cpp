// Kernel unit tests: every CUDA kernel is checked against a naive CPU
// reference implementation on random inputs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <random>
#include <vector>

#include "common/cuda_utils.h"
#include "kernels/kernels.h"

using namespace minivllm;
namespace k = minivllm::kernels;

static int g_failures = 0;
static std::mt19937 rng(42);

static float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }

static std::vector<bf16> rand_bf16(size_t n, float scale = 1.f) {
  std::normal_distribution<float> d(0.f, scale);
  std::vector<bf16> v(n);
  for (auto& x : v) x = __float2bfloat16(d(rng));
  return v;
}
static std::vector<float> to_f(const std::vector<bf16>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = __bfloat162float(v[i]);
  return o;
}
template <typename T>
static DeviceBuffer<T> to_dev(const std::vector<T>& v) {
  DeviceBuffer<T> d(v.size());
  d.copy_from_host(v.data(), v.size());
  return d;
}
template <typename T>
static std::vector<T> to_host(const DeviceBuffer<T>& d, size_t n) {
  std::vector<T> v(n);
  CUDA_CHECK(cudaMemcpy(v.data(), d.data(), n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

// Max relative error normalised by the reference's max magnitude.
static void check(const char* name, const std::vector<float>& got, const std::vector<float>& ref,
                  float tol) {
  float max_ref = 1e-6f, max_err = 0.f;
  size_t worst = 0;
  bool nan = false;
  for (size_t i = 0; i < ref.size(); ++i) {
    max_ref = std::max(max_ref, std::fabs(ref[i]));
    if (!std::isfinite(got[i])) nan = true;
    float e = std::fabs(got[i] - ref[i]);
    if (e > max_err) { max_err = e; worst = i; }
  }
  float rel = max_err / max_ref;
  bool ok = !nan && rel <= tol;
  std::printf("[%s] %-44s rel_err=%.2e%s\n", ok ? " OK " : "FAIL", name, rel, nan ? " (NaN)" : "");
  if (!ok) {
    std::printf("       worst index %zu: got %f ref %f\n", worst, got[worst], ref[worst]);
    ++g_failures;
  }
}

// ------------------------------------------------------------------- GEMM
static void test_gemm(int M, int N, int K) {
  auto A = rand_bf16((size_t)M * K), B = rand_bf16((size_t)N * K);
  auto Af = to_f(A), Bf = to_f(B);
  std::vector<float> ref((size_t)M * N);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      for (int kk = 0; kk < K; ++kk) acc += (double)Af[(size_t)m * K + kk] * Bf[(size_t)n * K + kk];
      ref[(size_t)m * N + n] = (float)acc * 0.5f;
    }
  auto dA = to_dev(A), dB = to_dev(B);
  DeviceBuffer<float> dC((size_t)M * N);
  k::gemm(dA.data(), dB.data(), dC.data(), M, N, K, 0.5f, 0);
  char name[64];
  std::snprintf(name, sizeof(name), "gemm f32 M=%d N=%d K=%d", M, N, K);
  check(name, to_host(dC, (size_t)M * N), ref, 1e-3f);
  DeviceBuffer<bf16> dCb((size_t)M * N);
  k::gemm(dA.data(), dB.data(), dCb.data(), M, N, K, 0.5f, 0);
  std::snprintf(name, sizeof(name), "gemm bf16 M=%d N=%d K=%d", M, N, K);
  check(name, to_f(to_host(dCb, (size_t)M * N)), ref, 1e-2f);
}

// ------------------------------------------------------------- RMSNorm etc
static void test_rmsnorm() {
  const int T = 5, H = 1024;
  auto x = rand_bf16((size_t)T * H), d = rand_bf16((size_t)T * H), w = rand_bf16(H);
  auto xf = to_f(x), df = to_f(d), wf = to_f(w);
  std::vector<float> ref((size_t)T * H), res((size_t)T * H);
  for (int t = 0; t < T; ++t) {
    double ss = 0;
    for (int i = 0; i < H; ++i) {
      float v = bf(xf[t * H + i] + 0.3f * df[t * H + i]);
      res[t * H + i] = v;
      ss += v * v;
    }
    float inv = 1.f / std::sqrt((float)(ss / H) + 1e-6f);
    for (int i = 0; i < H; ++i) ref[t * H + i] = res[t * H + i] * inv * wf[i];
  }
  auto dx = to_dev(x), dd = to_dev(d), dw = to_dev(w);
  DeviceBuffer<bf16> out((size_t)T * H);
  k::add_rmsnorm(dx.data(), dd.data(), 0.3f, dw.data(), out.data(), T, H, 1e-6f, 0);
  check("add_rmsnorm (normed output)", to_f(to_host(out, (size_t)T * H)), ref, 1e-2f);
  check("add_rmsnorm (residual update)", to_f(to_host(dx, (size_t)T * H)), res, 1e-2f);
}

static void test_rope() {
  const int T = 3, nh = 4, nkv = 2, hd = 64, stride = (nh + 2 * nkv) * hd;
  auto qkv = rand_bf16((size_t)T * stride);
  std::vector<int> pos = {0, 7, 1000};
  auto f = to_f(qkv);
  std::vector<float> ref = f;
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < nh + nkv; ++h)
      for (int i = 0; i < hd / 2; ++i) {
        float freq = 1.f / std::pow(10000.f, 2.f * i / hd);
        float c = bf(std::cos(pos[t] * freq)), s = bf(std::sin(pos[t] * freq));
        size_t b = (size_t)t * stride + h * hd;
        float x0 = f[b + i], x1 = f[b + i + hd / 2];
        ref[b + i] = x0 * c - x1 * s;
        ref[b + i + hd / 2] = x1 * c + x0 * s;
      }
  auto d = to_dev(qkv);
  auto dp = to_dev(pos);
  k::rope(d.data(), d.data() + nh * hd, stride, stride, dp.data(), T, nh, nkv, hd, 10000.f, 0);
  check("rope", to_f(to_host(d, (size_t)T * stride)), ref, 1e-2f);
}

// --------------------------------------------------------------- attention
// Two sequences in one batch: seq 0 is a 37-token prefill, seq 1 decodes one
// token at position `long_pos`, exercising both the prefill and (for long
// contexts) the split-KV path.
static void test_attention(int long_pos, int nh, int nkv, int hd) {
  const int bs = 16, num_blocks = 128, max_blocks = 64;
  const int L0 = 37;
  const int T = L0 + 1;
  const float scale = 1.f / std::sqrt((float)hd);
  const size_t slot = (size_t)nkv * hd;
  auto kc = rand_bf16((size_t)num_blocks * bs * slot), vc = rand_bf16((size_t)num_blocks * bs * slot);
  auto q = rand_bf16((size_t)T * nh * hd);
  // Random, non-contiguous block tables.
  std::vector<int> perm(num_blocks);
  for (int i = 0; i < num_blocks; ++i) perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int> bt(2 * max_blocks, 0);
  for (int i = 0; i < max_blocks; ++i) { bt[i] = perm[i]; bt[max_blocks + i] = perm[max_blocks + i]; }
  std::vector<int> token_seq(T), positions(T);
  for (int t = 0; t < L0; ++t) { token_seq[t] = 0; positions[t] = t; }
  token_seq[L0] = 1;
  positions[L0] = long_pos;

  auto kf = to_f(kc), vf = to_f(vc), qf = to_f(q);
  std::vector<float> ref((size_t)T * nh * hd);
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < nh; ++h) {
      int kvh = h / (nh / nkv);
      int L = positions[t] + 1;
      std::vector<double> s(L);
      double mx = -1e30;
      for (int j = 0; j < L; ++j) {
        int blk = bt[token_seq[t] * max_blocks + j / bs];
        size_t off = ((size_t)blk * bs + j % bs) * slot + kvh * hd;
        double acc = 0;
        for (int d = 0; d < hd; ++d) acc += qf[((size_t)t * nh + h) * hd + d] * kf[off + d];
        s[j] = acc * scale;
        mx = std::max(mx, s[j]);
      }
      double sum = 0;
      for (int j = 0; j < L; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
      for (int d = 0; d < hd; ++d) {
        double o = 0;
        for (int j = 0; j < L; ++j) {
          int blk = bt[token_seq[t] * max_blocks + j / bs];
          o += s[j] * vf[((size_t)blk * bs + j % bs) * slot + kvh * hd + d];
        }
        ref[((size_t)t * nh + h) * hd + d] = (float)(o / sum);
      }
    }
  }

  auto dk = to_dev(kc), dv = to_dev(vc), dq = to_dev(q);
  auto dbt = to_dev(bt), dts = to_dev(token_seq), dpos = to_dev(positions);
  DeviceBuffer<bf16> out((size_t)T * nh * hd);
  const int max_splits = 64;
  DeviceBuffer<float> so((size_t)T * nh * max_splits * hd), sml((size_t)T * nh * max_splits * 2);
  k::AttentionParams p{};
  p.out = out.data();
  p.q = dq.data();
  p.q_stride = nh * hd;
  p.k_cache = dk.data();
  p.v_cache = dv.data();
  p.block_tables = dbt.data();
  p.max_blocks_per_seq = max_blocks;
  p.token_seq = dts.data();
  p.positions = dpos.data();
  p.T = T;
  p.n_heads = nh;
  p.n_kv_heads = nkv;
  p.head_dim = hd;
  p.block_size = bs;
  p.scale = scale;
  p.max_context = long_pos + 1;
  p.split_out = so.data();
  p.split_ml = sml.data();
  p.max_splits = max_splits;
  k::paged_attention(p, 0);
  char name[96];
  std::snprintf(name, sizeof(name), "paged_attention pos=%d heads=%d/%d hd=%d", long_pos, nh, nkv, hd);
  check(name, to_f(to_host(out, (size_t)T * nh * hd)), ref, 2e-2f);
}

// --------------------------------------------------------------------- MoE
static void test_moe(int T, int E, int topk, int H, int I) {
  auto x = rand_bf16((size_t)T * H), router = rand_bf16((size_t)E * H, 0.2f);
  auto w_in = rand_bf16((size_t)E * 2 * I * H, 0.1f), w_out = rand_bf16((size_t)E * H * I, 0.1f);
  auto dx = to_dev(x), dr = to_dev(router), dwi = to_dev(w_in), dwo = to_dev(w_out);

  DeviceBuffer<float> logits((size_t)T * E), tw((size_t)T * topk);
  DeviceBuffer<int> tid((size_t)T * topk);
  k::gemm(dx.data(), dr.data(), logits.data(), T, E, H, 1.f, 0);
  k::moe_topk(logits.data(), T, E, topk, true, tid.data(), tw.data(), 0);
  int bm = (T * topk) / E <= 16 ? 16 : 64;
  int cap = ((T * topk + E * (bm - 1)) + bm - 1) / bm * bm;
  DeviceBuffer<int> sorted(cap), pos_of((size_t)T * topk), tile(cap / bm);
  DeviceBuffer<bf16> xin((size_t)cap * H), mid((size_t)cap * 2 * I), act((size_t)cap * I),
      yo((size_t)cap * H), out((size_t)T * H);
  k::moe_align(tid.data(), T, topk, E, bm, sorted.data(), pos_of.data(), tile.data(), cap, 0);
  k::moe_permute(dx.data(), sorted.data(), xin.data(), cap, topk, H, 0);
  k::grouped_gemm(xin.data(), dwi.data(), mid.data(), cap, 2 * I, H, tile.data(), sorted.data(), bm, T, 0);
  k::silu_and_mul(mid.data(), act.data(), cap, I, 0);
  k::grouped_gemm(act.data(), dwo.data(), yo.data(), cap, H, I, tile.data(), sorted.data(), bm, T, 0);
  k::moe_unpermute(yo.data(), pos_of.data(), tw.data(), out.data(), T, topk, H, 0);

  // CPU reference using the GPU's routing decision (so ties can't diverge),
  // but checking that the routing itself is a correct top-k.
  auto ids = to_host(tid, (size_t)T * topk);
  auto wts = to_host(tw, (size_t)T * topk);
  auto lg = to_host(logits, (size_t)T * E);
  auto xf = to_f(x), wif = to_f(w_in), wof = to_f(w_out);
  std::vector<float> ref((size_t)T * H, 0.f);
  bool routing_ok = true;
  for (int t = 0; t < T; ++t) {
    std::vector<float> l(lg.begin() + (size_t)t * E, lg.begin() + (size_t)(t + 1) * E);
    for (auto& v : l) v = bf(v);
    std::vector<int> order(E);
    for (int e = 0; e < E; ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return l[a] > l[b]; });
    float mx = l[order[0]], denom = 0;
    for (int j = 0; j < topk; ++j) denom += std::exp(l[order[j]] - mx);
    for (int j = 0; j < topk; ++j) {
      if (l[ids[t * topk + j]] != l[order[j]]) routing_ok = false;
      float want = std::exp(l[order[j]] - mx) / denom;
      if (std::fabs(want - wts[t * topk + j]) > 1e-4f) routing_ok = false;
    }
    for (int j = 0; j < topk; ++j) {
      int e = ids[t * topk + j];
      std::vector<float> a(I);
      for (int i = 0; i < I; ++i) {
        double g = 0, u = 0;
        for (int h = 0; h < H; ++h) {
          g += xf[(size_t)t * H + h] * wif[((size_t)e * 2 * I + i) * H + h];
          u += xf[(size_t)t * H + h] * wif[((size_t)e * 2 * I + I + i) * H + h];
        }
        float gb = bf((float)g), ub = bf((float)u);
        a[i] = bf(bf(gb / (1.f + std::exp(-gb))) * ub);
      }
      for (int h = 0; h < H; ++h) {
        double y = 0;
        for (int i = 0; i < I; ++i) y += a[i] * wof[((size_t)e * H + h) * I + i];
        ref[(size_t)t * H + h] += wts[t * topk + j] * bf((float)y);
      }
    }
  }
  std::printf("[%s] moe_topk routing T=%d E=%d k=%d\n", routing_ok ? " OK " : "FAIL", T, E, topk);
  if (!routing_ok) ++g_failures;
  char name[96];
  std::snprintf(name, sizeof(name), "moe forward T=%d E=%d k=%d H=%d I=%d (bm=%d)", T, E, topk, H, I, bm);
  check(name, to_f(to_host(out, (size_t)T * H)), ref, 2e-2f);
}

// ---------------------------------------------------------------- sampling
static void test_sampling() {
  const int V = 50000, R = 4;
  std::vector<float> logits((size_t)R * V);
  std::normal_distribution<float> d(0.f, 3.f);
  for (auto& v : logits) v = d(rng);
  // Row 0: greedy. Row 1: top_k=1 (== greedy). Rows 2,3: random.
  std::vector<float> temp = {0.f, 1.f, 1.f, 0.7f}, top_p = {1.f, 1.f, 0.9f, 1.f};
  std::vector<int> top_k = {-1, 1, -1, 50};
  std::vector<uint64_t> rnd = {1, 2, 3, 4};
  auto dl = to_dev(logits), dt = to_dev(temp), dp = to_dev(top_p);
  auto dk = to_dev(top_k);
  auto dr = to_dev(rnd);
  DeviceBuffer<int> out(R);
  DeviceBuffer<float> lp(R);
  k::sample(dl.data(), R, V, dt.data(), dp.data(), dk.data(), dr.data(), out.data(), lp.data(), 0);
  auto o = to_host(out, R);
  auto argmax = [&](int r) {
    return (int)(std::max_element(logits.begin() + (size_t)r * V, logits.begin() + (size_t)(r + 1) * V) -
                 (logits.begin() + (size_t)r * V));
  };
  bool ok = o[0] == argmax(0) && o[1] == argmax(1);
  // Row 3 must be one of the 50 largest logits.
  std::vector<float> row3(logits.begin() + 3 * (size_t)V, logits.begin() + 4 * (size_t)V);
  std::nth_element(row3.begin(), row3.begin() + 49, row3.end(), std::greater<float>());
  ok = ok && logits[3 * (size_t)V + o[3]] >= row3[49];
  std::printf("[%s] sampling greedy/top-k correctness\n", ok ? " OK " : "FAIL");
  if (!ok) ++g_failures;

  // Distribution check: 3-token vocab with known probabilities.
  const int N = 20000, V3 = 3;
  std::vector<float> l3((size_t)N * V3);
  for (int i = 0; i < N; ++i) {
    l3[i * 3 + 0] = std::log(0.5f);
    l3[i * 3 + 1] = std::log(0.3f);
    l3[i * 3 + 2] = std::log(0.2f);
  }
  std::vector<float> t3(N, 1.f), p3(N, 1.f);
  std::vector<int> k3(N, -1);
  std::vector<uint64_t> r3(N);
  for (auto& r : r3) r = ((uint64_t)rng() << 32) | rng();
  auto dl3 = to_dev(l3), dt3 = to_dev(t3), dp3 = to_dev(p3);
  auto dk3 = to_dev(k3);
  auto dr3 = to_dev(r3);
  DeviceBuffer<int> o3(N);
  k::sample(dl3.data(), N, V3, dt3.data(), dp3.data(), dk3.data(), dr3.data(), o3.data(), nullptr, 0);
  auto h3 = to_host(o3, N);
  int c[3] = {0, 0, 0};
  for (int v : h3) c[v]++;
  float f0 = c[0] / (float)N, f1 = c[1] / (float)N, f2 = c[2] / (float)N;
  bool dist_ok = std::fabs(f0 - 0.5f) < 0.02f && std::fabs(f1 - 0.3f) < 0.02f && std::fabs(f2 - 0.2f) < 0.02f;
  std::printf("[%s] sampling distribution (%.3f %.3f %.3f vs 0.5 0.3 0.2)\n", dist_ok ? " OK " : "FAIL", f0, f1, f2);
  if (!dist_ok) ++g_failures;

  // top_p = 0.6 must remove token 2 entirely (0.5 + 0.3 >= 0.6 already).
  std::fill(p3.begin(), p3.end(), 0.6f);
  dp3.copy_from_host(p3.data(), N);
  k::sample(dl3.data(), N, V3, dt3.data(), dp3.data(), dk3.data(), dr3.data(), o3.data(), nullptr, 0);
  h3 = to_host(o3, N);
  c[0] = c[1] = c[2] = 0;
  for (int v : h3) c[v]++;
  bool p_ok = c[2] == 0 && std::fabs(c[0] / (float)N - 0.625f) < 0.02f;
  std::printf("[%s] sampling top_p=0.6 (%.3f %.3f %.3f vs 0.625 0.375 0)\n", p_ok ? " OK " : "FAIL",
              c[0] / (float)N, c[1] / (float)N, c[2] / (float)N);
  if (!p_ok) ++g_failures;
}

// ------------------------------------------------------- strided batched GEMM
// Per-head products as used by MLA: A rows strided inside a wider row, B
// matrices at a fixed stride, C written into a strided slice.
static void test_gemm_strided(int M, int batch, int N, int K) {
  const int lda = batch * (K + 64), ldc = batch * (N + 32);
  const long long sA = K + 64, sB = (long long)(N + 8) * K, sC = N + 32;
  auto A = rand_bf16((size_t)M * lda), B = rand_bf16((size_t)batch * sB);
  auto Af = to_f(A), Bf = to_f(B);
  std::vector<float> ref((size_t)M * ldc, 0.f);
  for (int b = 0; b < batch; ++b)
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double acc = 0;
        for (int kk = 0; kk < K; ++kk) acc += Af[(size_t)m * lda + b * sA + kk] * Bf[b * sB + (size_t)n * K + kk];
        ref[(size_t)m * ldc + b * sC + n] = (float)acc;
      }
  auto dA = to_dev(A), dB = to_dev(B);
  DeviceBuffer<bf16> dC((size_t)M * ldc);
  CUDA_CHECK(cudaMemset(dC.data(), 0, dC.bytes()));
  k::gemm_strided_batched(dA.data(), lda, sA, dB.data(), sB, dC.data(), ldc, sC, M, N, K, batch, 1.f, 0);
  char name[96];
  std::snprintf(name, sizeof(name), "gemm_strided_batched M=%d batch=%d N=%d K=%d", M, batch, N, K);
  check(name, to_f(to_host(dC, (size_t)M * ldc)), ref, 1e-2f);
}

// --------------------------------------------------------- interleaved rope
static void test_rope_interleaved() {
  const int T = 5, nh = 3, head_stride = 192, offset = 128, rot = 64, row = nh * head_stride + 40;
  const float theta = 50000.f;
  auto x = rand_bf16((size_t)T * row);
  std::vector<int> pos = {0, 1, 7, 100, 4000};
  auto ref = to_f(x);
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < nh; ++h)
      for (int i = 0; i < rot / 2; ++i) {
        size_t o = (size_t)t * row + h * head_stride + offset + 2 * i;
        float f = 1.0f / std::pow(theta, (float)(2 * i) / rot), a = pos[t] * f;
        float c = bf(std::cos(a)), sn = bf(std::sin(a));
        float x0 = ref[o], x1 = ref[o + 1];
        ref[o] = x0 * c - x1 * sn;
        ref[o + 1] = x1 * c + x0 * sn;
      }
  auto d = to_dev(x);
  auto dpos = to_dev(pos);
  k::rope_interleaved(d.data() + offset, row, head_stride, d.data() + offset, row, head_stride, nh, rot,
                      dpos.data(), T, theta, 0);
  check("rope_interleaved", to_f(to_host(d, (size_t)T * row)), ref, 1e-2f);
}

// --------------------------------------------------------------------- MLA
static void test_mla_cache() {
  const int T = 4, lora = 512, rope = 64, stride = 3072 + 576, row = lora + rope;
  auto kv = rand_bf16((size_t)T * stride), w = rand_bf16(lora);
  std::vector<int> slots = {5, -1, 0, 9};
  auto kvf = to_f(kv), wf = to_f(w);
  const int nslots = 10;
  std::vector<float> ref((size_t)nslots * row, 0.f);
  for (int t = 0; t < T; ++t) {
    if (slots[t] < 0) continue;
    double ss = 0;
    for (int i = 0; i < lora; ++i) ss += (double)kvf[(size_t)t * stride + i] * kvf[(size_t)t * stride + i];
    float inv = 1.f / std::sqrt((float)(ss / lora) + 1e-5f);
    for (int i = 0; i < lora; ++i) ref[(size_t)slots[t] * row + i] = bf(kvf[(size_t)t * stride + i] * inv) * wf[i];
    for (int i = 0; i < rope; ++i) ref[(size_t)slots[t] * row + lora + i] = kvf[(size_t)t * stride + lora + i];
  }
  auto dkv = to_dev(kv), dw = to_dev(w);
  auto ds = to_dev(slots);
  DeviceBuffer<bf16> cache((size_t)nslots * row);
  CUDA_CHECK(cudaMemset(cache.data(), 0, cache.bytes()));
  k::mla_cache_latent(dkv.data(), stride, dw.data(), 1e-5f, cache.data(), ds.data(), T, lora, rope, 0);
  check("mla_cache_latent", to_f(to_host(cache, (size_t)nslots * row)), ref, 1e-2f);
}

static void test_mla_attention(int long_pos, bool use_split) {
  const int bs = 16, num_blocks = 128, max_blocks = 64, nh = 16, lat = 512, rope = 64, row = lat + rope;
  const int L0 = 21, T = L0 + 1;
  const float scale = 1.f / std::sqrt(192.f);
  auto cache = rand_bf16((size_t)num_blocks * bs * row);
  auto q = rand_bf16((size_t)T * nh * row, 0.5f);
  std::vector<int> perm(num_blocks);
  for (int i = 0; i < num_blocks; ++i) perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int> bt(2 * max_blocks, 0);
  for (int i = 0; i < max_blocks; ++i) { bt[i] = perm[i]; bt[max_blocks + i] = perm[max_blocks + i]; }
  std::vector<int> token_seq(T), positions(T);
  for (int t = 0; t < L0; ++t) { token_seq[t] = 0; positions[t] = t; }
  token_seq[L0] = 1;
  positions[L0] = long_pos;
  auto cf = to_f(cache), qf = to_f(q);
  std::vector<float> ref((size_t)T * nh * lat);
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < nh; ++h) {
      int L = positions[t] + 1;
      std::vector<double> s(L);
      double mx = -1e30;
      for (int j = 0; j < L; ++j) {
        size_t off = ((size_t)bt[token_seq[t] * max_blocks + j / bs] * bs + j % bs) * row;
        double acc = 0;
        for (int d = 0; d < row; ++d) acc += qf[((size_t)t * nh + h) * row + d] * cf[off + d];
        s[j] = acc * scale;
        mx = std::max(mx, s[j]);
      }
      double sum = 0;
      for (int j = 0; j < L; ++j) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
      for (int d = 0; d < lat; ++d) {
        double o = 0;
        for (int j = 0; j < L; ++j)
          o += s[j] * cf[((size_t)bt[token_seq[t] * max_blocks + j / bs] * bs + j % bs) * row + d];
        ref[((size_t)t * nh + h) * lat + d] = (float)(o / sum);
      }
    }
  auto dc = to_dev(cache), dq = to_dev(q);
  auto dbt = to_dev(bt), dts = to_dev(token_seq), dpos = to_dev(positions);
  DeviceBuffer<bf16> out((size_t)T * nh * lat);
  const int max_splits = 64;
  DeviceBuffer<float> so((size_t)T * nh * max_splits * lat), sml((size_t)T * nh * max_splits * 2);
  k::MlaAttentionParams p{};
  p.out = out.data();
  p.q = dq.data();
  p.q_stride = nh * row;
  p.cache = dc.data();
  p.block_tables = dbt.data();
  p.max_blocks_per_seq = max_blocks;
  p.token_seq = dts.data();
  p.positions = dpos.data();
  p.T = T;
  p.n_heads = nh;
  p.kv_lora_rank = lat;
  p.rope_dim = rope;
  p.block_size = bs;
  p.scale = scale;
  p.max_context = long_pos + 1;
  if (use_split) {
    p.split_out = so.data();
    p.split_ml = sml.data();
    p.max_splits = max_splits;
    p.max_split_tokens = T;
  }
  k::mla_attention(p, 0);
  char name[96];
  std::snprintf(name, sizeof(name), "mla_attention pos=%d split=%d", long_pos, (int)use_split);
  check(name, to_f(to_host(out, (size_t)T * nh * lat)), ref, 2e-2f);
}

// ----------------------------------------------------------- sigmoid router
static void test_moe_topk_sigmoid() {
  const int T = 7, E = 64, K = 6;
  const float scale = 2.446f;
  std::normal_distribution<float> nd(0.f, 2.f);
  std::vector<float> logits((size_t)T * E);
  for (auto& v : logits) v = nd(rng);
  auto bias = rand_bf16(E, 0.5f);
  auto bf_ = to_f(bias);
  std::vector<int> ref_ids((size_t)T * K);
  std::vector<float> ref_w((size_t)T * K);
  for (int t = 0; t < T; ++t) {
    std::vector<std::pair<float, int>> c(E);
    std::vector<float> sc(E);
    for (int e = 0; e < E; ++e) {
      sc[e] = 1.f / (1.f + std::exp(-logits[(size_t)t * E + e]));
      c[e] = {-(sc[e] + bf_[e]), e};
    }
    std::sort(c.begin(), c.end());
    float sum = 0;
    for (int j = 0; j < K; ++j) sum += sc[c[j].second];
    for (int j = 0; j < K; ++j) {
      ref_ids[(size_t)t * K + j] = c[j].second;
      ref_w[(size_t)t * K + j] = sc[c[j].second] / sum * scale;
    }
  }
  auto dl = to_dev(logits);
  auto db = to_dev(bias);
  DeviceBuffer<int> ids((size_t)T * K);
  DeviceBuffer<float> w((size_t)T * K);
  k::moe_topk_sigmoid(dl.data(), db.data(), T, E, K, true, scale, ids.data(), w.data(), 0);
  auto gi = to_host(ids, (size_t)T * K);
  bool ok = gi == ref_ids;
  std::printf("[%s] moe_topk_sigmoid routing T=%d E=%d k=%d\n", ok ? " OK " : "FAIL", T, E, K);
  if (!ok) ++g_failures;
  check("moe_topk_sigmoid weights", to_host(w, (size_t)T * K), ref_w, 1e-5f);
}

// ---------------------------------------------------------- elementwise (lab 3)
static void test_embedding() {
  const int V = 50, H = 200, T = 9;
  auto table = rand_bf16((size_t)V * H);
  std::vector<int> ids = {3, 0, 49, 7, 7, 12, 1, 48, 25};
  const float scale = 1.5f;
  auto tf = to_f(table);
  std::vector<float> ref((size_t)T * H);
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < H; ++i) ref[(size_t)t * H + i] = bf(tf[(size_t)ids[t] * H + i] * scale);
  auto dt = to_dev(table);
  auto di = to_dev(ids);
  DeviceBuffer<bf16> out((size_t)T * H);
  CUDA_CHECK(cudaMemset(out.data(), 0, out.bytes()));
  k::embedding(di.data(), dt.data(), out.data(), T, H, scale, 0);
  check("embedding (scaled row lookup)", to_f(to_host(out, (size_t)T * H)), ref, 1e-6f);
}

static void test_add_scaled() {
  const int64_t n = 100003;  // not a multiple of the block size
  auto r = rand_bf16(n), d = rand_bf16(n);
  auto rf = to_f(r), df = to_f(d);
  std::vector<float> ref(n);
  for (int64_t i = 0; i < n; ++i) ref[i] = bf(rf[i] + 0.5f * df[i]);
  auto dr = to_dev(r), dd = to_dev(d);
  k::add_scaled(dr.data(), dd.data(), 0.5f, n, 0);
  check("add_scaled (residual += 0.5 * delta)", to_f(to_host(dr, n)), ref, 1e-2f);
}

static void test_gather_rows() {
  const int R = 40, H = 256, n = 6;
  auto in = rand_bf16((size_t)R * H);
  std::vector<int> rows = {39, 0, 5, 5, 17, 38};
  auto f = to_f(in);
  std::vector<float> ref((size_t)n * H);
  for (int r = 0; r < n; ++r)
    for (int i = 0; i < H; ++i) ref[(size_t)r * H + i] = f[(size_t)rows[r] * H + i];
  auto din = to_dev(in);
  auto drows = to_dev(rows);
  DeviceBuffer<bf16> out((size_t)n * H);
  CUDA_CHECK(cudaMemset(out.data(), 0, out.bytes()));
  k::gather_rows(din.data(), drows.data(), out.data(), n, H, 0);
  check("gather_rows", to_f(to_host(out, (size_t)n * H)), ref, 1e-6f);
}

static void test_silu_and_mul() {
  const int R = 7, I = 300;
  auto in = rand_bf16((size_t)R * 2 * I, 2.f);
  auto f = to_f(in);
  std::vector<float> ref((size_t)R * I);
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < I; ++i) {
      float g = f[(size_t)r * 2 * I + i], u = f[(size_t)r * 2 * I + I + i];
      ref[(size_t)r * I + i] = bf(bf(g / (1.f + std::exp(-g))) * u);
    }
  auto din = to_dev(in);
  DeviceBuffer<bf16> out((size_t)R * I);
  CUDA_CHECK(cudaMemset(out.data(), 0, out.bytes()));
  k::silu_and_mul(din.data(), out.data(), R, I, 0);
  check("silu_and_mul (SwiGLU)", to_f(to_host(out, (size_t)R * I)), ref, 1e-2f);
}

// Run a group of tests unless filtered out. Usage: test_kernels [group ...]
static std::vector<std::string> g_filters;
static void group(const char* name, const std::function<void()>& f) {
  if (!g_filters.empty() &&
      std::none_of(g_filters.begin(), g_filters.end(), [&](const std::string& x) { return x == name; }))
    return;
  std::printf("-- %s\n", name);
  try {
    f();
    CUDA_CHECK(cudaDeviceSynchronize());
  } catch (const std::exception& e) {
    std::printf("[FAIL] %s  -- %s\n", name, e.what());
    ++g_failures;
  }
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) g_filters.push_back(argv[i]);
  group("elementwise", [] {
    test_embedding();
    test_add_scaled();
    test_gather_rows();
    test_silu_and_mul();
  });
  group("gemm", [] {
    for (int M : {1, 7, 16, 33, 64, 100, 257})
      for (auto [N, K] : {std::pair{96, 64}, std::pair{1024, 1024}, std::pair{49155, 128}})
        test_gemm(M, N, K);
  });
  group("norm", [] { test_rmsnorm(); });
  group("rope", [] { test_rope(); });
  group("attention", [] {
    test_attention(50, 16, 8, 64);      // short context: single pass
    test_attention(900, 16, 8, 64);     // long context: split-KV path
    test_attention(700, 8, 2, 128);     // GQA group 4, head_dim 128
  });
  group("moe", [] {
    test_moe(1, 32, 8, 256, 128);
    test_moe(5, 32, 8, 256, 128);
    test_moe(300, 32, 8, 128, 64);
    test_moe(64, 8, 2, 128, 64);
  });
  group("sampling", [] { test_sampling(); });
  group("gemm_strided", [] {
    for (int M : {1, 5, 16, 40, 130}) test_gemm_strided(M, 16, 512, 128);
    test_gemm_strided(3, 16, 128, 512);
    test_gemm_strided(70, 16, 128, 512);
  });
  group("mla", [] {
    test_rope_interleaved();
    test_mla_cache();
    test_mla_attention(40, false);
    test_mla_attention(40, true);
    test_mla_attention(1000, false);
    test_mla_attention(1000, true);
    test_moe_topk_sigmoid();
  });
  std::printf("\n%s (%d failure%s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures,
              g_failures == 1 ? "" : "s");
  return g_failures ? 1 : 0;
}
