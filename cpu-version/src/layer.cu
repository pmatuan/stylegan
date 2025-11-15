#include <immintrin.h>
#include <omp.h>
#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "layer.h"

#define ITILESIZE (16)
#define JTILESIZE (1024)
#define KTILESIZE (16)

static float *input_buf = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *output_buf_ = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *Ubuf = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *style_scaled = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *style_sq = (float *)aligned_alloc(64, 37748736 * sizeof(float));

void MatMul(const float *A, const float *B, float *C, int M, int N, int K,
            int _ITILESIZE = ITILESIZE, int _JTILESIZE = JTILESIZE,
            int _KTILESIZE = KTILESIZE) {
#pragma omp parallel for schedule(static) collapse(2)
  for (int ii = 0; ii < M; ii += _ITILESIZE) {
    for (int jj = 0; jj < N; jj += _JTILESIZE) {
      for (int kk = 0; kk < K; kk += _KTILESIZE) {
        int i_end = (ii + _ITILESIZE < M) ? ii + _ITILESIZE : M;
        int k_end = (kk + _KTILESIZE < K) ? kk + _KTILESIZE : K;
        int j_end = (jj + _JTILESIZE < N) ? jj + _JTILESIZE : N;

        int i = ii;
        // Main i-loop, unrolled by 4
        for (; i + 3 < i_end; i += 4) {
          int k = kk;
          // Main k-loop, unrolled by 4
          for (; k + 3 < k_end; k += 4) {
            const int row0_offset = i * K + k;
            const int row1_offset = row0_offset + K;
            const int row2_offset = row1_offset + K;
            const int row3_offset = row2_offset + K;

            __m128 a_row0 = _mm_load_ps(&A[row0_offset]);
            __m128 a_row1 = _mm_load_ps(&A[row1_offset]);
            __m128 a_row2 = _mm_load_ps(&A[row2_offset]);
            __m128 a_row3 = _mm_load_ps(&A[row3_offset]);
            // Unpack and broadcast logic
            __m256 a00_vec = _mm256_set1_ps(_mm_cvtss_f32(a_row0));
            __m256 a01_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row0, a_row0, 0x55)));
            __m256 a02_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row0, a_row0, 0xAA)));
            __m256 a03_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row0, a_row0, 0xFF)));

            __m256 a10_vec = _mm256_set1_ps(_mm_cvtss_f32(a_row1));
            __m256 a11_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row1, a_row1, 0x55)));
            __m256 a12_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row1, a_row1, 0xAA)));
            __m256 a13_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row1, a_row1, 0xFF)));

            __m256 a20_vec = _mm256_set1_ps(_mm_cvtss_f32(a_row2));
            __m256 a21_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row2, a_row2, 0x55)));
            __m256 a22_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row2, a_row2, 0xAA)));
            __m256 a23_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row2, a_row2, 0xFF)));

            __m256 a30_vec = _mm256_set1_ps(_mm_cvtss_f32(a_row3));
            __m256 a31_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row3, a_row3, 0x55)));
            __m256 a32_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row3, a_row3, 0xAA)));
            __m256 a33_vec = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(a_row3, a_row3, 0xFF)));

            int j = jj;
            for (; j + 15 < j_end; j += 16) {
              // --- 4x4x16 SIMD KERNEL ---

              const int col0_offset = k * N + j;
              const int col1_offset = col0_offset + N;
              const int col2_offset = col1_offset + N;
              const int col3_offset = col2_offset + N;

              const int c_row0_offset = i * N + j;
              const int c_row1_offset = c_row0_offset + N;
              const int c_row2_offset = c_row1_offset + N;
              const int c_row3_offset = c_row2_offset + N;

              // Load B matrix data (two 8-element vectors per row)
              __m256 b0_low = _mm256_load_ps(&B[col0_offset]);
              __m256 b0_high = _mm256_load_ps(&B[col0_offset + 8]);
              __m256 b1_low = _mm256_load_ps(&B[col1_offset]);
              __m256 b1_high = _mm256_load_ps(&B[col1_offset + 8]);
              __m256 b2_low = _mm256_load_ps(&B[col2_offset]);
              __m256 b2_high = _mm256_load_ps(&B[col2_offset + 8]);
              __m256 b3_low = _mm256_load_ps(&B[col3_offset]);
              __m256 b3_high = _mm256_load_ps(&B[col3_offset + 8]);

              // Load C matrix data (two 8-element vectors per row)
              __m256 c0_low = _mm256_load_ps(&C[c_row0_offset]);
              __m256 c0_high = _mm256_load_ps(&C[c_row0_offset + 8]);
              __m256 c1_low = _mm256_load_ps(&C[c_row1_offset]);
              __m256 c1_high = _mm256_load_ps(&C[c_row1_offset + 8]);
              __m256 c2_low = _mm256_load_ps(&C[c_row2_offset]);
              __m256 c2_high = _mm256_load_ps(&C[c_row2_offset + 8]);
              __m256 c3_low = _mm256_load_ps(&C[c_row3_offset]);
              __m256 c3_high = _mm256_load_ps(&C[c_row3_offset + 8]);

              // FMA operations for low 8 elements
              c0_low = _mm256_fmadd_ps(a00_vec, b0_low, c0_low);
              c1_low = _mm256_fmadd_ps(a10_vec, b0_low, c1_low);
              c2_low = _mm256_fmadd_ps(a20_vec, b0_low, c2_low);
              c3_low = _mm256_fmadd_ps(a30_vec, b0_low, c3_low);
              c0_low = _mm256_fmadd_ps(a01_vec, b1_low, c0_low);
              c1_low = _mm256_fmadd_ps(a11_vec, b1_low, c1_low);
              c2_low = _mm256_fmadd_ps(a21_vec, b1_low, c2_low);
              c3_low = _mm256_fmadd_ps(a31_vec, b1_low, c3_low);
              c0_low = _mm256_fmadd_ps(a02_vec, b2_low, c0_low);
              c1_low = _mm256_fmadd_ps(a12_vec, b2_low, c1_low);
              c2_low = _mm256_fmadd_ps(a22_vec, b2_low, c2_low);
              c3_low = _mm256_fmadd_ps(a32_vec, b2_low, c3_low);
              c0_low = _mm256_fmadd_ps(a03_vec, b3_low, c0_low);
              c1_low = _mm256_fmadd_ps(a13_vec, b3_low, c1_low);
              c2_low = _mm256_fmadd_ps(a23_vec, b3_low, c2_low);
              c3_low = _mm256_fmadd_ps(a33_vec, b3_low, c3_low);

              // FMA operations for high 8 elements
              c0_high = _mm256_fmadd_ps(a00_vec, b0_high, c0_high);
              c1_high = _mm256_fmadd_ps(a10_vec, b0_high, c1_high);
              c2_high = _mm256_fmadd_ps(a20_vec, b0_high, c2_high);
              c3_high = _mm256_fmadd_ps(a30_vec, b0_high, c3_high);
              c0_high = _mm256_fmadd_ps(a01_vec, b1_high, c0_high);
              c1_high = _mm256_fmadd_ps(a11_vec, b1_high, c1_high);
              c2_high = _mm256_fmadd_ps(a21_vec, b1_high, c2_high);
              c3_high = _mm256_fmadd_ps(a31_vec, b1_high, c3_high);
              c0_high = _mm256_fmadd_ps(a02_vec, b2_high, c0_high);
              c1_high = _mm256_fmadd_ps(a12_vec, b2_high, c1_high);
              c2_high = _mm256_fmadd_ps(a22_vec, b2_high, c2_high);
              c3_high = _mm256_fmadd_ps(a32_vec, b2_high, c3_high);
              c0_high = _mm256_fmadd_ps(a03_vec, b3_high, c0_high);
              c1_high = _mm256_fmadd_ps(a13_vec, b3_high, c1_high);
              c2_high = _mm256_fmadd_ps(a23_vec, b3_high, c2_high);
              c3_high = _mm256_fmadd_ps(a33_vec, b3_high, c3_high);

              // Store results back to C matrix
              _mm256_store_ps(&C[c_row0_offset], c0_low);
              _mm256_store_ps(&C[c_row0_offset + 8], c0_high);
              _mm256_store_ps(&C[c_row1_offset], c1_low);
              _mm256_store_ps(&C[c_row1_offset + 8], c1_high);
              _mm256_store_ps(&C[c_row2_offset], c2_low);
              _mm256_store_ps(&C[c_row2_offset + 8], c2_high);
              _mm256_store_ps(&C[c_row3_offset], c3_low);
              _mm256_store_ps(&C[c_row3_offset + 8], c3_high);
            }
            // j-remainder loop - handle remaining columns for current 4x4 i,k
            // block
            for (; j < j_end; j++) {
              for (int k_s = k; k_s < k + 4; k_s++) {
                C[i * N + j] += A[i * K + k_s] * B[k_s * N + j];
                C[(i + 1) * N + j] += A[(i + 1) * K + k_s] * B[k_s * N + j];
                C[(i + 2) * N + j] += A[(i + 2) * K + k_s] * B[k_s * N + j];
                C[(i + 3) * N + j] += A[(i + 3) * K + k_s] * B[k_s * N + j];
              }
            }
          }
          // k-remainder loop - handle remaining k elements for current i block
          for (; k < k_end; k++) {
            for (int j = jj; j < j_end; j++) {
              C[i * N + j] += A[i * K + k] * B[k * N + j];
              C[(i + 1) * N + j] += A[(i + 1) * K + k] * B[k * N + j];
              C[(i + 2) * N + j] += A[(i + 2) * K + k] * B[k * N + j];
              C[(i + 3) * N + j] += A[(i + 3) * K + k] * B[k * N + j];
            }
          }
        }
        // i-remainder loop - handle remaining rows
        for (; i < i_end; i++) {
          for (int k = kk; k < k_end; k++) {
            for (int j = jj; j < j_end; j++) {
              C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
          }
        }
      }
    }
  }
}

static inline void postOperationsStyledConv(Tensor *out, const Tensor *noise,
                                            const Tensor *bias) {
  const int C = out->shape[1];
  const int H = out->shape[2];
  const int W = out->shape[3];

  const float negative_slope = 0.2f;
  const float gain = sqrtf(2.0f);

  __m256 vneg = _mm256_set1_ps(negative_slope);
  __m256 vgain = _mm256_set1_ps(gain);
  __m256 vzero = _mm256_set1_ps(0.0f);

#pragma omp parallel for collapse(2)
  for (int c = 0; c < C; ++c) {
    for (int h = 0; h < H; ++h) {
      const float b = bias->buf[c];
      __m256 vbias = _mm256_set1_ps(b);

      float *outrow = &out->buf[(size_t)c * H * W + (size_t)h * W];
      const float *nrow = &noise->buf[(size_t)h * W];

      int w = 0;
      for (; w + 8 <= W; w += 8) {
        __m256 vo = _mm256_loadu_ps(outrow + w);
        __m256 vn = _mm256_loadu_ps(nrow + w);

        __m256 v = _mm256_add_ps(_mm256_add_ps(vo, vn), vbias);
        __m256 mask = _mm256_cmp_ps(v, vzero, _CMP_LT_OQ);
        __m256 vnegv = _mm256_mul_ps(v, vneg);
        v = _mm256_blendv_ps(v, vnegv, mask);
        v = _mm256_mul_ps(v, vgain);
        _mm256_storeu_ps(outrow + w, v);
      }
      for (; w < W; ++w) {
        float v = outrow[w] + nrow[w] + b;
        if (v < 0.f) v *= negative_slope;
        outrow[w] = v * gain;
      }
    }
  }
}

static inline void winograd_filter_transform(const float g[3][3],
                                             float U[4][4]) {
  float T[4][3];
  // for (int j = 0; j < 3; ++j) {
  //   float g0 = g[0][j], g1 = g[1][j], g2 = g[2][j];
  //   T[0][j] = g0;
  //   T[1][j] = 0.5f * (g0 + g1 + g2);
  //   T[2][j] = 0.5f * (g0 - g1 + g2);
  //   T[3][j] = g2;
  // }
  float g00 = g[0][0], g10 = g[1][0], g20 = g[2][0];
  float s0 = g00 + g20;
  T[0][0] = g00;
  T[1][0] = 0.5f * (s0 + g10);
  T[2][0] = 0.5f * (s0 - g10);
  T[3][0] = g20;

  float g01 = g[0][1], g11 = g[1][1], g21 = g[2][1];
  float s1 = g01 + g21;
  T[0][1] = g01;
  T[1][1] = 0.5f * (s1 + g11);
  T[2][1] = 0.5f * (s1 - g11);
  T[3][1] = g21;

  float g02 = g[0][2], g12 = g[1][2], g22 = g[2][2];
  float s2 = g02 + g22;
  T[0][2] = g02;
  T[1][2] = 0.5f * (s2 + g12);
  T[2][2] = 0.5f * (s2 - g12);
  T[3][2] = g22;

  // for (int i = 0; i < 4; ++i) {
  //   float a = T[i][0], b = T[i][1], c = T[i][2];
  //   U[i][0] = a;
  //   U[i][1] = 0.5f * (a + b + c);
  //   U[i][2] = 0.5f * (a - b + c);
  //   U[i][3] = c;
  // }
  float a0 = T[0][0], b0 = T[0][1], c0 = T[0][2];
  float q0 = a0 + c0;
  U[0][0] = a0;
  U[0][1] = 0.5f * (q0 + b0);
  U[0][2] = 0.5f * (q0 - b0);
  U[0][3] = c0;

  float a1 = T[1][0], b1 = T[1][1], c1 = T[1][2];
  float q1 = a1 + c1;
  U[1][0] = a1;
  U[1][1] = 0.5f * (q1 + b1);
  U[1][2] = 0.5f * (q1 - b1);
  U[1][3] = c1;

  float a2 = T[2][0], b2 = T[2][1], c2 = T[2][2];
  float q2 = a2 + c2;
  U[2][0] = a2;
  U[2][1] = 0.5f * (q2 + b2);
  U[2][2] = 0.5f * (q2 - b2);
  U[2][3] = c2;

  float a3 = T[3][0], b3 = T[3][1], c3 = T[3][2];
  float q3 = a3 + c3;
  U[3][0] = a3;
  U[3][1] = 0.5f * (q3 + b3);
  U[3][2] = 0.5f * (q3 - b3);
  U[3][3] = c3;
}

static inline void winograd_input_transform(const float *d, int ld,
                                            float V[4][4]) {
  float X[4][4];
  // for (int j = 0; j < 4; ++j) {
  //   float d0 = d[0 * ld + j];
  //   float d1 = d[1 * ld + j];
  //   float d2 = d[2 * ld + j];
  //   float d3 = d[3 * ld + j];
  //   X[0][j] = d0 - d2;
  //   X[1][j] = d1 + d2;
  //   X[2][j] = -d1 + d2;
  //   X[3][j] = d1 - d3;
  // }
  float d00 = d[0 * ld + 0];
  float d10 = d[1 * ld + 0];
  float d20 = d[2 * ld + 0];
  float d30 = d[3 * ld + 0];
  X[0][0] = d00 - d20;
  X[1][0] = d10 + d20;
  X[2][0] = -d10 + d20;
  X[3][0] = d10 - d30;

  float d01 = d[0 * ld + 1];
  float d11 = d[1 * ld + 1];
  float d21 = d[2 * ld + 1];
  float d31 = d[3 * ld + 1];
  X[0][1] = d01 - d21;
  X[1][1] = d11 + d21;
  X[2][1] = -d11 + d21;
  X[3][1] = d11 - d31;

  float d02 = d[0 * ld + 2];
  float d12 = d[1 * ld + 2];
  float d22 = d[2 * ld + 2];
  float d32 = d[3 * ld + 2];
  X[0][2] = d02 - d22;
  X[1][2] = d12 + d22;
  X[2][2] = -d12 + d22;
  X[3][2] = d12 - d32;

  float d03 = d[0 * ld + 3];
  float d13 = d[1 * ld + 3];
  float d23 = d[2 * ld + 3];
  float d33 = d[3 * ld + 3];
  X[0][3] = d03 - d23;
  X[1][3] = d13 + d23;
  X[2][3] = -d13 + d23;
  X[3][3] = d13 - d33;

  // for (int i = 0; i < 4; ++i) {
  //   float x0 = X[i][0], x1 = X[i][1], x2 = X[i][2], x3 = X[i][3];
  //   V[i][0] = x0 - x2;
  //   V[i][1] = x1 + x2;
  //   V[i][2] = -x1 + x2;
  //   V[i][3] = x1 - x3;
  // }
  float x00 = X[0][0], x01 = X[0][1], x02 = X[0][2], x03 = X[0][3];
  float s0 = x01 + x02, d0 = x00 - x02, t0 = x02 - x01, u0 = x01 - x03;
  V[0][0] = d0;
  V[0][1] = s0;
  V[0][2] = t0;
  V[0][3] = u0;

  float x10 = X[1][0], x11 = X[1][1], x12 = X[1][2], x13 = X[1][3];
  float s1 = x11 + x12, d1 = x10 - x12, t1 = x12 - x11, u1 = x11 - x13;
  V[1][0] = d1;
  V[1][1] = s1;
  V[1][2] = t1;
  V[1][3] = u1;

  float x20 = X[2][0], x21 = X[2][1], x22 = X[2][2], x23 = X[2][3];
  float s2 = x21 + x22, d2 = x20 - x22, t2 = x22 - x21, u2 = x21 - x23;
  V[2][0] = d2;
  V[2][1] = s2;
  V[2][2] = t2;
  V[2][3] = u2;

  float x30 = X[3][0], x31 = X[3][1], x32 = X[3][2], x33 = X[3][3];
  float s3 = x31 + x32, d3 = x30 - x32, t3 = x32 - x31, u3 = x31 - x33;
  V[3][0] = d3;
  V[3][1] = s3;
  V[3][2] = t3;
  V[3][3] = u3;
}

static inline void winograd_output_transform(const float *M, float Y[2][2]) {
  float T[2][4];

  // for (int j = 0; j < 4; j++) {
  //   T[0][j] = M[j] + M[j + 4] + M[j + 8];
  //   T[1][j] = M[j + 4] - M[j + 8] - M[j + 12];
  // }
  float M0 = M[0], M4 = M[4], M8 = M[8], M12 = M[12];
  T[0][0] = M0 + M4 + M8;
  T[1][0] = M4 - M8 - M12;

  float M1 = M[1], M5 = M[5], M9 = M[9], M13 = M[13];
  T[0][1] = M1 + M5 + M9;
  T[1][1] = M5 - M9 - M13;

  float M2 = M[2], M6 = M[6], M10 = M[10], M14 = M[14];
  T[0][2] = M2 + M6 + M10;
  T[1][2] = M6 - M10 - M14;

  float M3 = M[3], M7 = M[7], M11 = M[11], M15 = M[15];
  T[0][3] = M3 + M7 + M11;
  T[1][3] = M7 - M11 - M15;

  // for (int i = 0; i < 2; i++) {
  //   Y[i][0] = T[i][0] + T[i][1] + T[i][2];
  //   Y[i][1] = T[i][1] - T[i][2] - T[i][3];
  // }
  float t00 = T[0][0], t01 = T[0][1], t02 = T[0][2], t03 = T[0][3];
  Y[0][0] = t00 + t01 + t02;
  Y[0][1] = t01 - t02 - t03;

  float t10 = T[1][0], t11 = T[1][1], t12 = T[1][2], t13 = T[1][3];
  Y[1][0] = t10 + t11 + t12;
  Y[1][1] = t11 - t12 - t13;
}

static void Conv2d_1x1(Tensor *input, Tensor *weight, Tensor *bias,
                       Tensor *output, bool has_bias) {
  const int N = input->shape[0];
  const int C = input->shape[1];
  const int H = input->shape[2];
  const int W = input->shape[3];
  const int K = weight->shape[0];

  const size_t n_stride_in = (size_t)C * H * W;
  const size_t c_stride_in = (size_t)H * W;
  const size_t n_stride_out = (size_t)K * H * W;
  const size_t k_stride_out = (size_t)H * W;

  const int K_even = K & ~1;

#pragma omp parallel for collapse(3) schedule(static)
  for (int n = 0; n < N; ++n) {
    for (int k0 = 0; k0 <= K_even - 2; k0 += 2) {
      for (int oh = 0; oh < H; ++oh) {
        int ow = 0;
        for (; ow + 7 < W; ow += 8) {
          __m256 y0 = has_bias ? _mm256_set1_ps(bias->buf[k0 + 0])
                               : _mm256_setzero_ps();
          __m256 y1 = has_bias ? _mm256_set1_ps(bias->buf[k0 + 1])
                               : _mm256_setzero_ps();

          for (int c = 0; c < C; ++c) {
            const float *in_ptr =
                &input->buf[(size_t)n * n_stride_in + (size_t)c * c_stride_in +
                            (size_t)oh * W + ow];
            __m256 x = _mm256_load_ps(in_ptr);

            const float w0c = weight->buf[(size_t)(k0 + 0) * C + c];
            const float w1c = weight->buf[(size_t)(k0 + 1) * C + c];
            __m256 w0 = _mm256_set1_ps(w0c);
            __m256 w1 = _mm256_set1_ps(w1c);

            y0 = _mm256_fmadd_ps(x, w0, y0);
            y1 = _mm256_fmadd_ps(x, w1, y1);
          }

          float *out0 = &output->buf[(size_t)n * n_stride_out +
                         (size_t)(k0 + 0) * k_stride_out + (size_t)oh * W + ow];
          float *out1 = &output->buf[(size_t)n * n_stride_out +
                         (size_t)(k0 + 1) * k_stride_out + (size_t)oh * W + ow];
          _mm256_store_ps(out0, y0);
          _mm256_store_ps(out1, y1);
        }
        for (; ow < W; ++ow) {
          float o0 = has_bias ? bias->buf[k0 + 0] : 0.f;
          float o1 = has_bias ? bias->buf[k0 + 1] : 0.f;
          for (int c = 0; c < C; ++c) {
            float ii =
                input->buf[(size_t)n * n_stride_in + (size_t)c * c_stride_in +
                           (size_t)oh * W + ow];
            o0 += ii * weight->buf[(size_t)(k0 + 0) * C + c];
            o1 += ii * weight->buf[(size_t)(k0 + 1) * C + c];
          }
          output->buf[(size_t)n * n_stride_out +
                      (size_t)(k0 + 0) * k_stride_out + (size_t)oh * W + ow] = o0;
          output->buf[(size_t)n * n_stride_out +
                      (size_t)(k0 + 1) * k_stride_out + (size_t)oh * W + ow] = o1;
        }
      }
    }
  }

#pragma omp parallel for collapse(3) schedule(static)
  for (int n = 0; n < N; ++n) {
    for (int k = K_even; k < K; ++k) {
      for (int oh = 0; oh < H; ++oh) {
        int ow = 0;
        for (; ow + 7 < W; ow += 8) {
          __m256 y =
              has_bias ? _mm256_set1_ps(bias->buf[k]) : _mm256_setzero_ps();
          for (int c = 0; c < C; ++c) {
            const float *in_ptr = &input->buf[(size_t)n * (size_t)C * H * W + (size_t)c * H * W +
                            (size_t)oh * W + ow];
            __m256 x = _mm256_load_ps(in_ptr);
            __m256 wv = _mm256_set1_ps(weight->buf[(size_t)k * C + c]);
            y = _mm256_fmadd_ps(x, wv, y);
          }
          float *o = &output->buf[(size_t)n * (size_t)K * H * W +
                                  (size_t)k * H * W + (size_t)oh * W + ow];
          _mm256_store_ps(o, y);
        }
        for (; ow < W; ++ow) {
          float o = has_bias ? bias->buf[k] : 0.f;
          for (int c = 0; c < C; ++c) {
            float ii = input->buf[(size_t)n * (size_t)C * H * W +
                                  (size_t)c * H * W + (size_t)oh * W + ow];
            o += ii * weight->buf[(size_t)k * C + c];
          }
          output->buf[(size_t)n * (size_t)K * H * W + (size_t)k * H * W +
                      (size_t)oh * W + ow] = o;
        }
      }
    }
  }
}

static void Conv2d_Winograd_3x3s1(Tensor *input, Tensor *weight, Tensor *bias,
                                  Tensor *output, int pad, bool has_bias) {
  const int N = input->shape[0];
  const int C = input->shape[1];
  const int H = input->shape[2];
  const int W = input->shape[3];
  const int K = weight->shape[0];
  const int OH = output->shape[2];
  const int OW = output->shape[3];

#pragma omp parallel for collapse(2)
  for (int k = 0; k < K; ++k) {
    for (int c = 0; c < C; ++c) {
      float g[3][3];
      // for (int r = 0; r < 3; ++r)
      //   for (int s = 0; s < 3; ++s)
      //     g[r][s] = weight->buf[k * C * R * S + c * R * S + r * S + s];
      int base = (k * C + c) * 9;
      g[0][0] = weight->buf[base + 0];
      g[0][1] = weight->buf[base + 1];
      g[0][2] = weight->buf[base + 2];
      g[1][0] = weight->buf[base + 3];
      g[1][1] = weight->buf[base + 4];
      g[1][2] = weight->buf[base + 5];
      g[2][0] = weight->buf[base + 6];
      g[2][1] = weight->buf[base + 7];
      g[2][2] = weight->buf[base + 8];


      float U[4][4];
      winograd_filter_transform(g, U);

      float *dst = &Ubuf[(k * C + c) * 16];
      // for (int i = 0; i < 4; ++i)
      //   for (int j = 0; j < 4; ++j) dst[i * 4 + j] = U[i][j];
      dst[0]  = U[0][0];
      dst[1]  = U[0][1];
      dst[2]  = U[0][2];
      dst[3]  = U[0][3];
      dst[4]  = U[1][0];
      dst[5]  = U[1][1];
      dst[6]  = U[1][2];
      dst[7]  = U[1][3];
      dst[8]  = U[2][0];
      dst[9]  = U[2][1];
      dst[10] = U[2][2];
      dst[11] = U[2][3];
      dst[12] = U[3][0];
      dst[13] = U[3][1];
      dst[14] = U[3][2];
      dst[15] = U[3][3];
    }
  }

  for (int n = 0; n < N; ++n) {
    const int tileH = (OH + 1) / 2;
    const int tileW = (OW + 1) / 2;

#pragma omp parallel
    {
      int tid = omp_get_thread_num();
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(tid, &cpuset);
      sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
      size_t Vtile_size = (size_t)C * 16 * sizeof(float);
      if (Vtile_size % 64 != 0) Vtile_size = ((Vtile_size + 63) / 64) * 64;
      float *Vtile = (float *)aligned_alloc(64, Vtile_size);

      alignas(64) float d[4][4];
      alignas(64) float V[4][4];

#pragma omp for collapse(2) schedule(static)
      for (int th = 0; th < tileH; ++th) {
        for (int tw = 0; tw < tileW; ++tw) {
          const int in_y0 = th * 2;
          const int in_x0 = tw * 2;

          for (int c = 0; c < C; ++c) {
            for (int i = 0; i < 4; ++i) {
              const int sy = in_y0 + i - pad;
              for (int j = 0; j < 4; ++j) {
                const int sx = in_x0 + j - pad;
                float val = 0.f;
                if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
                  val = input->buf[n * C * H * W + c * H * W + sy * W + sx];
                }
                d[i][j] = val;
              }
            }
            winograd_input_transform(&d[0][0], 4, V);

            float *dst = &Vtile[c * 16];
            // for (int i = 0; i < 4; ++i)
            //   for (int j = 0; j < 4; ++j) dst[i * 4 + j] = V[i][j];
            dst[0] = V[0][0];
            dst[1] = V[0][1];
            dst[2] = V[0][2];
            dst[3] = V[0][3];
            dst[4] = V[1][0];
            dst[5] = V[1][1];
            dst[6] = V[1][2];
            dst[7] = V[1][3];
            dst[8] = V[2][0];
            dst[9] = V[2][1];
            dst[10] = V[2][2];
            dst[11] = V[2][3];
            dst[12] = V[3][0];
            dst[13] = V[3][1];
            dst[14] = V[3][2];
            dst[15] = V[3][3];
          }

          const int oh_base = th * 2;
          const int ow_base = tw * 2;
          int k = 0;

          for (; k + 3 < K; k += 4) {
            __m256 m0_0 = _mm256_setzero_ps(), m1_0 = _mm256_setzero_ps();
            __m256 m0_1 = _mm256_setzero_ps(), m1_1 = _mm256_setzero_ps();
            __m256 m0_2 = _mm256_setzero_ps(), m1_2 = _mm256_setzero_ps();
            __m256 m0_3 = _mm256_setzero_ps(), m1_3 = _mm256_setzero_ps();

            int c = 0;
            for (; c + 1 < C; c += 2) {
              const float *Vc0 = &Vtile[(c + 0) * 16];
              const float *Vc1 = &Vtile[(c + 1) * 16];
              __m256 v0_c0 = _mm256_load_ps(Vc0 + 0);
              __m256 v1_c0 = _mm256_load_ps(Vc0 + 8);
              __m256 v0_c1 = _mm256_load_ps(Vc1 + 0);
              __m256 v1_c1 = _mm256_load_ps(Vc1 + 8);

              const float *U00 = &Ubuf[((k + 0) * C + (c + 0)) * 16];
              const float *U01 = &Ubuf[((k + 0) * C + (c + 1)) * 16];
              __m256 u00 = _mm256_load_ps(U00 + 0);
              __m256 u01 = _mm256_load_ps(U00 + 8);
              __m256 u02 = _mm256_load_ps(U01 + 0);
              __m256 u03 = _mm256_load_ps(U01 + 8);
              m0_0 = _mm256_fmadd_ps(u00, v0_c0, m0_0);
              m1_0 = _mm256_fmadd_ps(u01, v1_c0, m1_0);
              m0_0 = _mm256_fmadd_ps(u02, v0_c1, m0_0);
              m1_0 = _mm256_fmadd_ps(u03, v1_c1, m1_0);

              const float *U10 = &Ubuf[((k + 1) * C + (c + 0)) * 16];
              const float *U11 = &Ubuf[((k + 1) * C + (c + 1)) * 16];
              __m256 u10 = _mm256_load_ps(U10 + 0);
              __m256 u11 = _mm256_load_ps(U10 + 8);
              __m256 u12 = _mm256_load_ps(U11 + 0);
              __m256 u13 = _mm256_load_ps(U11 + 8);
              m0_1 = _mm256_fmadd_ps(u10, v0_c0, m0_1);
              m1_1 = _mm256_fmadd_ps(u11, v1_c0, m1_1);
              m0_1 = _mm256_fmadd_ps(u12, v0_c1, m0_1);
              m1_1 = _mm256_fmadd_ps(u13, v1_c1, m1_1);

              const float *U20 = &Ubuf[((k + 2) * C + (c + 0)) * 16];
              const float *U21 = &Ubuf[((k + 2) * C + (c + 1)) * 16];
              __m256 u20 = _mm256_load_ps(U20 + 0);
              __m256 u21 = _mm256_load_ps(U20 + 8);
              __m256 u22 = _mm256_load_ps(U21 + 0);
              __m256 u23 = _mm256_load_ps(U21 + 8);
              m0_2 = _mm256_fmadd_ps(u20, v0_c0, m0_2);
              m1_2 = _mm256_fmadd_ps(u21, v1_c0, m1_2);
              m0_2 = _mm256_fmadd_ps(u22, v0_c1, m0_2);
              m1_2 = _mm256_fmadd_ps(u23, v1_c1, m1_2);

              const float *U30 = &Ubuf[((k + 3) * C + (c + 0)) * 16];
              const float *U31 = &Ubuf[((k + 3) * C + (c + 1)) * 16];
              __m256 u30 = _mm256_load_ps(U30 + 0);
              __m256 u31 = _mm256_load_ps(U30 + 8);
              __m256 u32 = _mm256_load_ps(U31 + 0);
              __m256 u33 = _mm256_load_ps(U31 + 8);
              m0_3 = _mm256_fmadd_ps(u30, v0_c0, m0_3);
              m1_3 = _mm256_fmadd_ps(u31, v1_c0, m1_3);
              m0_3 = _mm256_fmadd_ps(u32, v0_c1, m0_3);
              m1_3 = _mm256_fmadd_ps(u33, v1_c1, m1_3);
            }
            for (; c < C; ++c) {
              const float *Vc = &Vtile[c * 16];
              __m256 v0 = _mm256_load_ps(Vc + 0);
              __m256 v1 = _mm256_load_ps(Vc + 8);

              const float *U0 = &Ubuf[((k + 0) * C + c) * 16];
              const float *U1 = &Ubuf[((k + 1) * C + c) * 16];
              const float *U2 = &Ubuf[((k + 2) * C + c) * 16];
              const float *U3 = &Ubuf[((k + 3) * C + c) * 16];

              __m256 u00 = _mm256_load_ps(U0 + 0);
              __m256 u01 = _mm256_load_ps(U0 + 8);
              __m256 u10 = _mm256_load_ps(U1 + 0);
              __m256 u11 = _mm256_load_ps(U1 + 8);
              __m256 u20 = _mm256_load_ps(U2 + 0);
              __m256 u21 = _mm256_load_ps(U2 + 8);
              __m256 u30 = _mm256_load_ps(U3 + 0);
              __m256 u31 = _mm256_load_ps(U3 + 8);

              m0_0 = _mm256_fmadd_ps(u00, v0, m0_0);
              m1_0 = _mm256_fmadd_ps(u01, v1, m1_0);
              m0_1 = _mm256_fmadd_ps(u10, v0, m0_1);
              m1_1 = _mm256_fmadd_ps(u11, v1, m1_1);
              m0_2 = _mm256_fmadd_ps(u20, v0, m0_2);
              m1_2 = _mm256_fmadd_ps(u21, v1, m1_2);
              m0_3 = _mm256_fmadd_ps(u30, v0, m0_3);
              m1_3 = _mm256_fmadd_ps(u31, v1, m1_3);
            }

            alignas(64) float Mflat[16];

            _mm256_store_ps(Mflat + 0, m0_0);
            _mm256_store_ps(Mflat + 8, m1_0);
            {
              float Yt[2][2];
              winograd_output_transform(Mflat, Yt);
              for (int i = 0; i < 2; ++i) {
                const int oh = oh_base + i;
                if (oh >= OH) continue;
                for (int j = 0; j < 2; ++j) {
                  const int ow = ow_base + j;
                  if (ow >= OW) continue;
                  float v = Yt[i][j] + (has_bias ? bias->buf[k + 0] : 0.f);
                  output->buf[n * K * OH * OW + (k + 0) * OH * OW + oh * OW +
                              ow] = v;
                }
              }
            }

            _mm256_store_ps(Mflat + 0, m0_1);
            _mm256_store_ps(Mflat + 8, m1_1);
            {
              float Yt[2][2];
              winograd_output_transform(Mflat, Yt);
              for (int i = 0; i < 2; ++i) {
                const int oh = oh_base + i;
                if (oh >= OH) continue;
                for (int j = 0; j < 2; ++j) {
                  const int ow = ow_base + j;
                  if (ow >= OW) continue;
                  float v = Yt[i][j] + (has_bias ? bias->buf[k + 1] : 0.f);
                  output->buf[n * K * OH * OW + (k + 1) * OH * OW + oh * OW +
                              ow] = v;
                }
              }
            }

            _mm256_store_ps(Mflat + 0, m0_2);
            _mm256_store_ps(Mflat + 8, m1_2);
            {
              float Yt[2][2];
              winograd_output_transform(Mflat, Yt);
              for (int i = 0; i < 2; ++i) {
                const int oh = oh_base + i;
                if (oh >= OH) continue;
                for (int j = 0; j < 2; ++j) {
                  const int ow = ow_base + j;
                  if (ow >= OW) continue;
                  float v = Yt[i][j] + (has_bias ? bias->buf[k + 2] : 0.f);
                  output->buf[n * K * OH * OW + (k + 2) * OH * OW + oh * OW +
                              ow] = v;
                }
              }
            }

            _mm256_store_ps(Mflat + 0, m0_3);
            _mm256_store_ps(Mflat + 8, m1_3);
            {
              float Yt[2][2];
              winograd_output_transform(Mflat, Yt);
              for (int i = 0; i < 2; ++i) {
                const int oh = oh_base + i;
                if (oh >= OH) continue;
                for (int j = 0; j < 2; ++j) {
                  const int ow = ow_base + j;
                  if (ow >= OW) continue;
                  float v = Yt[i][j] + (has_bias ? bias->buf[k + 3] : 0.f);
                  output->buf[n * K * OH * OW + (k + 3) * OH * OW + oh * OW +
                              ow] = v;
                }
              }
            }
          }

          for (; k + 1 < K; k += 2) {
            __m256 m0_0 = _mm256_setzero_ps(), m1_0 = _mm256_setzero_ps();
            __m256 m0_1 = _mm256_setzero_ps(), m1_1 = _mm256_setzero_ps();

            int c = 0;
            for (; c + 1 < C; c += 2) {
              const float *Vc0 = &Vtile[(c + 0) * 16];
              const float *Vc1 = &Vtile[(c + 1) * 16];
              __m256 v0_c0 = _mm256_load_ps(Vc0 + 0);
              __m256 v1_c0 = _mm256_load_ps(Vc0 + 8);
              __m256 v0_c1 = _mm256_load_ps(Vc1 + 0);
              __m256 v1_c1 = _mm256_load_ps(Vc1 + 8);

              const float *U0c0 = &Ubuf[((k + 0) * C + (c + 0)) * 16];
              const float *U0c1 = &Ubuf[((k + 0) * C + (c + 1)) * 16];
              const float *U1c0 = &Ubuf[((k + 1) * C + (c + 0)) * 16];
              const float *U1c1 = &Ubuf[((k + 1) * C + (c + 1)) * 16];

              __m256 u00 = _mm256_load_ps(U0c0 + 0);
              __m256 u01 = _mm256_load_ps(U0c0 + 8);
              __m256 u02 = _mm256_load_ps(U0c1 + 0);
              __m256 u03 = _mm256_load_ps(U0c1 + 8);
              __m256 u10 = _mm256_load_ps(U1c0 + 0);
              __m256 u11 = _mm256_load_ps(U1c0 + 8);
              __m256 u12 = _mm256_load_ps(U1c1 + 0);
              __m256 u13 = _mm256_load_ps(U1c1 + 8);

              m0_0 = _mm256_fmadd_ps(u00, v0_c0, m0_0);
              m1_0 = _mm256_fmadd_ps(u01, v1_c0, m1_0);
              m0_0 = _mm256_fmadd_ps(u02, v0_c1, m0_0);
              m1_0 = _mm256_fmadd_ps(u03, v1_c1, m1_0);

              m0_1 = _mm256_fmadd_ps(u10, v0_c0, m0_1);
              m1_1 = _mm256_fmadd_ps(u11, v1_c0, m1_1);
              m0_1 = _mm256_fmadd_ps(u12, v0_c1, m0_1);
              m1_1 = _mm256_fmadd_ps(u13, v1_c1, m1_1);
            }
            for (; c < C; ++c) {
              const float *Vc = &Vtile[c * 16];
              __m256 v0 = _mm256_load_ps(Vc + 0);
              __m256 v1 = _mm256_load_ps(Vc + 8);

              const float *U0 = &Ubuf[((k + 0) * C + c) * 16];
              const float *U1 = &Ubuf[((k + 1) * C + c) * 16];

              __m256 u00 = _mm256_load_ps(U0 + 0);
              __m256 u01 = _mm256_load_ps(U0 + 8);
              __m256 u10 = _mm256_load_ps(U1 + 0);
              __m256 u11 = _mm256_load_ps(U1 + 8);

              m0_0 = _mm256_fmadd_ps(u00, v0, m0_0);
              m1_0 = _mm256_fmadd_ps(u01, v1, m1_0);
              m0_1 = _mm256_fmadd_ps(u10, v0, m0_1);
              m1_1 = _mm256_fmadd_ps(u11, v1, m1_1);
            }

            alignas(64) float Mflat[16];
            _mm256_store_ps(Mflat + 0, m0_0);
            _mm256_store_ps(Mflat + 8, m1_0);
            {
              float Yt[2][2];
              winograd_output_transform(Mflat, Yt);
              for (int i = 0; i < 2; ++i) {
                const int oh = oh_base + i;
                if (oh >= OH) continue;
                for (int j = 0; j < 2; ++j) {
                  const int ow = ow_base + j;
                  if (ow >= OW) continue;
                  float v = Yt[i][j] + (has_bias ? bias->buf[k + 0] : 0.f);
                  output->buf[n * K * OH * OW + (k + 0) * OH * OW + oh * OW +
                              ow] = v;
                }
              }
            }
            _mm256_store_ps(Mflat + 0, m0_1);
            _mm256_store_ps(Mflat + 8, m1_1);
            {
              float Yt[2][2];
              winograd_output_transform(Mflat, Yt);
              for (int i = 0; i < 2; ++i) {
                const int oh = oh_base + i;
                if (oh >= OH) continue;
                for (int j = 0; j < 2; ++j) {
                  const int ow = ow_base + j;
                  if (ow >= OW) continue;
                  float v = Yt[i][j] + (has_bias ? bias->buf[k + 1] : 0.f);
                  output->buf[n * K * OH * OW + (k + 1) * OH * OW + oh * OW +
                              ow] = v;
                }
              }
            }
          }

          for (; k < K; ++k) {
            __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
            int c = 0;
            for (; c + 1 < C; c += 2) {
              const float *Vc0 = &Vtile[(c + 0) * 16];
              const float *Vc1 = &Vtile[(c + 1) * 16];
              __m256 v0_c0 = _mm256_load_ps(Vc0 + 0);
              __m256 v1_c0 = _mm256_load_ps(Vc0 + 8);
              __m256 v0_c1 = _mm256_load_ps(Vc1 + 0);
              __m256 v1_c1 = _mm256_load_ps(Vc1 + 8);

              const float *U0 = &Ubuf[(k * C + (c + 0)) * 16];
              const float *U1 = &Ubuf[(k * C + (c + 1)) * 16];

              __m256 u00 = _mm256_load_ps(U0 + 0);
              __m256 u01 = _mm256_load_ps(U0 + 8);
              __m256 u10 = _mm256_load_ps(U1 + 0);
              __m256 u11 = _mm256_load_ps(U1 + 8);

              m0 = _mm256_fmadd_ps(u00, v0_c0, m0);
              m1 = _mm256_fmadd_ps(u01, v1_c0, m1);
              m0 = _mm256_fmadd_ps(u10, v0_c1, m0);
              m1 = _mm256_fmadd_ps(u11, v1_c1, m1);
            }
            for (; c < C; ++c) {
              const float *Vc = &Vtile[c * 16];
              __m256 v0 = _mm256_load_ps(Vc + 0);
              __m256 v1 = _mm256_load_ps(Vc + 8);

              const float *U = &Ubuf[(k * C + c) * 16];
              __m256 u0 = _mm256_load_ps(U + 0);
              __m256 u1 = _mm256_load_ps(U + 8);

              m0 = _mm256_fmadd_ps(u0, v0, m0);
              m1 = _mm256_fmadd_ps(u1, v1, m1);
            }

            alignas(64) float Mflat[16];
            _mm256_store_ps(Mflat + 0, m0);
            _mm256_store_ps(Mflat + 8, m1);
            float Yt[2][2];
            winograd_output_transform(Mflat, Yt);

            for (int i = 0; i < 2; ++i) {
              const int oh = oh_base + i;
              if (oh >= OH) continue;
              for (int j = 0; j < 2; ++j) {
                const int ow = ow_base + j;
                if (ow >= OW) continue;
                float v = Yt[i][j] + (has_bias ? bias->buf[k] : 0.f);
                output->buf[n * K * OH * OW + k * OH * OW + oh * OW + ow] = v;
              }
            }
          }
        }
      }
      free(Vtile);
    }
  }
}

/*
 * PixelNorm
 * @param [in & out] inout: [N, C]
 * Normalizes the input tensor along dim=1.
 * Equivalent to: input * torch.rsqrt(torch.mean(input ** 2, dim=1,
 * keepdim=True) + 1e-8)
 */

void PixelNorm(Tensor *inout) {
  size_t C = inout->shape[1];
  float *__restrict__ buf = inout->buf;

  // Calculate mean_squares using AVX2 with unrolling
  __m256 sum_vec = _mm256_setzero_ps();
  
  size_t i = 0;
  // Unrolled loop: process 4 AVX2 vectors (32 floats) per iteration
  for (; i + 31 < C; i += 32) {
    __m256 v1 = _mm256_load_ps(&buf[i]);
    __m256 v2 = _mm256_load_ps(&buf[i + 8]);
    __m256 v3 = _mm256_load_ps(&buf[i + 16]);
    __m256 v4 = _mm256_load_ps(&buf[i + 24]);
    
    // Square the values
    v1 = _mm256_mul_ps(v1, v1);
    v2 = _mm256_mul_ps(v2, v2);
    v3 = _mm256_mul_ps(v3, v3);
    v4 = _mm256_mul_ps(v4, v4);
    
    // Accumulate
    sum_vec = _mm256_add_ps(sum_vec, v1);
    sum_vec = _mm256_add_ps(sum_vec, v2);
    sum_vec = _mm256_add_ps(sum_vec, v3);
    sum_vec = _mm256_add_ps(sum_vec, v4);
  }
  
  // Process remaining vectors of 8
  for (; i + 7 < C; i += 8) {
    __m256 v = _mm256_load_ps(&buf[i]);
    v = _mm256_mul_ps(v, v);
    sum_vec = _mm256_add_ps(sum_vec, v);
  }
  
  // Horizontal sum of the AVX2 vector
  __m128 sum128 = _mm_add_ps(_mm256_extractf128_ps(sum_vec, 0), _mm256_extractf128_ps(sum_vec, 1));
  sum128 = _mm_hadd_ps(sum128, sum128);
  sum128 = _mm_hadd_ps(sum128, sum128);
  float mean_squares = _mm_cvtss_f32(sum128);
  
  // Handle remaining elements
  for (; i < C; i++) {
    float val = buf[i];
    mean_squares += val * val;
  }
  
  mean_squares /= C;
  float norm_factor = rsqrtf(mean_squares + 1e-8f);

  // Apply normalization using AVX2 with unrolling
  __m256 norm_vec = _mm256_set1_ps(norm_factor);
  
  i = 0;
  // Unrolled loop: process 4 AVX2 vectors (32 floats) per iteration
  for (; i + 31 < C; i += 32) {
    __m256 v1 = _mm256_load_ps(&buf[i]);
    __m256 v2 = _mm256_load_ps(&buf[i + 8]);
    __m256 v3 = _mm256_load_ps(&buf[i + 16]);
    __m256 v4 = _mm256_load_ps(&buf[i + 24]);
    
    v1 = _mm256_mul_ps(v1, norm_vec);
    v2 = _mm256_mul_ps(v2, norm_vec);
    v3 = _mm256_mul_ps(v3, norm_vec);
    v4 = _mm256_mul_ps(v4, norm_vec);
    
    _mm256_store_ps(&buf[i], v1);
    _mm256_store_ps(&buf[i + 8], v2);
    _mm256_store_ps(&buf[i + 16], v3);
    _mm256_store_ps(&buf[i + 24], v4);
  }
  
  // Process remaining vectors of 8
  for (; i + 7 < C; i += 8) {
    __m256 v = _mm256_load_ps(&buf[i]);
    v = _mm256_mul_ps(v, norm_vec);
    _mm256_store_ps(&buf[i], v);
  }
  
  // Handle remaining elements
  for (; i < C; i++) {
    buf[i] *= norm_factor;
  }
}

/*
 * Upsample and Pad
 * input shape = (N, C, H, W)
 * output shape = (N, C, OH, OW)
 *   where OH = H * up + pad0 + pad1,
 *         OW = W * up + pad0 + pad1
 */
void UpsamplePad(Tensor *input, Tensor *output, int up, int pad0, int pad1) {
  size_t N = input->shape[0];
  size_t C = input->shape[1];
  size_t H = input->shape[2];
  size_t W = input->shape[3];

  size_t OH = up * H + pad0 + pad1;
  size_t OW = up * W + pad0 + pad1;

  // AVX2-optimized memset to zero
  float *output_buf = output->buf;
  size_t total_size = N * C * OH * OW;
  size_t i = 0;
  
  __m256 zero_vec = _mm256_setzero_ps();
  
  // Unrolled AVX2 zero initialization: process 4 vectors (32 floats) per iteration
  for (; i + 31 < total_size; i += 32) {
    _mm256_store_ps(&output_buf[i], zero_vec);
    _mm256_store_ps(&output_buf[i + 8], zero_vec);
    _mm256_store_ps(&output_buf[i + 16], zero_vec);
    _mm256_store_ps(&output_buf[i + 24], zero_vec);
  }
  
  // Process remaining vectors of 8
  for (; i + 7 < total_size; i += 8) {
    _mm256_store_ps(&output_buf[i], zero_vec);
  }
  
  // Handle remaining elements
  for (; i < total_size; i++) {
    output_buf[i] = 0.0f;
  }

#pragma omp parallel for collapse(2)
  for (size_t c = 0; c < C; ++c) {
    for (size_t h = 0; h < H; ++h) {
      float *input_row = &input->buf[c * H * W + h * W];
      float *output_row_base = &output->buf[c * OH * OW + (h * up + pad0) * OW + pad0];
      
      size_t w = 0;
      
      // Unrolled inner loop: process 4 elements per iteration
      for (; w + 3 < W; w += 4) {
        float val0 = input_row[w];
        float val1 = input_row[w + 1];
        float val2 = input_row[w + 2];
        float val3 = input_row[w + 3];
        
        output_row_base[w * up] = val0;
        output_row_base[(w + 1) * up] = val1;
        output_row_base[(w + 2) * up] = val2;
        output_row_base[(w + 3) * up] = val3;
      }
      
      // Handle remaining elements
      for (; w < W; ++w) {
        output_row_base[w * up] = input_row[w];
      }
    }
  }
}

/*
 * Convolution
 * input shape = (N, C, H, W)
 * weight shape = (K, C, R, S)
 * bias shape = (K)
 * output shape = (N, K, OH, OW)
 *   where OH = (H + 2 * pad - dilation * (R - 1) - 1) / stride + 1,
 *         OW = (W + 2 * pad - dilation * (S - 1) - 1) / stride + 1
 */
void Conv2d(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride, int pad, int dilation, bool has_bias) {
  const int N = input->shape[0], C = input->shape[1];
  const int H = input->shape[2], W = input->shape[3];
  const int K = weight->shape[0];
  const int R = weight->shape[2], S = weight->shape[3];
  const int OH = output->shape[2], OW = output->shape[3];

  if (R == 3 && S == 3) {
    Conv2d_Winograd_3x3s1(input, weight, bias, output, pad, has_bias);
    return;
  }
  if (R == 1 && S == 1) {
    Conv2d_1x1(input, weight, bias, output, has_bias);
    return;
  }

  const size_t n_stride_in = (size_t)C * H * W;
  const size_t c_stride_in = (size_t)H * W;
  const size_t n_stride_out = (size_t)K * OH * OW;
  const size_t k_stride_out = (size_t)OH * OW;
  const int K_even = K & ~1;

#pragma omp parallel for collapse(3) schedule(static)
  for (int n = 0; n < N; ++n) {
    for (int k0 = 0; k0 <= K_even - 2; k0 += 2) {
      for (int oh = 0; oh < OH; ++oh) {
        const int h0 = oh - pad;
        int ow = 0;

        for (; ow + 7 < OW; ow += 8) {
          __m256 y0 =
              has_bias ? _mm256_set1_ps(bias->buf[k0 + 0]) : _mm256_setzero_ps();
          __m256 y1 =
              has_bias ? _mm256_set1_ps(bias->buf[k0 + 1]) : _mm256_setzero_ps();

          for (int c = 0; c < C; ++c) {
            const float *wc0 = &weight->buf[(k0 + 0) * C * 16 + c * 16];
            const float *wc1 = &weight->buf[(k0 + 1) * C * 16 + c * 16];

            for (int r = 0; r < 4; ++r) {
              const int h = h0 + r;
              if (h < 0 || h >= H) continue;

              const float *row =
                  &input->buf[n * n_stride_in + c * c_stride_in + h * W];

              __m256 x_vec = _mm256_setzero_ps();
              for (int i = 0; i < 8; ++i) {
                const int w0 = (ow + i) - pad;
                float x_vals[4];
                x_vals[0] = (w0 >= 0 && w0 < W) ? row[w0] : 0.f;
                x_vals[1] = (w0 + 1 >= 0 && w0 + 1 < W) ? row[w0 + 1] : 0.f;
                x_vals[2] = (w0 + 2 >= 0 && w0 + 2 < W) ? row[w0 + 2] : 0.f;
                x_vals[3] = (w0 + 3 >= 0 && w0 + 3 < W) ? row[w0 + 3] : 0.f;
                float dot = 0.0f;
                for (int s = 0; s < 4; ++s) {
                  dot += x_vals[s] * wc0[r * 4 + s];
                }
                ((float *)&x_vec)[i] = dot;
              }
              y0 = _mm256_add_ps(y0, x_vec);

              x_vec = _mm256_setzero_ps();
              for (int i = 0; i < 8; ++i) {
                const int w0 = (ow + i) - pad;
                float x_vals[4];
                x_vals[0] = (w0 >= 0 && w0 < W) ? row[w0] : 0.f;
                x_vals[1] = (w0 + 1 >= 0 && w0 + 1 < W) ? row[w0 + 1] : 0.f;
                x_vals[2] = (w0 + 2 >= 0 && w0 + 2 < W) ? row[w0 + 2] : 0.f;
                x_vals[3] = (w0 + 3 >= 0 && w0 + 3 < W) ? row[w0 + 3] : 0.f;
                float dot = 0.0f;
                for (int s = 0; s < 4; ++s) {
                  dot += x_vals[s] * wc1[r * 4 + s];
                }
                ((float *)&x_vec)[i] = dot;
              }
              y1 = _mm256_add_ps(y1, x_vec);
            }
          }

          float *out0 = &output->buf[n * n_stride_out + (k0 + 0) * k_stride_out +
                                     oh * OW + ow];
          float *out1 = &output->buf[n * n_stride_out + (k0 + 1) * k_stride_out +
                                     oh * OW + ow];
          _mm256_store_ps(out0, y0);
          _mm256_store_ps(out1, y1);
        }

        for (; ow < OW; ++ow) {
          const int w0 = ow - pad;
          __m256 acc0 = _mm256_setzero_ps();
          __m256 acc1 = _mm256_setzero_ps();

          for (int c = 0; c < C; ++c) {
            const float *wc0 = &weight->buf[(k0 + 0) * C * 16 + c * 16];
            const float *wc1 = &weight->buf[(k0 + 1) * C * 16 + c * 16];

            for (int r = 0; r < 4; ++r) {
              const int h = h0 + r;
              if (h < 0 || h >= H) continue;

              const float *row =
                  &input->buf[n * n_stride_in + c * c_stride_in + h * W];

              float x0 = (w0 >= 0 && w0 < W) ? row[w0] : 0.f;
              float x1 = (w0 + 1 >= 0 && w0 + 1 < W) ? row[w0 + 1] : 0.f;
              float x2 = (w0 + 2 >= 0 && w0 + 2 < W) ? row[w0 + 2] : 0.f;
              float x3 = (w0 + 3 >= 0 && w0 + 3 < W) ? row[w0 + 3] : 0.f;

              __m128 low4 = _mm_set_ps(x3, x2, x1, x0);
              __m256 x = _mm256_insertf128_ps(_mm256_castps128_ps256(low4),
                                              _mm_setzero_ps(), 1);

              __m128 wf0 = _mm_load_ps(&wc0[r * 4]);
              __m256 wv0 = _mm256_insertf128_ps(_mm256_castps128_ps256(wf0),
                                                _mm_setzero_ps(), 1);
              __m128 wf1 = _mm_load_ps(&wc1[r * 4]);
              __m256 wv1 = _mm256_insertf128_ps(_mm256_castps128_ps256(wf1),
                                                _mm_setzero_ps(), 1);

              acc0 = _mm256_fmadd_ps(x, wv0, acc0);
              acc1 = _mm256_fmadd_ps(x, wv1, acc1);
            }
          }

          __m128 lo0 = _mm256_castps256_ps128(acc0);
          __m128 hi0 = _mm256_extractf128_ps(acc0, 1);
          __m128 sum0 = _mm_add_ps(lo0, hi0);
          sum0 = _mm_hadd_ps(sum0, sum0);
          sum0 = _mm_hadd_ps(sum0, sum0);
          float outval0 = _mm_cvtss_f32(sum0);
          if (has_bias) outval0 += bias->buf[k0 + 0];
          output->buf[n * n_stride_out + (k0 + 0) * k_stride_out + oh * OW + ow] =
              outval0;

          __m128 lo1 = _mm256_castps256_ps128(acc1);
          __m128 hi1 = _mm256_extractf128_ps(acc1, 1);
          __m128 sum1 = _mm_add_ps(lo1, hi1);
          sum1 = _mm_hadd_ps(sum1, sum1);
          sum1 = _mm_hadd_ps(sum1, sum1);
          float outval1 = _mm_cvtss_f32(sum1);
          if (has_bias) outval1 += bias->buf[k0 + 1];
          output->buf[n * n_stride_out + (k0 + 1) * k_stride_out + oh * OW + ow] =
              outval1;
        }
      }
    }
  }

#pragma omp parallel for collapse(3) schedule(static)
  for (int n = 0; n < N; ++n) {
    for (int k = K_even; k < K; ++k) {
      for (int oh = 0; oh < OH; ++oh) {
        const int h0 = oh - pad;
        int ow = 0;

        for (; ow + 7 < OW; ow += 8) {
          __m256 y = has_bias ? _mm256_set1_ps(bias->buf[k]) : _mm256_setzero_ps();

          for (int c = 0; c < C; ++c) {
            const float *wc = &weight->buf[k * C * 16 + c * 16];

            for (int r = 0; r < 4; ++r) {
              const int h = h0 + r;
              if (h < 0 || h >= H) continue;

              const float *row =
                  &input->buf[n * n_stride_in + c * c_stride_in + h * W];

              __m256 x_vec = _mm256_setzero_ps();
              for (int i = 0; i < 8; ++i) {
                const int w0 = (ow + i) - pad;
                float x_vals[4];
                x_vals[0] = (w0 >= 0 && w0 < W) ? row[w0] : 0.f;
                x_vals[1] = (w0 + 1 >= 0 && w0 + 1 < W) ? row[w0 + 1] : 0.f;
                x_vals[2] = (w0 + 2 >= 0 && w0 + 2 < W) ? row[w0 + 2] : 0.f;
                x_vals[3] = (w0 + 3 >= 0 && w0 + 3 < W) ? row[w0 + 3] : 0.f;
                float dot = 0.0f;
                for (int s = 0; s < 4; ++s) {
                  dot += x_vals[s] * wc[r * 4 + s];
                }
                ((float *)&x_vec)[i] = dot;
              }
              y = _mm256_add_ps(y, x_vec);
            }
          }

          float *out_ptr =
              &output->buf[n * n_stride_out + k * k_stride_out + oh * OW + ow];
          _mm256_store_ps(out_ptr, y);
        }

        for (; ow < OW; ++ow) {
          const int w0 = ow - pad;
          __m256 acc = _mm256_setzero_ps();

          for (int c = 0; c < C; ++c) {
            const float *wc = &weight->buf[k * C * 16 + c * 16];
            for (int r = 0; r < 4; ++r) {
              const int h = h0 + r;
              if (h < 0 || h >= H) continue;

              const float *row =
                  &input->buf[n * n_stride_in + c * c_stride_in + h * W];

              float x0 = (w0 >= 0 && w0 < W) ? row[w0] : 0.f;
              float x1 = (w0 + 1 >= 0 && w0 + 1 < W) ? row[w0 + 1] : 0.f;
              float x2 = (w0 + 2 >= 0 && w0 + 2 < W) ? row[w0 + 2] : 0.f;
              float x3 = (w0 + 3 >= 0 && w0 + 3 < W) ? row[w0 + 3] : 0.f;

              __m128 low4 = _mm_set_ps(x3, x2, x1, x0);
              __m256 x = _mm256_insertf128_ps(_mm256_castps128_ps256(low4),
                                              _mm_setzero_ps(), 1);
              __m128 wf = _mm_load_ps(&wc[r * 4]);
              __m256 wv = _mm256_insertf128_ps(_mm256_castps128_ps256(wf),
                                               _mm_setzero_ps(), 1);
              acc = _mm256_fmadd_ps(x, wv, acc);
            }
          }
          __m128 lo = _mm256_castps256_ps128(acc);
          __m128 hi = _mm256_extractf128_ps(acc, 1);
          __m128 sum = _mm_add_ps(lo, hi);
          sum = _mm_hadd_ps(sum, sum);
          sum = _mm_hadd_ps(sum, sum);
          float outval = _mm_cvtss_f32(sum);

          if (has_bias) outval += bias->buf[k];
          output->buf[n * n_stride_out + k * k_stride_out + oh * OW + ow] = outval;
        }
      }
    }
  }
}

/*
 * Transposed convolution
 * input shape = (N, C, H, W)
 * weight shape = (C, K, R, S)
 * output shape = (N, K, OH, OW)
 *   where OH = (H - 1) * stride - 2 * pad + R
 *         OW = (W - 1) * stride - 2 * pad + S
 */
void ConvTranspose2d(Tensor *input, Tensor *weight, Tensor *output,
                     int stride, int pad) {
  const size_t N = input->shape[0], C = input->shape[1];
  const size_t H = input->shape[2], W = input->shape[3];
  const size_t K = weight->shape[1], R = weight->shape[2], S = weight->shape[3];
  const size_t OH = output->shape[2], OW = output->shape[3];

  const size_t input_matrix_rows = N * H * W;
  const size_t weight_matrix_rows = C;
  const size_t weight_matrix_cols = K * R * S;

#pragma omp parallel for collapse(2)
  for (size_t c = 0; c < C; ++c) {
    for (size_t i = 0; i < input_matrix_rows; ++i) {
      const size_t n = i / (H * W);
      const size_t hw = i % (H * W);
      const size_t input_idx = n * C * H * W + c * H * W + hw;
      input_buf[i * C + c] = input->buf[input_idx];
    }
  }

  MatMul(input_buf, weight->buf, output_buf_, input_matrix_rows,
         weight_matrix_cols, weight_matrix_rows);

#pragma omp parallel for collapse(2) schedule(static)
  for (size_t n = 0; n < N; ++n) {
    for (size_t k = 0; k < K; ++k) {
      float* out_plane = output->buf + (n * K + k) * OH * OW;
      size_t plane_sz = OH * OW;
      size_t t = 0;
      __m256 z = _mm256_setzero_ps();
      for (; t + 8 <= plane_sz; t += 8) _mm256_store_ps(out_plane + t, z);
      for (; t < plane_sz; ++t) out_plane[t] = 0.0f;

      const size_t j_base_k = k * R * S;
      for (size_t h = 0; h < H; ++h) {
        const int oh_base = (int)h * stride - pad;
        for (size_t w = 0; w < W; ++w) {
          const int ow_base = (int)w * stride - pad;
          const size_t i = n * H * W + h * W + w;
          const size_t input_row_base = i * weight_matrix_cols;

          for (size_t r = 0; r < R; ++r) {
            const int oh = oh_base + (int)r;
            if ((size_t)oh >= OH) continue;

            size_t s = 0;
            for (; s + 3 < S; s += 4) {
              int ow0 = ow_base + (int)s;
              int ow3 = ow0 + 3;
              if ((size_t)ow0 < OW && (size_t)ow3 < OW) {
                size_t out_idx = (size_t)oh * OW + (size_t)ow0;
                size_t j0 = input_row_base + j_base_k + r * S + s;

                __m128 addv = _mm_load_ps(output_buf_ + j0);
                __m128 dstv = _mm_load_ps(out_plane + out_idx);
                dstv = _mm_add_ps(dstv, addv);
                _mm_store_ps(out_plane + out_idx, dstv);
                _mm_store_ps(output_buf_ + j0, _mm_setzero_ps());
              } else {
                for (int u = 0; u < 4; ++u) {
                  int ow = ow_base + (int)(s + (size_t)u);
                  if ((size_t)ow < OW) {
                    size_t out_idx = (size_t)oh * OW + (size_t)ow;
                    size_t j = input_row_base + j_base_k + r * S + s + (size_t)u;
                    out_plane[out_idx] += output_buf_[j];
                    output_buf_[j] = 0.0f;
                  }
                }
              }
            }
            for (; s < S; ++s) {
              int ow = ow_base + (int)s;
              if ((size_t)ow < OW) {
                size_t out_idx = (size_t)oh * OW + (size_t)ow;
                size_t j = input_row_base + j_base_k + r * S + s;
                out_plane[out_idx] += output_buf_[j];
                output_buf_[j] = 0.0f;
              }
            }
          }
        }
      }
    }
  }
}

/* Transpose
 * input shape = (N, C, H, W)
 * output shape = (C, N, H, W)
 * Transposes the first two dimensions of the input tensor.
 */
void transpose(Tensor *input, Tensor *output) {
  const size_t N = input->shape[0];
  const size_t C = input->shape[1];
  const size_t H = input->shape[2];
  const size_t W = input->shape[3];

  #pragma omp parallel for collapse(3)
  for (size_t n = 0; n < N; n++) {
    for (size_t c = 0; c < C; c++) {
      for (size_t h = 0; h < H; h++) {
        const size_t base_in  = ((n * C + c) * H + h) * W;
        const size_t base_out = ((c * N + n) * H + h) * W;

        float *in_ptr  = input->buf  + base_in;
        float *out_ptr = output->buf + base_out;

        size_t w = 0;

        // Unroll ×4 on 32-float chunks (4 * 8 floats)
        const size_t W32 = (W / 32) * 32;
        for (; w < W32; w += 32) {
          __m256 a0 = _mm256_load_ps(in_ptr  + w +  0);
          __m256 a1 = _mm256_load_ps(in_ptr  + w +  8);
          __m256 a2 = _mm256_load_ps(in_ptr  + w + 16);
          __m256 a3 = _mm256_load_ps(in_ptr  + w + 24);
          _mm256_store_ps(out_ptr + w +  0, a0);
          _mm256_store_ps(out_ptr + w +  8, a1);
          _mm256_store_ps(out_ptr + w + 16, a2);
          _mm256_store_ps(out_ptr + w + 24, a3);
        }

        // Vector path for remaining 8-float blocks
        const size_t W8 = ((W - w) / 8) * 8;
        const size_t w_end8 = w + W8;
        for (; w < w_end8; w += 8) {
          __m256 a = _mm256_load_ps(in_ptr + w);
          _mm256_store_ps(out_ptr + w, a);
        }

        // Scalar tail
        for (; w < W; ++w) {
          out_ptr[w] = in_ptr[w];
        }
      }
    }
  }
}

/* Linear
 * @param [in1]  in: [M, K]
 * @param [in2]   w: [N, K]
 * @param [in3]   b: [N]
 * @param [out] out: [M, N]
 */
void Linear(Tensor *in, Tensor *w, Tensor *b, Tensor *out, float lr_mul) {
  size_t M = out->shape[0];
  size_t N = out->shape[1];
  size_t K = w->shape[1];

  float scale = (1.0f / sqrtf(K)) * lr_mul;

#pragma omp parallel for collapse(2)
  for (size_t m = 0; m < M; ++m) {
    for (size_t n = 0; n < N; ++n) {
      __m256 sum_vec = _mm256_setzero_ps();

      size_t k = 0;
      for (; k + 15 < K; k += 16) {
        __m256 in_vec1 = _mm256_load_ps(&in->buf[m * K + k]);
        __m256 in_vec2 = _mm256_load_ps(&in->buf[m * K + k + 8]);

        __m256 w_vec1 = _mm256_load_ps(&w->buf[n * K + k]);
        __m256 w_vec2 = _mm256_load_ps(&w->buf[n * K + k + 8]);

        __m256 mul1 = _mm256_mul_ps(in_vec1, w_vec1);
        __m256 mul2 = _mm256_mul_ps(in_vec2, w_vec2);

        sum_vec = _mm256_add_ps(sum_vec, mul1);
        sum_vec = _mm256_add_ps(sum_vec, mul2);
      }

      for (; k + 7 < K; k += 8) {
        __m256 in_vec = _mm256_load_ps(&in->buf[m * K + k]);
        __m256 w_vec = _mm256_load_ps(&w->buf[n * K + k]);
        __m256 mul = _mm256_mul_ps(in_vec, w_vec);
        sum_vec = _mm256_add_ps(sum_vec, mul);
      }

      float sum = 0.0f;
      float temp[8];
      _mm256_store_ps(temp, sum_vec);
      for (int i = 0; i < 8; ++i)
        sum += temp[i];

      for (; k < K; ++k) {
        sum += in->buf[m * K + k] * w->buf[n * K + k];
      }

      sum *= scale;
      sum += b->buf[n] * lr_mul;

      out->buf[m * N + n] = sum;
    }
  }
}

/* LeakyReLU
 * @param [in & out] inout: [N]
 * 'N' is the number of elements in the tensor.
 */
void LeakyReLU(Tensor *inout) {
  size_t N = inout->num_elem();

  const float negative_slope = 0.2f;
  const float scale = sqrtf(2.0f);

  const __m256 slope_vec = _mm256_set1_ps(negative_slope);
  const __m256 scale_vec = _mm256_set1_ps(scale);
  const __m256 zero_vec = _mm256_setzero_ps();

#pragma omp parallel for
  for (size_t i = 0; i < N - 7; i += 8) {
    __m256 x = _mm256_load_ps(&inout->buf[i]);
    __m256 mask = _mm256_cmp_ps(x, zero_vec, _CMP_LT_OS);
    __m256 leaky = _mm256_mul_ps(x, slope_vec);
    x = _mm256_blendv_ps(x, leaky, mask);
    x = _mm256_mul_ps(x, scale_vec);
    _mm256_store_ps(&inout->buf[i], x);
  }

  for (size_t i = (N & ~7); i < N; ++i) {
    float val = inout->buf[i];
    if (val < 0) val *= negative_slope;
    inout->buf[i] = val * scale;
  }
}

void upfir2d(Tensor *input, Tensor *kernel, Tensor *output, Tensor *upsample_a,
             Tensor *conv_a, int up, int pad0, int pad1) {
  UpsamplePad(input, upsample_a, up, pad0, pad1);

  int C = upsample_a->shape[1];
  int H = upsample_a->shape[2];
  int W = upsample_a->shape[3];
  upsample_a->reshape({C, 1, H, W});
  Conv2d(upsample_a, kernel, nullptr, output, 1, 0, 1, false);
  upsample_a->reshape({1, C, H, W});
}

void ModulatedConv2d(Tensor *input, Tensor *style, Tensor *modulate_weight,
                     Tensor *modulate_bias, Tensor *conv_weight, Tensor *kernel,
                     Tensor *output, Tensor *style_a, Tensor *weight_a,
                     Tensor *demod_a, Tensor *transpose_a, Tensor *conv_a,
                     Tensor *upsample_a, Tensor *conv2_a, bool demodulate,
                     bool upsample, int padding, int up) {
  size_t in_C = input->shape[1];
  size_t out_C = conv_weight->shape[0];
  size_t kernel_size = conv_weight->shape[2];

  Linear(style, modulate_weight, modulate_bias, style_a, 1.0f);

  float scale = 1 / sqrtf((float)(in_C * kernel_size * kernel_size));

  const size_t kernel_elems = kernel_size * kernel_size;
  const size_t ic_stride = kernel_elems;
  const size_t oc_stride = in_C * kernel_elems;

  if (demodulate) {
#pragma omp parallel for
    for (size_t oc = 0; oc < out_C; ++oc) {
      __m256 vscale = _mm256_set1_ps(scale);
      __m256 vsum = _mm256_setzero_ps();
      float sum_scalar = 0.0f;

      for (size_t ic = 0; ic < in_C; ++ic) {
        __m256 vstyle = _mm256_set1_ps(style_a->buf[ic]);
        const size_t base_idx = oc * oc_stride + ic * ic_stride;

        size_t k = 0;
        for (; k + 8 <= kernel_elems; k += 8) {
          __m256 w = _mm256_loadu_ps(conv_weight->buf + base_idx + k);
          __m256 prod = _mm256_mul_ps(w, vstyle);
          prod = _mm256_mul_ps(prod, vscale);

          _mm256_storeu_ps(weight_a->buf + base_idx + k, prod);

          // accumulate sum of squares
          vsum = _mm256_fmadd_ps(prod, prod, vsum);
        }
        // tail
        for (; k < kernel_elems; ++k) {
          float prod =
              conv_weight->buf[base_idx + k] * style_a->buf[ic] * scale;
          weight_a->buf[base_idx + k] = prod;
          sum_scalar += prod * prod;
        }
      }

      // horizontal sum of vsum
      __m256 shuf = _mm256_hadd_ps(vsum, vsum);
      shuf = _mm256_hadd_ps(shuf, shuf);
      float sum_vec = ((float *)&shuf)[0] + ((float *)&shuf)[4];
      float sum_total = sum_vec + sum_scalar;

      demod_a->buf[oc] = 1.0f / sqrt(sum_total + 1e-8f);
    }

// apply demodulation
#pragma omp parallel for
    for (size_t oc = 0; oc < out_C; ++oc) {
      __m256 vdemod = _mm256_set1_ps(demod_a->buf[oc]);
      for (size_t ic = 0; ic < in_C; ++ic) {
        const size_t base_idx = oc * oc_stride + ic * ic_stride;

        size_t k = 0;
        for (; k + 8 <= kernel_elems; k += 8) {
          __m256 w = _mm256_loadu_ps(weight_a->buf + base_idx + k);
          w = _mm256_mul_ps(w, vdemod);
          _mm256_storeu_ps(weight_a->buf + base_idx + k, w);
        }
        // tail
        for (; k < kernel_elems; ++k) {
          weight_a->buf[base_idx + k] *= demod_a->buf[oc];
        }
      }
    }
  } else {
// no demodulation — just apply style and scale
#pragma omp parallel for collapse(2)
    for (size_t oc = 0; oc < out_C; ++oc) {
      for (size_t ic = 0; ic < in_C; ++ic) {
        __m256 vscale = _mm256_set1_ps(scale * style_a->buf[ic]);
        const size_t base_idx = oc * oc_stride + ic * ic_stride;

        size_t k = 0;
        for (; k + 8 <= kernel_elems; k += 8) {
          __m256 w = _mm256_loadu_ps(conv_weight->buf + base_idx + k);
          w = _mm256_mul_ps(w, vscale);
          _mm256_storeu_ps(weight_a->buf + base_idx + k, w);
        }
        // tail
        for (; k < kernel_elems; ++k) {
          weight_a->buf[base_idx + k] =
              conv_weight->buf[base_idx + k] * style_a->buf[ic] * scale;
        }
      }
    }
  }

  if (upsample) {
    transpose(weight_a, transpose_a);
    ConvTranspose2d(input, transpose_a, conv_a, 2, 0);
    upfir2d(conv_a, kernel, output, upsample_a, conv2_a, up, 1, 1);
  } else {
    Conv2d(input, weight_a, nullptr, output, 1, padding, 1, false);
  }
}

/* Add noise to the input tensor
 * @param [in & out] inout: [N, C, H, W]
 * @param [in] noise: [H, W]
 * Adds noise to the input tensor in-place.
 */
void addNoise(Tensor *inout, Tensor *noise) {
  size_t C = inout->shape[1];
  size_t H = inout->shape[2];
  size_t W = inout->shape[3];

#pragma omp parallel for collapse(3)
  for (size_t c = 0; c < C; c++) {
    for (size_t h = 0; h < H; h++) {
      for (size_t w = 0; w < W; w++) {
        size_t idx = (c * H + h) * W + w;
        inout->buf[idx] += noise->buf[h * W + w];
      }
    }
  }
}

/* Add bias to the input tensor
 * @param [in & out] inout: [N, C, H, W]
 * @param [in] bias: [C]
 * Adds bias to the input tensor in-place.
 */
void addBias(Tensor *inout, Tensor *bias) {
  size_t C = inout->shape[1];
  size_t H = inout->shape[2];
  size_t W = inout->shape[3];

#pragma omp parallel for collapse(2)
  for (size_t c = 0; c < C; ++c) {
    for (size_t h = 0; h < H; ++h) {
      size_t base = (c * H + h) * W;
      __m256 bias_vec = _mm256_set1_ps(bias->buf[c]);

      size_t w = 0;
      for (; w + 7 < W; w += 8) {
        __m256 in_vec = _mm256_load_ps(&inout->buf[base + w]);
        in_vec = _mm256_add_ps(in_vec, bias_vec);
        _mm256_store_ps(&inout->buf[base + w], in_vec);
      }

      for (; w < W; ++w) {
        inout->buf[base + w] += bias->buf[c];
      }
    }
  }
}

/*
 * Element-wise addition of two tensors
 * @param [in & out] inout: [N, C, H, W]
 * @param [in] addend: [N, C, H, W]
 * Adds the elements of addend to inout in-place.
 */
void elemAdd(Tensor *inout, Tensor *addend) {
  size_t N = inout->num_elem();

#pragma omp parallel for
  for (size_t i = 0; i < N - 7; i += 8) {
    __m256 a = _mm256_load_ps(&inout->buf[i]);
    __m256 b = _mm256_load_ps(&addend->buf[i]);
    __m256 sum = _mm256_add_ps(a, b);
    _mm256_store_ps(&inout->buf[i], sum);
  }

#pragma omp parallel for
  for (size_t i = (N & ~7); i < N; ++i) {
    inout->buf[i] += addend->buf[i];
  }
}

void StyledConv(Tensor *input, Tensor *style, Tensor *modulate_weight,
                Tensor *modulate_bias, Tensor *conv_weight, Tensor *conv_bias,
                Tensor *kernel, Tensor *noise, Tensor *output, Tensor *style_a,
                Tensor *weight_a, Tensor *demod_a, Tensor *transpose_a,
                Tensor *conv_a, Tensor *upsample_a, Tensor *conv2_a,
                bool demodulate, bool upsample, int padding) {
  ModulatedConv2d(input, style, modulate_weight, modulate_bias, conv_weight,
                  kernel, output, style_a, weight_a, demod_a, transpose_a,
                  conv_a, upsample_a, conv2_a, demodulate, upsample, padding,
                  1);
  postOperationsStyledConv(output, noise, conv_bias);
}

void ToRGB(Tensor *input, Tensor *skip, Tensor *style, Tensor *modulate_weight,
           Tensor *modulate_bias, Tensor *conv_weight, Tensor *conv_bias,
           Tensor *kernel, Tensor *output, Tensor *style_a, Tensor *weight_a,
           Tensor *demod_a, Tensor *transpose_a, Tensor *conv_a,
           Tensor *upsample_a, Tensor *conv2_a, Tensor *skip_upsample_a,
           Tensor *skip_conv_a, Tensor *skip_a, bool demodulate, bool upsample,
           int padding) {
  ModulatedConv2d(input, style, modulate_weight, modulate_bias, conv_weight,
                  kernel, output, style_a, weight_a, demod_a, transpose_a,
                  conv_a, upsample_a, conv2_a, demodulate, upsample, padding,
                  2);
  addBias(output, conv_bias);

  if (skip != nullptr) {
    upfir2d(skip, kernel, skip_a, skip_upsample_a, skip_conv_a, 2, 2, 1);
    elemAdd(output, skip_a);
  }
}
