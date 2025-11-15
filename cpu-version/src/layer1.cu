#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "layer.h"

#define TILE_I_SIZE (16)
#define TILE_J_SIZE (1024)
#define TILE_K_SIZE (16)

static float *m_styleModulation = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *m_styleSquared = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *m_transformBuffer = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *input_buf = (float *)aligned_alloc(64, 37748736 * sizeof(float));
static float *output_buf_ = (float *)aligned_alloc(64, 37748736 * sizeof(float));

static inline size_t RoundUp64(size_t x) { return (x + 63u) & ~size_t(63u); }

struct WinogradVtileTLS {
  float *ptr;
  size_t cap_bytes;
};
static thread_local WinogradVtileTLS g_wino3x3s1_VTLS{nullptr, 0};

static inline float *ensure_vtile(size_t C) {
  size_t need = RoundUp64((size_t)C * 16 * sizeof(float));
  if (need > g_wino3x3s1_VTLS.cap_bytes) {
    if (g_wino3x3s1_VTLS.ptr) free(g_wino3x3s1_VTLS.ptr);
    g_wino3x3s1_VTLS.ptr = (float *)aligned_alloc(64, need);
    g_wino3x3s1_VTLS.cap_bytes = need;
  }
  return g_wino3x3s1_VTLS.ptr;
}

void PixelNorm(Tensor *inout) {
  size_t C = inout->shape[1];

  float mean_squares = 0.f;
#pragma omp parallel for reduction(+ : mean_squares)
  for (size_t i = 0; i < C; i++) {
    mean_squares += inout->buf[i] * inout->buf[i];
  }
  mean_squares /= C;
  float norm_factor = rsqrtf(mean_squares + 1e-8f);

#pragma omp parallel for
  for (size_t i = 0; i < C; i++) {
    inout->buf[i] *= norm_factor;
  }
}

void UpsamplePad(Tensor *input, Tensor *output, int up, int pad0, int pad1) {
  size_t N = input->shape[0];
  size_t C = input->shape[1];
  size_t H = input->shape[2];
  size_t W = input->shape[3];

  size_t OH = up * H + pad0 + pad1;
  size_t OW = up * W + pad0 + pad1;

  memset(output->buf, 0, N * C * OH * OW * sizeof(float));
#pragma omp parallel for collapse(3)
  for (size_t c = 0; c < C; ++c) {
    for (size_t h = 0; h < H; ++h) {
      for (size_t w = 0; w < W; ++w) {
        output->buf[c * OH * OW + (h * up + pad0) * OW + w * up + pad0] +=
            input->buf[c * H * W + h * W + w];
      }
    }
  }
}

static inline void wino_kernel_preprocess(const float kernel_weights[3][3],
                                          float transform_matrix[4][4]) {
  const float weight_top_left = kernel_weights[0][0];
  const float weight_top_center = kernel_weights[0][1];
  const float weight_top_right = kernel_weights[0][2];
  const float weight_mid_left = kernel_weights[1][0];
  const float weight_mid_center = kernel_weights[1][1];
  const float weight_mid_right = kernel_weights[1][2];
  const float weight_bot_left = kernel_weights[2][0];
  const float weight_bot_center = kernel_weights[2][1];
  const float weight_bot_right = kernel_weights[2][2];

  const float temp_row0_col0 = weight_top_left;
  const float temp_row0_col1 = weight_top_center;
  const float temp_row0_col2 = weight_top_right;

  const float temp_row1_col0 =
      0.5f * (weight_top_left + weight_mid_left + weight_bot_left);
  const float temp_row1_col1 =
      0.5f * (weight_top_center + weight_mid_center + weight_bot_center);
  const float temp_row1_col2 =
      0.5f * (weight_top_right + weight_mid_right + weight_bot_right);

  const float temp_row2_col0 =
      0.5f * (weight_top_left - weight_mid_left + weight_bot_left);
  const float temp_row2_col1 =
      0.5f * (weight_top_center - weight_mid_center + weight_bot_center);
  const float temp_row2_col2 =
      0.5f * (weight_top_right - weight_mid_right + weight_bot_right);

  const float temp_row3_col0 = weight_bot_left;
  const float temp_row3_col1 = weight_bot_center;
  const float temp_row3_col2 = weight_bot_right;

  const float interim_0_0 = temp_row0_col0;
  const float interim_0_1 = temp_row0_col1;
  const float interim_0_2 = temp_row0_col2;
  const float sum_0 = interim_0_0 + interim_0_2;
  transform_matrix[0][0] = interim_0_0;
  transform_matrix[0][1] = 0.5f * (sum_0 + interim_0_1);
  transform_matrix[0][2] = 0.5f * (sum_0 - interim_0_1);
  transform_matrix[0][3] = interim_0_2;

  const float interim_1_0 = temp_row1_col0;
  const float interim_1_1 = temp_row1_col1;
  const float interim_1_2 = temp_row1_col2;
  const float sum_1 = interim_1_0 + interim_1_2;
  transform_matrix[1][0] = interim_1_0;
  transform_matrix[1][1] = 0.5f * (sum_1 + interim_1_1);
  transform_matrix[1][2] = 0.5f * (sum_1 - interim_1_1);
  transform_matrix[1][3] = interim_1_2;

  const float interim_2_0 = temp_row2_col0;
  const float interim_2_1 = temp_row2_col1;
  const float interim_2_2 = temp_row2_col2;
  const float sum_2 = interim_2_0 + interim_2_2;
  transform_matrix[2][0] = interim_2_0;
  transform_matrix[2][1] = 0.5f * (sum_2 + interim_2_1);
  transform_matrix[2][2] = 0.5f * (sum_2 - interim_2_1);
  transform_matrix[2][3] = interim_2_2;

  const float interim_3_0 = temp_row3_col0;
  const float interim_3_1 = temp_row3_col1;
  const float interim_3_2 = temp_row3_col2;
  const float sum_3 = interim_3_0 + interim_3_2;
  transform_matrix[3][0] = interim_3_0;
  transform_matrix[3][1] = 0.5f * (sum_3 + interim_3_1);
  transform_matrix[3][2] = 0.5f * (sum_3 - interim_3_1);
  transform_matrix[3][3] = interim_3_2;
}

static inline void wino_data_preprocess(const float *input_patch,
                                        int patch_stride,
                                        float output_transform[4][4]) {
  const float patch_row0_col0 = input_patch[0 * patch_stride + 0];
  const float patch_row1_col0 = input_patch[1 * patch_stride + 0];
  const float patch_row2_col0 = input_patch[2 * patch_stride + 0];
  const float patch_row3_col0 = input_patch[3 * patch_stride + 0];

  const float patch_row0_col1 = input_patch[0 * patch_stride + 1];
  const float patch_row1_col1 = input_patch[1 * patch_stride + 1];
  const float patch_row2_col1 = input_patch[2 * patch_stride + 1];
  const float patch_row3_col1 = input_patch[3 * patch_stride + 1];

  const float patch_row0_col2 = input_patch[0 * patch_stride + 2];
  const float patch_row1_col2 = input_patch[1 * patch_stride + 2];
  const float patch_row2_col2 = input_patch[2 * patch_stride + 2];
  const float patch_row3_col2 = input_patch[3 * patch_stride + 2];

  const float patch_row0_col3 = input_patch[0 * patch_stride + 3];
  const float patch_row1_col3 = input_patch[1 * patch_stride + 3];
  const float patch_row2_col3 = input_patch[2 * patch_stride + 3];
  const float patch_row3_col3 = input_patch[3 * patch_stride + 3];

  const float inter_row0_col0 = patch_row0_col0 - patch_row2_col0;
  const float inter_row1_col0 = patch_row1_col0 + patch_row2_col0;
  const float inter_row2_col0 = -patch_row1_col0 + patch_row2_col0;
  const float inter_row3_col0 = patch_row1_col0 - patch_row3_col0;

  const float inter_row0_col1 = patch_row0_col1 - patch_row2_col1;
  const float inter_row1_col1 = patch_row1_col1 + patch_row2_col1;
  const float inter_row2_col1 = -patch_row1_col1 + patch_row2_col1;
  const float inter_row3_col1 = patch_row1_col1 - patch_row3_col1;

  const float inter_row0_col2 = patch_row0_col2 - patch_row2_col2;
  const float inter_row1_col2 = patch_row1_col2 + patch_row2_col2;
  const float inter_row2_col2 = -patch_row1_col2 + patch_row2_col2;
  const float inter_row3_col2 = patch_row1_col2 - patch_row3_col2;

  const float inter_row0_col3 = patch_row0_col3 - patch_row2_col3;
  const float inter_row1_col3 = patch_row1_col3 + patch_row2_col3;
  const float inter_row2_col3 = -patch_row1_col3 + patch_row2_col3;
  const float inter_row3_col3 = patch_row1_col3 - patch_row3_col3;

  const float final_0_0 = inter_row0_col0;
  const float final_0_1 = inter_row0_col1;
  const float final_0_2 = inter_row0_col2;
  const float final_0_3 = inter_row0_col3;
  const float sum_add_0 = final_0_1 + final_0_2;
  const float diff_sub_0 = final_0_2 - final_0_1;
  const float diff_end_0 = final_0_1 - final_0_3;
  output_transform[0][0] = final_0_0 - final_0_2;
  output_transform[0][1] = sum_add_0;
  output_transform[0][2] = diff_sub_0;
  output_transform[0][3] = diff_end_0;

  const float final_1_0 = inter_row1_col0;
  const float final_1_1 = inter_row1_col1;
  const float final_1_2 = inter_row1_col2;
  const float final_1_3 = inter_row1_col3;
  const float sum_add_1 = final_1_1 + final_1_2;
  const float diff_sub_1 = final_1_2 - final_1_1;
  const float diff_end_1 = final_1_1 - final_1_3;
  output_transform[1][0] = final_1_0 - final_1_2;
  output_transform[1][1] = sum_add_1;
  output_transform[1][2] = diff_sub_1;
  output_transform[1][3] = diff_end_1;

  const float final_2_0 = inter_row2_col0;
  const float final_2_1 = inter_row2_col1;
  const float final_2_2 = inter_row2_col2;
  const float final_2_3 = inter_row2_col3;
  const float sum_add_2 = final_2_1 + final_2_2;
  const float diff_sub_2 = final_2_2 - final_2_1;
  const float diff_end_2 = final_2_1 - final_2_3;
  output_transform[2][0] = final_2_0 - final_2_2;
  output_transform[2][1] = sum_add_2;
  output_transform[2][2] = diff_sub_2;
  output_transform[2][3] = diff_end_2;

  const float final_3_0 = inter_row3_col0;
  const float final_3_1 = inter_row3_col1;
  const float final_3_2 = inter_row3_col2;
  const float final_3_3 = inter_row3_col3;
  const float sum_add_3 = final_3_1 + final_3_2;
  const float diff_sub_3 = final_3_2 - final_3_1;
  const float diff_end_3 = final_3_1 - final_3_3;
  output_transform[3][0] = final_3_0 - final_3_2;
  output_transform[3][1] = sum_add_3;
  output_transform[3][2] = diff_sub_3;
  output_transform[3][3] = diff_end_3;
}

static inline void wino_result_transform(const float input_matrix[4][4],
                                         float output_patch[2][2]) {
  const float matrix_elem_00 = input_matrix[0][0];
  const float matrix_elem_10 = input_matrix[1][0];
  const float matrix_elem_20 = input_matrix[2][0];
  const float matrix_elem_30 = input_matrix[3][0];

  const float matrix_elem_01 = input_matrix[0][1];
  const float matrix_elem_11 = input_matrix[1][1];
  const float matrix_elem_21 = input_matrix[2][1];
  const float matrix_elem_31 = input_matrix[3][1];

  const float matrix_elem_02 = input_matrix[0][2];
  const float matrix_elem_12 = input_matrix[1][2];
  const float matrix_elem_22 = input_matrix[2][2];
  const float matrix_elem_32 = input_matrix[3][2];

  const float matrix_elem_03 = input_matrix[0][3];
  const float matrix_elem_13 = input_matrix[1][3];
  const float matrix_elem_23 = input_matrix[2][3];
  const float matrix_elem_33 = input_matrix[3][3];

  const float temp_result_00 = matrix_elem_00 + matrix_elem_10 + matrix_elem_20;
  const float temp_result_10 = matrix_elem_10 - matrix_elem_20 - matrix_elem_30;

  const float temp_result_01 = matrix_elem_01 + matrix_elem_11 + matrix_elem_21;
  const float temp_result_11 = matrix_elem_11 - matrix_elem_21 - matrix_elem_31;

  const float temp_result_02 = matrix_elem_02 + matrix_elem_12 + matrix_elem_22;
  const float temp_result_12 = matrix_elem_12 - matrix_elem_22 - matrix_elem_32;

  const float temp_result_03 = matrix_elem_03 + matrix_elem_13 + matrix_elem_23;
  const float temp_result_13 = matrix_elem_13 - matrix_elem_23 - matrix_elem_33;

  output_patch[0][0] = temp_result_00 + temp_result_01 + temp_result_02;
  output_patch[0][1] = temp_result_01 - temp_result_02 - temp_result_03;
  output_patch[1][0] = temp_result_10 + temp_result_11 + temp_result_12;
  output_patch[1][1] = temp_result_11 - temp_result_12 - temp_result_13;
}

static void Conv2d_Winograd_3x3(Tensor *input, Tensor *weight, Tensor *bias,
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
      float g3x3[3][3];
      int base = (k * C + c) * 9;
      g3x3[0][0] = weight->buf[base + 0];
      g3x3[0][1] = weight->buf[base + 1];
      g3x3[0][2] = weight->buf[base + 2];
      g3x3[1][0] = weight->buf[base + 3];
      g3x3[1][1] = weight->buf[base + 4];
      g3x3[1][2] = weight->buf[base + 5];
      g3x3[2][0] = weight->buf[base + 6];
      g3x3[2][1] = weight->buf[base + 7];
      g3x3[2][2] = weight->buf[base + 8];
      float U4x4[4][4];
      wino_kernel_preprocess(g3x3, U4x4);

      float *dst = &m_transformBuffer[((k * C + c) * 16)];
      dst[0] = U4x4[0][0];
      dst[1] = U4x4[0][1];
      dst[2] = U4x4[0][2];
      dst[3] = U4x4[0][3];
      dst[4] = U4x4[1][0];
      dst[5] = U4x4[1][1];
      dst[6] = U4x4[1][2];
      dst[7] = U4x4[1][3];
      dst[8] = U4x4[2][0];
      dst[9] = U4x4[2][1];
      dst[10] = U4x4[2][2];
      dst[11] = U4x4[2][3];
      dst[12] = U4x4[3][0];
      dst[13] = U4x4[3][1];
      dst[14] = U4x4[3][2];
      dst[15] = U4x4[3][3];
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

      float *Vtile = ensure_vtile(C);

      alignas(64) float d[4][4];
      alignas(64) float V[4][4];

#pragma omp for collapse(2) schedule(static)
      for (int th = 0; th < tileH; ++th) {
        for (int tw = 0; tw < tileW; ++tw) {
          const int in_y0 = th * 2, in_x0 = tw * 2;
          const bool interior = (in_y0 - pad >= 0) && (in_y0 + 3 - pad < H) &&
                                (in_x0 - pad >= 0) && (in_x0 + 3 - pad < W);

          for (int c = 0; c < C; ++c) {
            if (interior) {
              const float *base =
                  &input->buf[((size_t)n * C + c) * H * W +
                              (size_t)(in_y0 - pad) * W + (in_x0 - pad)];
              __m128 r0 = _mm_loadu_ps(base + 0 * W);
              __m128 r1 = _mm_loadu_ps(base + 1 * W);
              __m128 r2 = _mm_loadu_ps(base + 2 * W);
              __m128 r3 = _mm_loadu_ps(base + 3 * W);
              _mm_store_ps(&d[0][0], r0);
              _mm_store_ps(&d[1][0], r1);
              _mm_store_ps(&d[2][0], r2);
              _mm_store_ps(&d[3][0], r3);

            } else {
              for (int i = 0; i < 4; ++i) {
                const int sy = in_y0 + i - pad;
                for (int j = 0; j < 4; ++j) {
                  const int sx = in_x0 + j - pad;
                  d[i][j] = (0 <= sy && sy < H && 0 <= sx && sx < W)
                                ? input->buf[((size_t)n * C + c) * H * W +
                                             (size_t)sy * W + sx]
                                : 0.f;
                }
              }
            }
            wino_data_preprocess(&d[0][0], 4, V);
            float *dst = &Vtile[c * 16];
            memcpy(dst, &V[0][0], 16 * sizeof(float));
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

              const float *U00 = &m_transformBuffer[((k + 0) * C + (c + 0)) * 16];
              const float *U01 = &m_transformBuffer[((k + 0) * C + (c + 1)) * 16];
              __m256 u00 = _mm256_load_ps(U00 + 0);
              __m256 u01 = _mm256_load_ps(U00 + 8);
              __m256 u02 = _mm256_load_ps(U01 + 0);
              __m256 u03 = _mm256_load_ps(U01 + 8);
              m0_0 = _mm256_fmadd_ps(u00, v0_c0, m0_0);
              m1_0 = _mm256_fmadd_ps(u01, v1_c0, m1_0);
              m0_0 = _mm256_fmadd_ps(u02, v0_c1, m0_0);
              m1_0 = _mm256_fmadd_ps(u03, v1_c1, m1_0);

              const float *U10 = &m_transformBuffer[((k + 1) * C + (c + 0)) * 16];
              const float *U11 = &m_transformBuffer[((k + 1) * C + (c + 1)) * 16];
              __m256 u10 = _mm256_load_ps(U10 + 0);
              __m256 u11 = _mm256_load_ps(U10 + 8);
              __m256 u12 = _mm256_load_ps(U11 + 0);
              __m256 u13 = _mm256_load_ps(U11 + 8);
              m0_1 = _mm256_fmadd_ps(u10, v0_c0, m0_1);
              m1_1 = _mm256_fmadd_ps(u11, v1_c0, m1_1);
              m0_1 = _mm256_fmadd_ps(u12, v0_c1, m0_1);
              m1_1 = _mm256_fmadd_ps(u13, v1_c1, m1_1);

              const float *U20 = &m_transformBuffer[((k + 2) * C + (c + 0)) * 16];
              const float *U21 = &m_transformBuffer[((k + 2) * C + (c + 1)) * 16];
              __m256 u20 = _mm256_load_ps(U20 + 0);
              __m256 u21 = _mm256_load_ps(U20 + 8);
              __m256 u22 = _mm256_load_ps(U21 + 0);
              __m256 u23 = _mm256_load_ps(U21 + 8);
              m0_2 = _mm256_fmadd_ps(u20, v0_c0, m0_2);
              m1_2 = _mm256_fmadd_ps(u21, v1_c0, m1_2);
              m0_2 = _mm256_fmadd_ps(u22, v0_c1, m0_2);
              m1_2 = _mm256_fmadd_ps(u23, v1_c1, m1_2);

              const float *U30 = &m_transformBuffer[((k + 3) * C + (c + 0)) * 16];
              const float *U31 = &m_transformBuffer[((k + 3) * C + (c + 1)) * 16];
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

              const float *U0 = &m_transformBuffer[((k + 0) * C + c) * 16];
              const float *U1 = &m_transformBuffer[((k + 1) * C + c) * 16];
              const float *U2 = &m_transformBuffer[((k + 2) * C + c) * 16];
              const float *U3 = &m_transformBuffer[((k + 3) * C + c) * 16];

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
              wino_result_transform(
                  reinterpret_cast<const float (*)[4]>(Mflat), Yt);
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
              wino_result_transform(
                  reinterpret_cast<const float (*)[4]>(Mflat), Yt);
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
              wino_result_transform(
                  reinterpret_cast<const float (*)[4]>(Mflat), Yt);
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
              wino_result_transform(
                  reinterpret_cast<const float (*)[4]>(Mflat), Yt);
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

              const float *U0c0 = &m_transformBuffer[((k + 0) * C + (c + 0)) * 16];
              const float *U0c1 = &m_transformBuffer[((k + 0) * C + (c + 1)) * 16];
              const float *U1c0 = &m_transformBuffer[((k + 1) * C + (c + 0)) * 16];
              const float *U1c1 = &m_transformBuffer[((k + 1) * C + (c + 1)) * 16];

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

              const float *U0 = &m_transformBuffer[((k + 0) * C + c) * 16];
              const float *U1 = &m_transformBuffer[((k + 1) * C + c) * 16];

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
              wino_result_transform(
                  reinterpret_cast<const float (*)[4]>(Mflat), Yt);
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
              wino_result_transform(
                  reinterpret_cast<const float (*)[4]>(Mflat), Yt);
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

              const float *U0 = &m_transformBuffer[(k * C + (c + 0)) * 16];
              const float *U1 = &m_transformBuffer[(k * C + (c + 1)) * 16];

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

              const float *U = &m_transformBuffer[(k * C + c) * 16];
              __m256 u0 = _mm256_load_ps(U + 0);
              __m256 u1 = _mm256_load_ps(U + 8);

              m0 = _mm256_fmadd_ps(u0, v0, m0);
              m1 = _mm256_fmadd_ps(u1, v1, m1);
            }

            alignas(64) float Mflat[16];
            _mm256_store_ps(Mflat + 0, m0);
            _mm256_store_ps(Mflat + 8, m1);
            float Yt[2][2];
            wino_result_transform(
                reinterpret_cast<const float (*)[4]>(Mflat), Yt);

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
    }
  }
}

static void Conv1x1_Optimized(Tensor *input, Tensor *weight, Tensor *bias,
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
            __m256 x = _mm256_loadu_ps(in_ptr);

            const float w0c = weight->buf[(size_t)(k0 + 0) * C + c];
            const float w1c = weight->buf[(size_t)(k0 + 1) * C + c];
            __m256 w0 = _mm256_set1_ps(w0c);
            __m256 w1 = _mm256_set1_ps(w1c);

            y0 = _mm256_fmadd_ps(x, w0, y0);
            y1 = _mm256_fmadd_ps(x, w1, y1);
          }

          float *out0 =
              &output
                   ->buf[(size_t)n * n_stride_out +
                         (size_t)(k0 + 0) * k_stride_out + (size_t)oh * W + ow];
          float *out1 =
              &output
                   ->buf[(size_t)n * n_stride_out +
                         (size_t)(k0 + 1) * k_stride_out + (size_t)oh * W + ow];
          _mm256_storeu_ps(out0, y0);
          _mm256_storeu_ps(out1, y1);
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
                      (size_t)(k0 + 0) * k_stride_out + (size_t)oh * W + ow] =
              o0;
          output->buf[(size_t)n * n_stride_out +
                      (size_t)(k0 + 1) * k_stride_out + (size_t)oh * W + ow] =
              o1;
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
            const float *in_ptr =
                &input->buf[(size_t)n * (size_t)C * H * W + (size_t)c * H * W +
                            (size_t)oh * W + ow];
            __m256 x = _mm256_loadu_ps(in_ptr);
            __m256 wv = _mm256_set1_ps(weight->buf[(size_t)k * C + c]);
            y = _mm256_fmadd_ps(x, wv, y);
          }
          float *o = &output->buf[(size_t)n * (size_t)K * H * W +
                                  (size_t)k * H * W + (size_t)oh * W + ow];
          _mm256_storeu_ps(o, y);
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

void Conv2d(Tensor *inp, Tensor *w, Tensor *b, Tensor *out, int stride, int pad,
            int dilation, bool has_bias) {
  const int N = inp->shape[0], C = inp->shape[1];
  const int H = inp->shape[2], W = inp->shape[3];
  const int K = w->shape[0];
  const int R = w->shape[2], S = w->shape[3];
  const int OH = out->shape[2], OW = out->shape[3];

  if (R == 3 && S == 3) {
    Conv2d_Winograd_3x3(inp, w, b, out, pad, has_bias);
    return;
  }
  if (R == 1 && S == 1) {
    Conv1x1_Optimized(inp, w, b, out, has_bias);
    return;
  }
  if (R == 4 && S == 4) {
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

          const int ow_interior_start = max(0, pad);
          const int ow_interior_end = min(OW - 8, W - 11 + pad);

          int ow = 0;

          for (; ow < ow_interior_start; ++ow) {
            const int w0 = ow - pad;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (int c = 0; c < C; ++c) {
              const float *wc0 = &w->buf[(k0 + 0) * C * 16 + c * 16];
              const float *wc1 = &w->buf[(k0 + 1) * C * 16 + c * 16];
              for (int r = 0; r < 4; ++r) {
                const int h = h0 + r;
                if ((unsigned)h >= (unsigned)H) continue;
                const float *row =
                    &inp->buf[n * n_stride_in + c * c_stride_in + h * W];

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
            auto hsum = [](__m256 v) -> float {
              __m128 lo = _mm256_castps256_ps128(v);
              __m128 hi = _mm256_extractf128_ps(v, 1);
              __m128 s = _mm_add_ps(lo, hi);
              s = _mm_hadd_ps(s, s);
              s = _mm_hadd_ps(s, s);
              return _mm_cvtss_f32(s);
            };
            float out0 = hsum(acc0) + (has_bias ? b->buf[k0 + 0] : 0.f);
            float out1 = hsum(acc1) + (has_bias ? b->buf[k0 + 1] : 0.f);
            out->buf[n * n_stride_out + (k0 + 0) * k_stride_out + oh * OW +
                     ow] = out0;
            out->buf[n * n_stride_out + (k0 + 1) * k_stride_out + oh * OW +
                     ow] = out1;
          }

          for (; ow <= ow_interior_end; ow += 8) {
            __m256 y0 =
                has_bias ? _mm256_set1_ps(b->buf[k0 + 0]) : _mm256_setzero_ps();
            __m256 y1 =
                has_bias ? _mm256_set1_ps(b->buf[k0 + 1]) : _mm256_setzero_ps();

            const int w0 = ow - pad;

            for (int c = 0; c < C; ++c) {
              const float *wc0 = &w->buf[(k0 + 0) * C * 16 + c * 16];
              const float *wc1 = &w->buf[(k0 + 1) * C * 16 + c * 16];

              for (int r = 0; r < 4; ++r) {
                const int h = h0 + r;
                if ((unsigned)h >= (unsigned)H) continue;

                const float *row =
                    &inp->buf[n * n_stride_in + c * c_stride_in + h * W];

                __m256 x0 = _mm256_load_ps(row + w0 + 0);
                __m256 x1 = _mm256_load_ps(row + w0 + 1);
                __m256 x2 = _mm256_load_ps(row + w0 + 2);
                __m256 x3 = _mm256_load_ps(row + w0 + 3);

                __m256 w00 = _mm256_set1_ps(wc0[r * 4 + 0]);
                __m256 w01 = _mm256_set1_ps(wc0[r * 4 + 1]);
                __m256 w02 = _mm256_set1_ps(wc0[r * 4 + 2]);
                __m256 w03 = _mm256_set1_ps(wc0[r * 4 + 3]);

                __m256 w10 = _mm256_set1_ps(wc1[r * 4 + 0]);
                __m256 w11 = _mm256_set1_ps(wc1[r * 4 + 1]);
                __m256 w12 = _mm256_set1_ps(wc1[r * 4 + 2]);
                __m256 w13 = _mm256_set1_ps(wc1[r * 4 + 3]);

                y0 = _mm256_fmadd_ps(x0, w00, y0);
                y0 = _mm256_fmadd_ps(x1, w01, y0);
                y0 = _mm256_fmadd_ps(x2, w02, y0);
                y0 = _mm256_fmadd_ps(x3, w03, y0);

                y1 = _mm256_fmadd_ps(x0, w10, y1);
                y1 = _mm256_fmadd_ps(x1, w11, y1);
                y1 = _mm256_fmadd_ps(x2, w12, y1);
                y1 = _mm256_fmadd_ps(x3, w13, y1);
              }
            }

            float *out0 = &out->buf[n * n_stride_out + (k0 + 0) * k_stride_out +
                                    oh * OW + ow];
            float *out1 = &out->buf[n * n_stride_out + (k0 + 1) * k_stride_out +
                                    oh * OW + ow];
            _mm256_storeu_ps(out0, y0);
            _mm256_storeu_ps(out1, y1);
          }

          for (; ow < OW; ++ow) {
            const int w0 = ow - pad;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (int c = 0; c < C; ++c) {
              const float *wc0 = &w->buf[(k0 + 0) * C * 16 + c * 16];
              const float *wc1 = &w->buf[(k0 + 1) * C * 16 + c * 16];
              for (int r = 0; r < 4; ++r) {
                const int h = h0 + r;
                if ((unsigned)h >= (unsigned)H) continue;
                const float *row =
                    &inp->buf[n * n_stride_in + c * c_stride_in + h * W];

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
            auto hsum = [](__m256 v) -> float {
              __m128 lo = _mm256_castps256_ps128(v);
              __m128 hi = _mm256_extractf128_ps(v, 1);
              __m128 s = _mm_add_ps(lo, hi);
              s = _mm_hadd_ps(s, s);
              s = _mm_hadd_ps(s, s);
              return _mm_cvtss_f32(s);
            };
            float out0 = hsum(acc0) + (has_bias ? b->buf[k0 + 0] : 0.f);
            float out1 = hsum(acc1) + (has_bias ? b->buf[k0 + 1] : 0.f);
            out->buf[n * n_stride_out + (k0 + 0) * k_stride_out + oh * OW +
                     ow] = out0;
            out->buf[n * n_stride_out + (k0 + 1) * k_stride_out + oh * OW +
                     ow] = out1;
          }
        }
      }
    }

#pragma omp parallel for collapse(3) schedule(static)
    for (int n = 0; n < N; ++n) {
      for (int k = K_even; k < K; ++k) {
        for (int oh = 0; oh < OH; ++oh) {
          const int h0 = oh - pad;
          const int ow_interior_start = max(0, pad);
          const int ow_interior_end = min(OW - 8, W - 11 + pad);
          int ow = 0;

          for (; ow < ow_interior_start; ++ow) {
            const int w0 = ow - pad;
            __m256 acc = _mm256_setzero_ps();
            for (int c = 0; c < C; ++c) {
              const float *wc = &w->buf[k * C * 16 + c * 16];
              for (int r = 0; r < 4; ++r) {
                const int h = h0 + r;
                if ((unsigned)h >= (unsigned)H) continue;
                const float *row =
                    &inp->buf[n * n_stride_in + c * c_stride_in + h * W];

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
            auto hsum = [](__m256 v) -> float {
              __m128 lo = _mm256_castps256_ps128(v);
              __m128 hi = _mm256_extractf128_ps(v, 1);
              __m128 s = _mm_add_ps(lo, hi);
              s = _mm_hadd_ps(s, s);
              s = _mm_hadd_ps(s, s);
              return _mm_cvtss_f32(s);
            };
            float outv = hsum(acc) + (has_bias ? b->buf[k] : 0.f);
            out->buf[n * n_stride_out + k * k_stride_out + oh * OW + ow] = outv;
          }

          for (; ow <= ow_interior_end; ow += 8) {
            __m256 y =
                has_bias ? _mm256_set1_ps(b->buf[k]) : _mm256_setzero_ps();
            const int w0 = ow - pad;

            for (int c = 0; c < C; ++c) {
              const float *wc = &w->buf[k * C * 16 + c * 16];
              for (int r = 0; r < 4; ++r) {
                const int h = h0 + r;
                if ((unsigned)h >= (unsigned)H) continue;
                const float *row =
                    &inp->buf[n * n_stride_in + c * c_stride_in + h * W];

                __m256 x0 = _mm256_loadu_ps(row + w0 + 0);
                __m256 x1 = _mm256_loadu_ps(row + w0 + 1);
                __m256 x2 = _mm256_loadu_ps(row + w0 + 2);
                __m256 x3 = _mm256_loadu_ps(row + w0 + 3);

                __m256 w0v = _mm256_set1_ps(wc[r * 4 + 0]);
                __m256 w1v = _mm256_set1_ps(wc[r * 4 + 1]);
                __m256 w2v = _mm256_set1_ps(wc[r * 4 + 2]);
                __m256 w3v = _mm256_set1_ps(wc[r * 4 + 3]);

                y = _mm256_fmadd_ps(x0, w0v, y);
                y = _mm256_fmadd_ps(x1, w1v, y);
                y = _mm256_fmadd_ps(x2, w2v, y);
                y = _mm256_fmadd_ps(x3, w3v, y);
              }
            }
            _mm256_storeu_ps(
                &out->buf[n * n_stride_out + k * k_stride_out + oh * OW + ow],
                y);
          }

          for (; ow < OW; ++ow) {
            const int w0 = ow - pad;
            __m256 acc = _mm256_setzero_ps();
            for (int c = 0; c < C; ++c) {
              const float *wc = &w->buf[k * C * 16 + c * 16];
              for (int r = 0; r < 4; ++r) {
                const int h = h0 + r;
                if ((unsigned)h >= (unsigned)H) continue;
                const float *row =
                    &inp->buf[n * n_stride_in + c * c_stride_in + h * W];

                float x0 = (w0 >= 0 && w0 < W) ? row[w0] : 0.f;
                float x1 = (w0 + 1 >= 0 && w0 + 1 < W) ? row[w0 + 1] : 0.f;
                float x2 = (w0 + 2 >= 0 && w0 + 2 < W) ? row[w0 + 2] : 0.f;
                float x3 = (w0 + 3 >= 0 && w0 + 3 < W) ? row[w0 + 3] : 0.f;

                __m128 low4 = _mm_set_ps(x3, x2, x1, x0);
                __m256 x = _mm256_insertf128_ps(_mm256_castps128_ps256(low4),
                                                _mm_setzero_ps(), 1);
                __m128 wf = _mm_loadu_ps(&wc[r * 4]);
                __m256 wv = _mm256_insertf128_ps(_mm256_castps128_ps256(wf),
                                                 _mm_setzero_ps(), 1);
                acc = _mm256_fmadd_ps(x, wv, acc);
              }
            }
            auto hsum = [](__m256 v) -> float {
              __m128 lo = _mm256_castps256_ps128(v);
              __m128 hi = _mm256_extractf128_ps(v, 1);
              __m128 s = _mm_add_ps(lo, hi);
              s = _mm_hadd_ps(s, s);
              s = _mm_hadd_ps(s, s);
              return _mm_cvtss_f32(s);
            };
            float outv = hsum(acc) + (has_bias ? b->buf[k] : 0.f);
            out->buf[n * n_stride_out + k * k_stride_out + oh * OW + ow] = outv;
          }
        }
      }
    }
    return;
  }
}

void MatrixMultiply(const float *A, const float *B, float *C, int M, int N, int K,
            int _TILE_I_SIZE = TILE_I_SIZE, int _TILE_J_SIZE = TILE_J_SIZE,
            int _TILE_K_SIZE = TILE_K_SIZE) {
#pragma omp parallel for schedule(static) collapse(2)
  for (int ii = 0; ii < M; ii += _TILE_I_SIZE) {
    for (int jj = 0; jj < N; jj += _TILE_J_SIZE) {
      for (int kk = 0; kk < K; kk += _TILE_K_SIZE) {
        int i_end = (ii + _TILE_I_SIZE < M) ? ii + _TILE_I_SIZE : M;
        int k_end = (kk + _TILE_K_SIZE < K) ? kk + _TILE_K_SIZE : K;
        int j_end = (jj + _TILE_J_SIZE < N) ? jj + _TILE_J_SIZE : N;

        int i = ii;
        for (; i + 3 < i_end; i += 4) {
          int k = kk;
          for (; k + 3 < k_end; k += 4) {
            const int row0_offset = i * K + k;
            const int row1_offset = row0_offset + K;
            const int row2_offset = row1_offset + K;
            const int row3_offset = row2_offset + K;

            __m128 a_row0 = _mm_load_ps(&A[row0_offset]);
            __m128 a_row1 = _mm_load_ps(&A[row1_offset]);
            __m128 a_row2 = _mm_load_ps(&A[row2_offset]);
            __m128 a_row3 = _mm_load_ps(&A[row3_offset]);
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
              const int col0_offset = k * N + j;
              const int col1_offset = col0_offset + N;
              const int col2_offset = col1_offset + N;
              const int col3_offset = col2_offset + N;

              const int c_row0_offset = i * N + j;
              const int c_row1_offset = c_row0_offset + N;
              const int c_row2_offset = c_row1_offset + N;
              const int c_row3_offset = c_row2_offset + N;

              __m256 b0_low = _mm256_load_ps(&B[col0_offset]);
              __m256 b0_high = _mm256_load_ps(&B[col0_offset + 8]);
              __m256 b1_low = _mm256_load_ps(&B[col1_offset]);
              __m256 b1_high = _mm256_load_ps(&B[col1_offset + 8]);
              __m256 b2_low = _mm256_load_ps(&B[col2_offset]);
              __m256 b2_high = _mm256_load_ps(&B[col2_offset + 8]);
              __m256 b3_low = _mm256_load_ps(&B[col3_offset]);
              __m256 b3_high = _mm256_load_ps(&B[col3_offset + 8]);

              __m256 c0_low = _mm256_load_ps(&C[c_row0_offset]);
              __m256 c0_high = _mm256_load_ps(&C[c_row0_offset + 8]);
              __m256 c1_low = _mm256_load_ps(&C[c_row1_offset]);
              __m256 c1_high = _mm256_load_ps(&C[c_row1_offset + 8]);
              __m256 c2_low = _mm256_load_ps(&C[c_row2_offset]);
              __m256 c2_high = _mm256_load_ps(&C[c_row2_offset + 8]);
              __m256 c3_low = _mm256_load_ps(&C[c_row3_offset]);
              __m256 c3_high = _mm256_load_ps(&C[c_row3_offset + 8]);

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

              _mm256_store_ps(&C[c_row0_offset], c0_low);
              _mm256_store_ps(&C[c_row0_offset + 8], c0_high);
              _mm256_store_ps(&C[c_row1_offset], c1_low);
              _mm256_store_ps(&C[c_row1_offset + 8], c1_high);
              _mm256_store_ps(&C[c_row2_offset], c2_low);
              _mm256_store_ps(&C[c_row2_offset + 8], c2_high);
              _mm256_store_ps(&C[c_row3_offset], c3_low);
              _mm256_store_ps(&C[c_row3_offset + 8], c3_high);
            }
            for (; j < j_end; j++) {
              for (int k_s = k; k_s < k + 4; k_s++) {
                C[i * N + j] += A[i * K + k_s] * B[k_s * N + j];
                C[(i + 1) * N + j] += A[(i + 1) * K + k_s] * B[k_s * N + j];
                C[(i + 2) * N + j] += A[(i + 2) * K + k_s] * B[k_s * N + j];
                C[(i + 3) * N + j] += A[(i + 3) * K + k_s] * B[k_s * N + j];
              }
            }
          }
          for (; k < k_end; k++) {
            for (int j = jj; j < j_end; j++) {
              C[i * N + j] += A[i * K + k] * B[k * N + j];
              C[(i + 1) * N + j] += A[(i + 1) * K + k] * B[k * N + j];
              C[(i + 2) * N + j] += A[(i + 2) * K + k] * B[k * N + j];
              C[(i + 3) * N + j] += A[(i + 3) * K + k] * B[k * N + j];
            }
          }
        }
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

void ConvTranspose2d(Tensor *input, Tensor *weight, Tensor *output, int stride,
                     int pad) {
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

  MatrixMultiply(input_buf, weight->buf, output_buf_, input_matrix_rows,
         weight_matrix_cols, weight_matrix_rows);

#pragma omp parallel for collapse(2) schedule(static)
  for (size_t n = 0; n < N; ++n) {
    for (size_t k = 0; k < K; ++k) {
      float *out_plane = output->buf + (n * K + k) * OH * OW;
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
                    size_t j =
                        input_row_base + j_base_k + r * S + s + (size_t)u;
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
void transpose(Tensor *input, Tensor *output) {
  const size_t N = input->shape[0];
  const size_t C = input->shape[1];
  const size_t H = input->shape[2];
  const size_t W = input->shape[3];

#pragma omp parallel for collapse(3)
  for (size_t n = 0; n < N; n++) {
    for (size_t c = 0; c < C; c++) {
      for (size_t h = 0; h < H; h++) {
        const size_t base_in = ((n * C + c) * H + h) * W;
        const size_t base_out = ((c * N + n) * H + h) * W;

        float *in_ptr = input->buf + base_in;
        float *out_ptr = output->buf + base_out;

        size_t w = 0;

        const size_t W32 = (W / 32) * 32;
        for (; w < W32; w += 32) {
          __m256 a0 = _mm256_load_ps(in_ptr + w + 0);
          __m256 a1 = _mm256_load_ps(in_ptr + w + 8);
          __m256 a2 = _mm256_load_ps(in_ptr + w + 16);
          __m256 a3 = _mm256_load_ps(in_ptr + w + 24);
          _mm256_store_ps(out_ptr + w + 0, a0);
          _mm256_store_ps(out_ptr + w + 8, a1);
          _mm256_store_ps(out_ptr + w + 16, a2);
          _mm256_store_ps(out_ptr + w + 24, a3);
        }

        const size_t W8 = ((W - w) / 8) * 8;
        const size_t w_end8 = w + W8;
        for (; w < w_end8; w += 8) {
          __m256 a = _mm256_load_ps(in_ptr + w);
          _mm256_store_ps(out_ptr + w, a);
        }

        for (; w < W; ++w) {
          out_ptr[w] = in_ptr[w];
        }
      }
    }
  }
}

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
      for (int i = 0; i < 8; ++i) sum += temp[i];

      for (; k < K; ++k) {
        sum += in->buf[m * K + k] * w->buf[n * K + k];
      }

      sum *= scale;
      sum += b->buf[n] * lr_mul;

      out->buf[m * N + n] = sum;
    }
  }
}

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
  const size_t in_C = input->shape[1];
  const size_t out_C = conv_weight->shape[0];
  const size_t Kdim = conv_weight->shape[2];
  const size_t KRS = Kdim * Kdim;

  Linear(style, modulate_weight, modulate_bias, style_a, 1.0f);
  const float *__restrict st = style_a->buf;

  const float scale = 1.0f / sqrtf((float)(in_C * KRS));

#pragma omp parallel for schedule(static)
  for (size_t ic = 0; ic < in_C; ++ic) {
    float v = st[ic] * scale;
    m_styleModulation[ic] = v;
    m_styleSquared[ic] = v * v;
  }

  const float *__restrict cw = conv_weight->buf;
  float *__restrict wa = weight_a->buf;

  if (demodulate) {
    float *__restrict dem = demod_a->buf;

#pragma omp parallel for schedule(static)
    for (size_t oc = 0; oc < out_C; ++oc) {
      double acc = 0.0;
      for (size_t ic = 0; ic < in_C; ++ic) {
        const float s2 = m_styleSquared[ic];
        const float *__restrict wptr = &cw[(oc * in_C + ic) * KRS];

#pragma omp simd reduction(+ : acc)
        for (size_t k = 0; k < KRS; ++k) {
          float w = wptr[k];
          acc += (double)w * (double)w * (double)s2;
        }
      }
      dem[oc] = 1.0f / sqrtf((float)acc + 1e-8f);
    }
  }

#pragma omp parallel for collapse(2) schedule(static)
  for (size_t oc = 0; oc < out_C; ++oc) {
    for (size_t ic = 0; ic < in_C; ++ic) {
      const float g =
          m_styleModulation[ic] * (demodulate ? demod_a->buf[oc] : 1.0f);

      const size_t base = (oc * in_C + ic) * KRS;
      const float *__restrict src = &cw[base];
      float *__restrict dst = &wa[base];

      __m256 gg = _mm256_set1_ps(g);
      size_t k = 0;
      for (; k + 8 <= KRS; k += 8) {
        __m256 a = _mm256_loadu_ps(src + k);
        _mm256_storeu_ps(dst + k, _mm256_mul_ps(a, gg));
      }
      for (; k < KRS; ++k) dst[k] = src[k] * g;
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

static inline void PostOps_NoiseBias_LeakyReLU(Tensor *out, const Tensor *noise,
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
  PostOps_NoiseBias_LeakyReLU(output, noise, conv_bias);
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