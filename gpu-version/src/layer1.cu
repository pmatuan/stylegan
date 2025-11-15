#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cuda/pipeline>

#include "layer.h"

using namespace nvcuda;

#define BLOCK_SIZE_M 64
#define BLOCK_SIZE_N 64
#define BLOCK_SIZE_K 32
#define THREADS_PER_BLOCK 256
#define WARPS_M 2
#define WARPS_N 4
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define FRAGS_PER_WARP_M (BLOCK_SIZE_M / (WARPS_M * WMMA_M))
#define FRAGS_PER_WARP_N (BLOCK_SIZE_N / (WARPS_N * WMMA_N))
#define PADDING 8
#define SHMEM_STRIDE_A (BLOCK_SIZE_K + PADDING)
#define SHMEM_STRIDE_B (BLOCK_SIZE_K + PADDING)
#define PIPELINE_STAGES 2
#define VEC_SIZE 4
#define BLOCK_SIZE 256
#define CEIL(a, b) (((a) + (b) - 1) / (b))

static float *g_input_buf = nullptr;
static float *g_output_buf = nullptr;
static bool g_buffers_initialized = false;

void initializeBuffers() {
  if (g_buffers_initialized) return;
  CHECK_CUDA(cudaMalloc(&g_input_buf, 1212715008 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&g_output_buf, 75497472 * sizeof(float)));
  g_buffers_initialized = true;
}

__global__ void styled_conv_post_ops_kernel(float *__restrict__ x,
                                            const float *__restrict__ noise,
                                            const float *__restrict__ bias,
                                            int C, int H, int W,
                                            float neg_slope, float gain) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = blockIdx.y * blockDim.y + threadIdx.y;
  const int c = blockIdx.z;
  if (w >= W || h >= H || c >= C) return;

  const size_t hw_idx = (size_t)h * W + w;
  const size_t idx = (size_t)c * H * W + hw_idx;

  float v = x[idx];
  v += noise[hw_idx] + bias[c];
  if (v < 0.0f) v *= neg_slope;
  v *= gain;
  x[idx] = v;
}

static inline void PostOps_NoiseBias_LeakyReLU(Tensor *out, Tensor *noise,
                                            Tensor *bias) {
                                              
  const int C = (int)out->shape[1];
  const int H = (int)out->shape[2];
  const int W = (int)out->shape[3];

  const float negative_slope = 0.2f;
  const float gain = sqrtf(2.0f);

  dim3 block(16, 16, 1);
  dim3 grid(CEIL(W, block.x), CEIL(H, block.y), C);
  styled_conv_post_ops_kernel<<<grid, block>>>(out->buf, noise->buf, bias->buf,
                                               C, H, W, negative_slope, gain);
  CHECK_CUDA(cudaGetLastError());
}

__global__ void pixelnorm_inplace_kernel(float* __restrict__ x, int C) {
  extern __shared__ float ssum[];
  const int tid = threadIdx.x;

  float local = 0.f;
  for (int i = tid; i < C; i += blockDim.x) {
    float v = x[i];
    local += v * v;
  }
  ssum[tid] = local;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) ssum[tid] += ssum[tid + offset];
    __syncthreads();
  }

  const float inv = rsqrtf((ssum[0] / (float)C) + 1e-8f);

  for (int i = tid; i < C; i += blockDim.x) {
    x[i] *= inv;
  }
}
void PixelNorm(Tensor *inout) {
  
  const int C = (int)inout->shape[1];
  const int threads = 256;
  const dim3 block(threads);
  const dim3 grid(1);
  const size_t smem = threads * sizeof(float);
  pixelnorm_inplace_kernel<<<grid, block, smem>>>(inout->buf, C);
  CHECK_CUDA(cudaGetLastError());
  
}


__global__ void upsample_pad_kernel(const float *__restrict__ in,
                                    float *__restrict__ out, int C, int H,
                                    int W, int OH, int OW, int up, int pad0) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_input_elements = C * H * W;
  const int base_idx = tid * 4;
  if (base_idx >= total_input_elements) return;

  float4 v = {0.f, 0.f, 0.f, 0.f};
  if (base_idx + 3 < total_input_elements) {
    v = *reinterpret_cast<const float4 *>(&in[base_idx]);
  } else {
    for (int i = 0; i < 4 && (base_idx + i) < total_input_elements; ++i)
      reinterpret_cast<float *>(&v)[i] = in[base_idx + i];
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = base_idx + i;
    if (idx >= total_input_elements) break;

    const int c = idx / (H * W);
    const int hw = idx % (H * W);
    const int h = hw / W;
    const int w = hw % W;

    const int oh = h * up + pad0;
    const int ow = w * up + pad0;
    const int out_idx = c * OH * OW + oh * OW + ow;

    out[out_idx] = reinterpret_cast<float *>(&v)[i];
  }
}

void UpsamplePad(Tensor *input, Tensor *output, int up, int pad0, int pad1) {
  
  int C = (int)input->shape[1];
  int H = (int)input->shape[2];
  int W = (int)input->shape[3];
  int OH = up * H + pad0 + pad1;
  int OW = up * W + pad0 + pad1;

  CHECK_CUDA(cudaMemset(output->buf, 0, (size_t)C * OH * OW * sizeof(float)));

  const int total_elements = C * H * W;
  const int elements_per_thread = 4;
  const int threads_needed =
      (total_elements + elements_per_thread - 1) / elements_per_thread;

  dim3 block(256);
  dim3 grid(CEIL(threads_needed, block.x));

  upsample_pad_kernel<<<grid, block>>>(input->buf, output->buf, C, H, W, OH, OW,
                                       up, pad0);
  CHECK_CUDA(cudaGetLastError());
  
}

__global__ void wmma_matmul_f32ab_f32c_kernel(const float *__restrict__ A,
                                              const float *__restrict__ B,
                                              float *__restrict__ C, int M,
                                              int N, int K) {
  __shared__ half sh_A[PIPELINE_STAGES][BLOCK_SIZE_M * SHMEM_STRIDE_A];
  __shared__ half sh_B[PIPELINE_STAGES][BLOCK_SIZE_N * SHMEM_STRIDE_B];

  const int block_row = blockIdx.y;
  const int block_col = blockIdx.x;
  const int warp_id = threadIdx.x / warpSize;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float>
      acc_frag[FRAGS_PER_WARP_M][FRAGS_PER_WARP_N];
#pragma unroll
  for (int i = 0; i < FRAGS_PER_WARP_M; ++i)
#pragma unroll
    for (int j = 0; j < FRAGS_PER_WARP_N; ++j)
      wmma::fill_fragment(acc_frag[i][j], 0.0f);

  wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major>
      a_frag;
  wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major>
      b_frag;

  auto pipe = cuda::make_pipeline();
  const int num_k_tiles = (K + BLOCK_SIZE_K - 1) / BLOCK_SIZE_K;

  for (int stage = 0;
       stage < (num_k_tiles < PIPELINE_STAGES ? num_k_tiles : PIPELINE_STAGES);
       ++stage) {
    pipe.producer_acquire();
    const int k_tile_offset = stage * BLOCK_SIZE_K;

    const int num_vec_A = (BLOCK_SIZE_M * BLOCK_SIZE_K) / VEC_SIZE;
    for (int i = threadIdx.x; i < num_vec_A; i += THREADS_PER_BLOCK) {
      const int elem = i * VEC_SIZE;
      const int row = elem / BLOCK_SIZE_K;
      const int col = elem % BLOCK_SIZE_K;
      const int gr = block_row * BLOCK_SIZE_M + row;
      const int gc = k_tile_offset + col;

      float tmp[VEC_SIZE] = {0, 0, 0, 0};
      if (gr < M && gc < K) {
        if (gc + VEC_SIZE <= K) {
          *reinterpret_cast<float4 *>(tmp) =
              *reinterpret_cast<const float4 *>(&A[gr * K + gc]);
        } else {
#pragma unroll
          for (int j = 0; j < VEC_SIZE; ++j)
            if (gc + j < K) tmp[j] = A[gr * K + gc + j];
        }
      }
      half *dst = &sh_A[stage][row * SHMEM_STRIDE_A + col];
      dst[0] = __float2half(tmp[0]);
      dst[1] = __float2half(tmp[1]);
      dst[2] = __float2half(tmp[2]);
      dst[3] = __float2half(tmp[3]);
    }

    for (int i = threadIdx.x; i < BLOCK_SIZE_K * BLOCK_SIZE_N;
         i += THREADS_PER_BLOCK) {
      const int sr = i / BLOCK_SIZE_N;
      const int sc = i % BLOCK_SIZE_N;
      const int gr = k_tile_offset + sr;
      const int gc = block_col * BLOCK_SIZE_N + sc;
      sh_B[stage][sc * SHMEM_STRIDE_B + sr] = (gr < K && gc < N)
                                                  ? __float2half(B[gr * N + gc])
                                                  : __float2half(0.0f);
    }
    pipe.producer_commit();
  }
  __syncthreads();

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int stage = kt % PIPELINE_STAGES;
    pipe.consumer_wait();
    __syncthreads();

#pragma unroll
    for (int kfrag = 0; kfrag < BLOCK_SIZE_K; kfrag += WMMA_K) {
#pragma unroll
      for (int fm = 0; fm < FRAGS_PER_WARP_M; ++fm) {
#pragma unroll
        for (int fn = 0; fn < FRAGS_PER_WARP_N; ++fn) {
          const int a_row = (warp_m * FRAGS_PER_WARP_M + fm) * WMMA_M;
          const int b_row = (warp_n * FRAGS_PER_WARP_N + fn) * WMMA_N;
          const half *ap = &sh_A[stage][a_row * SHMEM_STRIDE_A + kfrag];
          const half *bp = &sh_B[stage][b_row * SHMEM_STRIDE_B + kfrag];
          wmma::load_matrix_sync(a_frag, ap, SHMEM_STRIDE_A);
          wmma::load_matrix_sync(b_frag, bp, SHMEM_STRIDE_B);
          wmma::mma_sync(acc_frag[fm][fn], a_frag, b_frag, acc_frag[fm][fn]);
        }
      }
    }
    __syncthreads();
    pipe.consumer_release();

    const int next = kt + PIPELINE_STAGES;
    if (next < num_k_tiles) {
      const int load_stage = next % PIPELINE_STAGES;
      const int k_tile_offset = next * BLOCK_SIZE_K;
      pipe.producer_acquire();

      const int num_vec_A = (BLOCK_SIZE_M * BLOCK_SIZE_K) / VEC_SIZE;
      for (int i = threadIdx.x; i < num_vec_A; i += THREADS_PER_BLOCK) {
        const int elem = i * VEC_SIZE;
        const int row = elem / BLOCK_SIZE_K;
        const int col = elem % BLOCK_SIZE_K;
        const int gr = block_row * BLOCK_SIZE_M + row;
        const int gc = k_tile_offset + col;

        float tmp[VEC_SIZE] = {0, 0, 0, 0};
        if (gr < M && gc < K) {
          if (gc + VEC_SIZE <= K) {
            *reinterpret_cast<float4 *>(tmp) =
                *reinterpret_cast<const float4 *>(&A[gr * K + gc]);
          } else {
#pragma unroll
            for (int j = 0; j < VEC_SIZE; ++j)
              if (gc + j < K) tmp[j] = A[gr * K + gc + j];
          }
        }
        half *dst = &sh_A[load_stage][row * SHMEM_STRIDE_A + col];
        dst[0] = __float2half(tmp[0]);
        dst[1] = __float2half(tmp[1]);
        dst[2] = __float2half(tmp[2]);
        dst[3] = __float2half(tmp[3]);
      }

      for (int i = threadIdx.x; i < BLOCK_SIZE_K * BLOCK_SIZE_N;
           i += THREADS_PER_BLOCK) {
        const int sr = i / BLOCK_SIZE_N;
        const int sc = i % BLOCK_SIZE_N;
        const int gr = k_tile_offset + sr;
        const int gc = block_col * BLOCK_SIZE_N + sc;
        sh_B[load_stage][sc * SHMEM_STRIDE_B + sr] =
            (gr < K && gc < N) ? __float2half(B[gr * N + gc])
                               : __float2half(0.0f);
      }
      pipe.producer_commit();
    }
  }

#pragma unroll
  for (int fm = 0; fm < FRAGS_PER_WARP_M; ++fm) {
#pragma unroll
    for (int fn = 0; fn < FRAGS_PER_WARP_N; ++fn) {
      const int orow =
          block_row * BLOCK_SIZE_M + (warp_m * FRAGS_PER_WARP_M + fm) * WMMA_M;
      const int ocol =
          block_col * BLOCK_SIZE_N + (warp_n * FRAGS_PER_WARP_N + fn) * WMMA_N;
      if (orow < M && ocol < N)
        wmma::store_matrix_sync(C + orow * N + ocol, acc_frag[fm][fn], N,
                                wmma::mem_row_major);
    }
  }
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
  
  dim3 grid(CEIL(N, BLOCK_SIZE_N), CEIL(M, BLOCK_SIZE_M));
  dim3 block(256);
  wmma_matmul_f32ab_f32c_kernel<<<grid, block>>>(A, B, C, M, N, K);
  
}

template <int R, int S, int KMAX>
__global__ void k_conv2d_smallK_tiled_optimized(
    const float *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, float *__restrict__ output, int N, int C,
    int H, int W, int K, int OH, int OW, int stride, int pad, int dilation) {
  constexpr int TILE_H = 16;
  constexpr int TILE_W = 16;

  const int n = blockIdx.z;
  const int oh0 = blockIdx.y * TILE_H;
  const int ow0 = blockIdx.x * TILE_W;

  const int th = threadIdx.y;
  const int tw = threadIdx.x;
  const int tid = th * blockDim.x + tw;

  const int tile_in_h = TILE_H * stride + (R - 1) * dilation;
  const int tile_in_w = TILE_W * stride + (S - 1) * dilation;

  extern __shared__ float smem[];
  float *s_in = smem;
  float *s_w = s_in + tile_in_h * tile_in_w;

  const int ih_base0 = oh0 * stride - pad;
  const int iw_base0 = ow0 * stride - pad;

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;

  for (int c = 0; c < C; ++c) {
    const int total_weights = KMAX * R * S;
    for (int i = tid; i < total_weights; i += blockDim.x * blockDim.y) {
      const int k_local = i / (R * S);
      const int rs = i % (R * S);
      const int r = rs / S;
      const int s = rs % S;

      if (k_local < K) {
        const int base = (c * R + r) * S + s;
        const int stride_k = C * R * S;
        s_w[(k_local * R + r) * S + s] = weight[k_local * stride_k + base];
      } else if (k_local < KMAX) {
        s_w[(k_local * R + r) * S + s] = 0.0f;
      }
    }
    __syncthreads();

    const int total_input_elements = tile_in_h * tile_in_w;
    const int vec_loads = (total_input_elements + 3) / 4;

    for (int vec_idx = tid; vec_idx < vec_loads;
         vec_idx += blockDim.x * blockDim.y) {
      const int base_elem = vec_idx * 4;

      float4 input_vals = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int elem_idx = base_elem + i;
        if (elem_idx < total_input_elements) {
          const int tih = elem_idx / tile_in_w;
          const int tiw = elem_idx % tile_in_w;
          const int ih = ih_base0 + tih;
          const int iw = iw_base0 + tiw;

          if ((unsigned)ih < (unsigned)H && (unsigned)iw < (unsigned)W) {
            size_t in_idx = ((size_t)n * C + c) * H * W + (size_t)ih * W + iw;
            reinterpret_cast<float *>(&input_vals)[i] = input[in_idx];
          }
        }
      }

      if (base_elem + 3 < total_input_elements) {
        *reinterpret_cast<float4 *>(&s_in[base_elem]) = input_vals;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int elem_idx = base_elem + i;
          if (elem_idx < total_input_elements) {
            s_in[elem_idx] = reinterpret_cast<float *>(&input_vals)[i];
          }
        }
      }
    }
    __syncthreads();

    const int oh = oh0 + th;
    const int ow = ow0 + tw;
    if (oh < OH && ow < OW) {
      const int base_tih = th * stride;
      const int base_tiw = tw * stride;

#pragma unroll
      for (int rr = 0; rr < R; ++rr) {
        const int tih = base_tih + rr * dilation;
#pragma unroll
        for (int ss = 0; ss < S; ++ss) {
          const int tiw = base_tiw + ss * dilation;
          const float x = s_in[tih * tile_in_w + tiw];

          const float w0 = s_w[(0 * R + rr) * S + ss];
          acc0 = fmaf(x, w0, acc0);

          if (K > 1) {
            const float w1 = s_w[(1 * R + rr) * S + ss];
            acc1 = fmaf(x, w1, acc1);
          }
          if (K > 2) {
            const float w2 = s_w[(2 * R + rr) * S + ss];
            acc2 = fmaf(x, w2, acc2);
          }
        }
      }
    }
    __syncthreads();
  }

  const int oh = oh0 + th;
  const int ow = ow0 + tw;
  if (oh < OH && ow < OW) {
    if (K > 0) {
      float v = acc0 + (bias ? bias[0] : 0.f);
      size_t out0 = (((size_t)n * K + 0) * OH + oh) * OW + ow;
      output[out0] = v;
    }
    if (K > 1) {
      float v = acc1 + (bias ? bias[1] : 0.f);
      size_t out1 = (((size_t)n * K + 1) * OH + oh) * OW + ow;
      output[out1] = v;
    }
    if (K > 2) {
      float v = acc2 + (bias ? bias[2] : 0.f);
      size_t out2 = (((size_t)n * K + 2) * OH + oh) * OW + ow;
      output[out2] = v;
    }
  }
}

struct __align__(8) Half4 {
  half x0, x1, x2, x3;
};

__global__ void im2col_fp16_kernel(const float *__restrict__ input,
                                   half *__restrict__ out_h, int N, int C,
                                   int H, int W, int OH, int OW, int R, int S,
                                   int stride, int pad, int dilation, int Mp,
                                   int Kp, int OHxOW, int RxS) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int base_idx = idx * 4;
  if (base_idx >= Mp * Kp) return;

  int output_row = base_idx % Mp;
  const int output_col = base_idx / Mp;

  const int c = output_col / RxS;
  const int rs = output_col - c * RxS;
  const int r = rs / S;
  const int s = rs - r * S;

  int n = output_row / OHxOW;
  int spatial_idx = output_row - n * OHxOW;
  int oh = spatial_idx / OW;
  int ow = spatial_idx - oh * OW;

  const long channel_offset = (long)c * H * W;
  const float *input_ptr_base = input + channel_offset;

  Half4 pack{};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int cur = base_idx + i;
    half hv = __float2half(0.f);
    if (cur < Mp * Kp) {
      const int ih = oh * stride + r * dilation - pad;
      const int iw = ow * stride + s * dilation - pad;
      if ((unsigned)ih < (unsigned)H && (unsigned)iw < (unsigned)W) {
        const float *inp = input_ptr_base + (long)n * C * H * W;
        hv = __float2half(inp[ih * W + iw]);
      }
      ow++;
      if (ow == OW) {
        ow = 0;
        oh++;
        if (oh == OH) {
          oh = 0;
          n++;
        }
      }
    }
    if (i == 0)
      pack.x0 = hv;
    else if (i == 1)
      pack.x1 = hv;
    else if (i == 2)
      pack.x2 = hv;
    else
      pack.x3 = hv;
  }
  reinterpret_cast<Half4 *>(out_h)[idx] = pack;
}


__global__ void wmma_matmul_f16ab_f32c_kernel(const half *__restrict__ A,
                                              const half *__restrict__ B,
                                              float *__restrict__ C, int M,
                                              int N, int K) {
  __shared__ half sh_A[PIPELINE_STAGES][BLOCK_SIZE_M * SHMEM_STRIDE_A];
  __shared__ half sh_B[PIPELINE_STAGES][BLOCK_SIZE_N * SHMEM_STRIDE_B];

  const int block_row = blockIdx.y;
  const int block_col = blockIdx.x;
  const int warp_id = threadIdx.x / warpSize;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

  using fragA = wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half,
                               wmma::row_major>;
  using fragB = wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half,
                               wmma::col_major>;
  using fragC =
      wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float>;

  fragC acc[FRAGS_PER_WARP_M][FRAGS_PER_WARP_N];
#pragma unroll
  for (int i = 0; i < FRAGS_PER_WARP_M; i++)
#pragma unroll
    for (int j = 0; j < FRAGS_PER_WARP_N; j++)
      wmma::fill_fragment(acc[i][j], 0.0f);

  fragA a_frag;
  fragB b_frag;

  auto pipe = cuda::make_pipeline();
  const int num_k_tiles = (K + BLOCK_SIZE_K - 1) / BLOCK_SIZE_K;

  for (int stage = 0;
       stage < (num_k_tiles < PIPELINE_STAGES ? num_k_tiles : PIPELINE_STAGES);
       ++stage) {
    pipe.producer_acquire();
    const int k_off = stage * BLOCK_SIZE_K;

    const int num_vec_A = (BLOCK_SIZE_M * BLOCK_SIZE_K) / 4;
    for (int i = threadIdx.x; i < num_vec_A; i += THREADS_PER_BLOCK) {
      const int elem = i * 4;
      const int row = elem / BLOCK_SIZE_K;
      const int col = elem % BLOCK_SIZE_K;
      const int gr = block_row * BLOCK_SIZE_M + row;
      const int gc = k_off + col;

      Half4 v{};
      if (gr < M && gc < K) {
        const int remain = K - gc;
        if (remain >= 4) {
          v = *reinterpret_cast<const Half4 *>(&A[gr * K + gc]);
        } else {
          half tmp[4] = {__float2half(0.f), __float2half(0.f),
                         __float2half(0.f), __float2half(0.f)};
#pragma unroll
          for (int t = 0; t < remain; t++) tmp[t] = A[gr * K + gc + t];
          v = *reinterpret_cast<Half4 *>(tmp);
        }
      }
      *reinterpret_cast<Half4 *>(&sh_A[stage][row * SHMEM_STRIDE_A + col]) = v;
    }

    for (int i = threadIdx.x; i < (BLOCK_SIZE_K * BLOCK_SIZE_N);
         i += THREADS_PER_BLOCK) {
      const int sr = i / BLOCK_SIZE_N;
      const int sc = i % BLOCK_SIZE_N;
      const int gr = k_off + sr;
      const int gc = block_col * BLOCK_SIZE_N + sc;
      sh_B[stage][sc * SHMEM_STRIDE_B + sr] =
          (gr < K && gc < N) ? B[gr * N + gc] : __float2half(0.f);
    }
    pipe.producer_commit();
  }
  __syncthreads();

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int stage = kt % PIPELINE_STAGES;
    pipe.consumer_wait();
    __syncthreads();

#pragma unroll
    for (int kfrag = 0; kfrag < BLOCK_SIZE_K; kfrag += WMMA_K) {
#pragma unroll
      for (int fm = 0; fm < FRAGS_PER_WARP_M; ++fm) {
#pragma unroll
        for (int fn = 0; fn < FRAGS_PER_WARP_N; ++fn) {
          const int a_row = (warp_m * FRAGS_PER_WARP_M + fm) * WMMA_M;
          const int b_row = (warp_n * FRAGS_PER_WARP_N + fn) * WMMA_N;
          const half *ap = &sh_A[stage][a_row * SHMEM_STRIDE_A + kfrag];
          const half *bp = &sh_B[stage][b_row * SHMEM_STRIDE_B + kfrag];
          wmma::load_matrix_sync(a_frag, ap, SHMEM_STRIDE_A);
          wmma::load_matrix_sync(b_frag, bp, SHMEM_STRIDE_B);
          wmma::mma_sync(acc[fm][fn], a_frag, b_frag, acc[fm][fn]);
        }
      }
    }
    __syncthreads();
    pipe.consumer_release();

    const int next = kt + PIPELINE_STAGES;
    if (next < num_k_tiles) {
      const int load_stage = next % PIPELINE_STAGES;
      const int k_off = next * BLOCK_SIZE_K;
      pipe.producer_acquire();

      const int num_vec_A = (BLOCK_SIZE_M * BLOCK_SIZE_K) / 4;
      for (int i = threadIdx.x; i < num_vec_A; i += THREADS_PER_BLOCK) {
        const int elem = i * 4;
        const int row = elem / BLOCK_SIZE_K;
        const int col = elem % BLOCK_SIZE_K;
        const int gr = block_row * BLOCK_SIZE_M + row;
        const int gc = k_off + col;

        Half4 v{};
        if (gr < M && gc < K) {
          const int remain = K - gc;
          if (remain >= 4) {
            v = *reinterpret_cast<const Half4 *>(&A[gr * K + gc]);
          } else {
            half tmp[4] = {__float2half(0.f), __float2half(0.f),
                           __float2half(0.f), __float2half(0.f)};
#pragma unroll
            for (int t = 0; t < remain; t++) tmp[t] = A[gr * K + gc + t];
            v = *reinterpret_cast<Half4 *>(tmp);
          }
        }
        *reinterpret_cast<Half4 *>(
            &sh_A[load_stage][row * SHMEM_STRIDE_A + col]) = v;
      }

      for (int i = threadIdx.x; i < (BLOCK_SIZE_K * BLOCK_SIZE_N);
           i += THREADS_PER_BLOCK) {
        const int sr = i / BLOCK_SIZE_N;
        const int sc = i % BLOCK_SIZE_N;
        const int gr = k_off + sr;
        const int gc = block_col * BLOCK_SIZE_N + sc;
        sh_B[load_stage][sc * SHMEM_STRIDE_B + sr] =
            (gr < K && gc < N) ? B[gr * N + gc] : __float2half(0.f);
      }

      pipe.producer_commit();
    }
  }

#pragma unroll
  for (int fm = 0; fm < FRAGS_PER_WARP_M; ++fm)
#pragma unroll
    for (int fn = 0; fn < FRAGS_PER_WARP_N; ++fn) {
      const int orow =
          block_row * BLOCK_SIZE_M + (warp_m * FRAGS_PER_WARP_M + fm) * WMMA_M;
      const int ocol =
          block_col * BLOCK_SIZE_N + (warp_n * FRAGS_PER_WARP_N + fn) * WMMA_N;
      if (orow < M && ocol < N) {
        wmma::store_matrix_sync(C + orow * N + ocol, acc[fm][fn], N,
                                wmma::mem_row_major);
      }
    }
}

static half *input_buf_h = nullptr;
static half *weight_buf_h = nullptr;
static size_t cap_input_h = 0;
static size_t cap_weight_h = 0;

static inline void ensureFp16Buffers(size_t need_input_elems,
                                     size_t need_weight_elems) {
  if (need_input_elems > cap_input_h) {
    if (input_buf_h) CHECK_CUDA(cudaFree(input_buf_h));
    CHECK_CUDA(cudaMalloc(&input_buf_h, need_input_elems * sizeof(half)));
    cap_input_h = need_input_elems;
  }
  if (need_weight_elems > cap_weight_h) {
    if (weight_buf_h) CHECK_CUDA(cudaFree(weight_buf_h));
    CHECK_CUDA(cudaMalloc(&weight_buf_h, need_weight_elems * sizeof(half)));
    cap_weight_h = need_weight_elems;
  }
}

__global__ void float_to_half_kernel(const float *__restrict__ x,
                                     half *__restrict__ y, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half(x[i]);
}

static inline void matmul_fp16AB_acc32C(const half *A_h, const half *B_h,
                                        float *C, int M, int N, int K) {
  dim3 grid(CEIL(N, BLOCK_SIZE_N), CEIL(M, BLOCK_SIZE_M));
  dim3 block(256);
  wmma_matmul_f16ab_f32c_kernel<<<grid, block>>>(A_h, B_h, C, M, N, K);
  CHECK_CUDA(cudaGetLastError());
}

__global__ void k_conv2d_1x1_optimized(const float *__restrict__ input,
                                       const float *__restrict__ weight,
                                       const float *__restrict__ bias,
                                       float *__restrict__ output, int N, int C,
                                       int H, int W, int K) {
  const int hw = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y * blockDim.y + threadIdx.y;
  const int n = blockIdx.z;

  if (hw >= H * W || k >= K) return;

  const int h = hw / W;
  const int w = hw % W;

  float acc = 0.0f;

  int c = 0;
  for (; c + 7 < C; c += 8) {
    float x0 = input[((n * C + c + 0) * H + h) * W + w];
    float x1 = input[((n * C + c + 1) * H + h) * W + w];
    float x2 = input[((n * C + c + 2) * H + h) * W + w];
    float x3 = input[((n * C + c + 3) * H + h) * W + w];
    float x4 = input[((n * C + c + 4) * H + h) * W + w];
    float x5 = input[((n * C + c + 5) * H + h) * W + w];
    float x6 = input[((n * C + c + 6) * H + h) * W + w];
    float x7 = input[((n * C + c + 7) * H + h) * W + w];

    float w0 = weight[k * C + c + 0];
    float w1 = weight[k * C + c + 1];
    float w2 = weight[k * C + c + 2];
    float w3 = weight[k * C + c + 3];
    float w4 = weight[k * C + c + 4];
    float w5 = weight[k * C + c + 5];
    float w6 = weight[k * C + c + 6];
    float w7 = weight[k * C + c + 7];

    acc = fmaf(x0, w0, acc);
    acc = fmaf(x1, w1, acc);
    acc = fmaf(x2, w2, acc);
    acc = fmaf(x3, w3, acc);
    acc = fmaf(x4, w4, acc);
    acc = fmaf(x5, w5, acc);
    acc = fmaf(x6, w6, acc);
    acc = fmaf(x7, w7, acc);
  }

  for (; c + 3 < C; c += 4) {
    float x0 = input[((n * C + c + 0) * H + h) * W + w];
    float x1 = input[((n * C + c + 1) * H + h) * W + w];
    float x2 = input[((n * C + c + 2) * H + h) * W + w];
    float x3 = input[((n * C + c + 3) * H + h) * W + w];

    float w0 = weight[k * C + c + 0];
    float w1 = weight[k * C + c + 1];
    float w2 = weight[k * C + c + 2];
    float w3 = weight[k * C + c + 3];

    acc = fmaf(x0, w0, acc);
    acc = fmaf(x1, w1, acc);
    acc = fmaf(x2, w2, acc);
    acc = fmaf(x3, w3, acc);
  }

  for (; c < C; ++c) {
    float x = input[((n * C + c) * H + h) * W + w];
    float w = weight[k * C + c];
    acc = fmaf(x, w, acc);
  }

  if (bias) acc += bias[k];
  output[((n * K + k) * H + h) * W + w] = acc;
}

void Conv2d(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride, int pad, int dilation, bool has_bias) {
  
  int N = input->shape[0], C = input->shape[1], H = input->shape[2],
      W = input->shape[3];
  int K = weight->shape[0], R = weight->shape[2], S = weight->shape[3];
  int OH = output->shape[2], OW = output->shape[3];

  if (K <= 3) {
    dim3 block(16, 16, 1);
    dim3 grid(CEIL(OW, block.x), CEIL(OH, block.y), N);

    if (R == 1 && S == 1 && dilation == 1) {
      dim3 block2(32, 8, 1);
      dim3 grid2(CEIL(H * W, block2.x), CEIL(K, block2.y), N);
      k_conv2d_1x1_optimized<<<grid2, block2>>>(input->buf, weight->buf,
                                                has_bias ? bias->buf : nullptr,
                                                output->buf, N, C, H, W, K);
      CHECK_CUDA(cudaGetLastError());
      
      return;
    }

    const int tile_in_h = 16 * stride + (R - 1) * dilation;
    const int tile_in_w = 16 * stride + (S - 1) * dilation;
    const size_t smem_bytes = (size_t)tile_in_h * tile_in_w * sizeof(float) +
                              (size_t)3 * R * S * sizeof(float);

    if (R == 3 && S == 3) {
      k_conv2d_smallK_tiled_optimized<3, 3, 3><<<grid, block, smem_bytes>>>(
          input->buf, weight->buf, has_bias ? bias->buf : nullptr, output->buf,
          N, C, H, W, K, OH, OW, stride, pad, dilation);
    } else if (R == 4 && S == 4) {
      k_conv2d_smallK_tiled_optimized<4, 4, 3><<<grid, block, smem_bytes>>>(
          input->buf, weight->buf, has_bias ? bias->buf : nullptr, output->buf,
          N, C, H, W, K, OH, OW, stride, pad, dilation);
    }
    CHECK_CUDA(cudaGetLastError());
    
    return;
  }

  const int Mp = N * OH * OW;
  const int Np = K;
  const int Kp = C * R * S;

  ensureFp16Buffers((size_t)Mp * (size_t)Kp, (size_t)Np * (size_t)Kp);

  {
    const int total_items = Mp * Kp;
    const int vec_items = (total_items + 3) / 4;
    dim3 grid(CEIL(vec_items, BLOCK_SIZE));
    dim3 block(BLOCK_SIZE);
    im2col_fp16_kernel<<<grid, block>>>(input->buf, input_buf_h, N, C, H, W, OH,
                                        OW, R, S, stride, pad, dilation, Mp, Kp,
                                        OH * OW, R * S);
    CHECK_CUDA(cudaGetLastError());
  }

  {
    const size_t n = (size_t)Np * (size_t)Kp;
    dim3 grid(CEIL((int)n, BLOCK_SIZE));
    dim3 block(BLOCK_SIZE);
    float_to_half_kernel<<<grid, block>>>(weight->buf, weight_buf_h, n);
    CHECK_CUDA(cudaGetLastError());
  }

  matmul_fp16AB_acc32C(weight_buf_h, input_buf_h, output->buf, Np, Mp, Kp);
  CHECK_CUDA(cudaGetLastError());
  
}

__global__ void zero_fill_kernel(float *output, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) output[idx] = 0.0f;
}

__global__ void reshape_nchw_to_spatial_major_kernel(const float *input,
                                                     float *input_buf, int N,
                                                     int C, int H, int W) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_elements = N * H * W * C;
  const int base_idx = idx * 4;
  if (base_idx >= total_elements) return;

  float4 vals = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int elem_idx = base_idx + i;
    if (elem_idx < total_elements) {
      const int c = elem_idx % C;
      const int hw = elem_idx / C;
      const int n = hw / (H * W);
      const int spatial = hw % (H * W);
      const int input_idx = n * C * H * W + c * H * W + spatial;
      reinterpret_cast<float *>(&vals)[i] = input[input_idx];
    }
  }

  if (base_idx + 3 < total_elements) {
    *reinterpret_cast<float4 *>(&input_buf[base_idx]) = vals;
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem_idx = base_idx + i;
      if (elem_idx < total_elements)
        input_buf[elem_idx] = reinterpret_cast<float *>(&vals)[i];
    }
  }
}

__global__ void col2im_accumulate_kernel(const float *output_buf, float *output,
                                         int N, int C, int H, int W, int K,
                                         int OH, int OW, int R, int S,
                                         int stride, int pad) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_operations = N * H * W * K * R * S;

  if (idx < total_operations) {
    int temp = idx;
    int s = temp % S;
    temp /= S;
    int r = temp % R;
    temp /= R;
    int k = temp % K;
    temp /= K;
    int w = temp % W;
    temp /= W;
    int h = temp % H;
    temp /= H;
    int n = temp;

    int oh = h * stride - pad + r;
    int ow = w * stride - pad + s;

    if (oh >= 0 && oh < OH && ow >= 0 && ow < OW) {
      int spatial_idx = n * H * W + h * W + w;
      int filter_idx = k * R * S + r * S + s;
      int output_buf_idx = spatial_idx * (K * R * S) + filter_idx;
      int output_idx = n * K * OH * OW + k * OH * OW + oh * OW + ow;
      atomicAdd(&output[output_idx], output_buf[output_buf_idx]);
    }
  }
}


void ConvTranspose2d(Tensor *input, Tensor *weight, Tensor *output, int stride,
                     int pad) {
  
  int N = input->shape[0], C = input->shape[1], H = input->shape[2],
      W = input->shape[3];
  int K = weight->shape[1], R = weight->shape[2], S = weight->shape[3];
  int OH = output->shape[2], OW = output->shape[3];

  int Mp = N * H * W;
  int Np = K * R * S;
  int Kp = C;

  initializeBuffers();

  dim3 input_block(BLOCK_SIZE);
  dim3 input_grid(CEIL(N * H * W * C, input_block.x));
  reshape_nchw_to_spatial_major_kernel<<<input_grid, input_block>>>(
      input->buf, g_input_buf, N, C, H, W);

  matmul(g_input_buf, weight->buf, g_output_buf, Mp, Np, Kp);

  dim3 init_block(BLOCK_SIZE);
  dim3 init_grid(CEIL(N * K * OH * OW, init_block.x));
  zero_fill_kernel<<<init_grid, init_block>>>(output->buf, N * K * OH * OW);

  dim3 col2im_block(BLOCK_SIZE);
  dim3 col2im_grid(CEIL(N * H * W * K * R * S, col2im_block.x));
  col2im_accumulate_kernel<<<col2im_grid, col2im_block>>>(
      g_output_buf, output->buf, N, C, H, W, K, OH, OW, R, S, stride, pad);
      
}

__global__ void transpose_nc_to_cn_kernel(const float *__restrict__ x,
                                          float *__restrict__ y, int N, int C,
                                          int H, int W) {
  const int HW = H * W;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_elements = N * C * HW;
  const int base_idx = tid * 4;
  if (base_idx >= total_elements) return;

  float4 v = {0.f, 0.f, 0.f, 0.f};
  if (base_idx + 3 < total_elements) {
    v = *reinterpret_cast<const float4 *>(&x[base_idx]);
  } else {
    for (int i = 0; i < 4 && (base_idx + i) < total_elements; ++i)
      reinterpret_cast<float *>(&v)[i] = x[base_idx + i];
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = base_idx + i;
    if (idx >= total_elements) break;

    const int hw = idx % HW;
    const int c = (idx / HW) % C;
    const int n = idx / (C * HW);

    const size_t out_idx = ((size_t)c * N + n) * HW + hw;
    y[out_idx] = reinterpret_cast<float *>(&v)[i];
  }
}

void transpose(Tensor *input, Tensor *output) {
  
  const int N = (int)input->shape[0];
  const int C = (int)input->shape[1];
  const int H = (int)input->shape[2];
  const int W = (int)input->shape[3];

  const int total_elements = N * C * H * W;
  const int elements_per_thread = 4;
  const int threads_needed =
      (total_elements + elements_per_thread - 1) / elements_per_thread;

  dim3 block(256);
  dim3 grid(CEIL(threads_needed, block.x));
  transpose_nc_to_cn_kernel<<<grid, block>>>(input->buf, output->buf, N, C, H,
                                             W);
  CHECK_CUDA(cudaGetLastError());
  
}

__global__ void linear_kernel(const float *__restrict__ A,
                              const float *__restrict__ Wt,
                              const float *__restrict__ b,
                              float *__restrict__ O, int M, int N, int K,
                              float scale, float lr_mul) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (n >= N || m >= M) return;

  float acc = 0.f;
  const float *A_row = A + m * K;
  const float *W_row = Wt + n * K;

  int k = 0;
  for (; k + 3 < K; k += 4) {
    float4 a_vec = *reinterpret_cast<const float4 *>(&A_row[k]);
    float4 w_vec = *reinterpret_cast<const float4 *>(&W_row[k]);
    acc = fmaf(a_vec.x, w_vec.x, acc);
    acc = fmaf(a_vec.y, w_vec.y, acc);
    acc = fmaf(a_vec.z, w_vec.z, acc);
    acc = fmaf(a_vec.w, w_vec.w, acc);
  }
  for (; k < K; ++k) acc = fmaf(A_row[k], W_row[k], acc);

  acc *= scale;
  acc += b[n] * lr_mul;
  O[m * N + n] = acc;
}

void Linear(Tensor *in, Tensor *w, Tensor *b, Tensor *out, float lr_mul) {
  
  int M = (int)out->shape[0];
  int N = (int)out->shape[1];
  int K = (int)w->shape[1];

  float scale = (1.0f / sqrtf((float)K)) * lr_mul;

  dim3 block(16, 16, 1);
  dim3 grid(CEIL(N, 16), CEIL(M, 16), 1);
  linear_kernel<<<grid, block>>>(in->buf, w->buf, b->buf, out->buf, M, N, K,
                                 scale, lr_mul);
  CHECK_CUDA(cudaGetLastError());
  
}

__global__ void leaky_relu_kernel(float *__restrict__ x, size_t N,
                                  float neg_slope, float scale) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    float v = x[i];
    if (v < 0.f) v *= neg_slope;
    x[i] = v * scale;
  }
}

void LeakyReLU(Tensor *inout) {
  
  size_t N = inout->num_elem();
  int threads = 256;
  int blocks = CEIL((int)N, threads);
  leaky_relu_kernel<<<blocks, threads>>>(inout->buf, N, 0.2f, sqrtf(2.0f));
  CHECK_CUDA(cudaGetLastError());
  
}

__global__ void add_noise_kernel(float *__restrict__ x,
                                 const float *__restrict__ noise, int C, int H,
                                 int W) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  int h = blockIdx.y * blockDim.y + threadIdx.y;
  int c = blockIdx.z;
  if (w >= W || h >= H || c >= C) return;
  size_t idx = (c * H + h) * W + w;
  x[idx] += noise[h * W + w];
}

void addNoise(Tensor *inout, Tensor *noise) {
  
  int C = (int)inout->shape[1];
  int H = (int)inout->shape[2];
  int W = (int)inout->shape[3];
  dim3 block(16, 16, 1);
  dim3 grid(CEIL(W, 16), CEIL(H, 16), C);
  add_noise_kernel<<<grid, block>>>(inout->buf, noise->buf, C, H, W);
  CHECK_CUDA(cudaGetLastError());
  
}

__global__ void add_bias_kernel(float *__restrict__ x,
                                const float *__restrict__ b, int C, int H,
                                int W) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  int h = blockIdx.y * blockDim.y + threadIdx.y;
  int c = blockIdx.z;
  if (w >= W || h >= H || c >= C) return;
  size_t idx = (c * H + h) * W + w;
  x[idx] += b[c];
}

void addBias(Tensor *inout, Tensor *bias) {
  
  int C = (int)inout->shape[1];
  int H = (int)inout->shape[2];
  int W = (int)inout->shape[3];
  dim3 block(16, 16, 1);
  dim3 grid(CEIL(W, 16), CEIL(H, 16), C);
  add_bias_kernel<<<grid, block>>>(inout->buf, bias->buf, C, H, W);
  CHECK_CUDA(cudaGetLastError());
  
}

__global__ void elem_add_vec4_kernel(float *__restrict__ a,
                                     const float *__restrict__ b, size_t N) {
  const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (base + 3 < N) {
    float4 av = *reinterpret_cast<float4 *>(&a[base]);
    const float4 bv = *reinterpret_cast<const float4 *>(&b[base]);
    av.x += bv.x;
    av.y += bv.y;
    av.z += bv.z;
    av.w += bv.w;
    *reinterpret_cast<float4 *>(&a[base]) = av;
  } else if (base < N) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = base + i;
      if (idx >= N) break;
      a[idx] += b[idx];
    }
  }
}

void elemAdd(Tensor *inout, Tensor *addend) {
  
  size_t N = inout->num_elem();
  int threads = 256;
  int blocks = (N / 4 + threads - 1) / threads;
  elem_add_vec4_kernel<<<blocks, threads>>>(inout->buf, addend->buf, N);
  CHECK_CUDA(cudaGetLastError());
  
}

void upfir2d(Tensor *input, Tensor *kernel, Tensor *output, Tensor *upsample_a,
             Tensor *conv_a, int up, int pad0, int pad1) {
  
  UpsamplePad(input, upsample_a, up, pad0, pad1);
  int C = (int)upsample_a->shape[1];
  int H = (int)upsample_a->shape[2];
  int W = (int)upsample_a->shape[3];
  upsample_a->reshape({C, 1, H, W});
  Conv2d(upsample_a, kernel, nullptr, output, 1, 0, 1, false);
  upsample_a->reshape({1, C, H, W});
  
}

__global__ void modulate_weight_kernel(float *conv_weight, float *style,
                                       float *weight_out, size_t out_C,
                                       size_t in_C, size_t kernel_size,
                                       float scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = out_C * in_C * kernel_size * kernel_size;
  if (idx >= total) return;
  int ic = (idx / (kernel_size * kernel_size)) % in_C;
  weight_out[idx] = conv_weight[idx] * style[ic] * scale;
}

__global__ void demodulate_weight_kernel(float *weight, float *demod,
                                         size_t out_C, size_t in_C,
                                         size_t kernel_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = out_C * in_C * kernel_size * kernel_size;
  if (idx >= total) return;
  int oc = idx / (in_C * kernel_size * kernel_size);
  weight[idx] *= demod[oc];
}

__global__ void compute_demod_inv_rsqrt_kernel(float *weight, float *demod,
                                               size_t out_C, size_t in_C,
                                               size_t kernel_size) {
  int oc = blockIdx.x;

  __shared__ float s_sum[BLOCK_SIZE];
  int tid = threadIdx.x;
  s_sum[tid] = 0.0f;

  size_t num_elements = in_C * kernel_size * kernel_size;
  float *w_oc = weight + oc * num_elements;

  for (size_t i = tid; i < num_elements; i += BLOCK_SIZE) {
    float v = w_oc[i];
    s_sum[tid] += v * v;
  }
  __syncthreads();

  for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
    if (tid < s) s_sum[tid] += s_sum[tid + s];
    __syncthreads();
  }

  if (tid == 0) demod[oc] = __frsqrt_rn(s_sum[0] + 1e-8f);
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

  float scale = 1.0f / sqrtf((float)(in_C * kernel_size * kernel_size));

  int total_weight_elements = out_C * in_C * kernel_size * kernel_size;
  dim3 block(BLOCK_SIZE);
  dim3 grid(CEIL(total_weight_elements, block.x));

  modulate_weight_kernel<<<grid, block>>>(conv_weight->buf, style_a->buf,
                                          weight_a->buf, out_C, in_C,
                                          kernel_size, scale);

  if (demodulate) {
    dim3 demod_grid(out_C);
    compute_demod_inv_rsqrt_kernel<<<demod_grid, block>>>(
        weight_a->buf, demod_a->buf, out_C, in_C, kernel_size);
    demodulate_weight_kernel<<<grid, block>>>(weight_a->buf, demod_a->buf,
                                              out_C, in_C, kernel_size);
  }

  if (upsample) {
    transpose(weight_a, transpose_a);
    ConvTranspose2d(input, transpose_a, conv_a, 2, 0);
    upfir2d(conv_a, kernel, output, upsample_a, conv2_a, up, 1, 1);
  } else {
    Conv2d(input, weight_a, nullptr, output, 1, padding, 1, false);
  }
  
}

static inline void PostOps_NoiseBias_LeakyReLU(Tensor *out, Tensor *noise,
                                            Tensor *bias);  // fwd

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
