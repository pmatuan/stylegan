#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>

#include <cuda/pipeline>

#include "layer.h"

using namespace nvcuda;

#define MATRIX_TILE_M 64
#define MATRIX_TILE_N 64
#define MATRIX_TILE_K 32
#define CUDA_THREADS_PER_BLOCK 256
#define WARP_COUNT_M 2
#define WARP_COUNT_N 4
#define TENSOR_CORE_M 16
#define TENSOR_CORE_N 16
#define TENSOR_CORE_K 16
#define FRAGMENTS_PER_WARP_M (MATRIX_TILE_M / (WARP_COUNT_M * TENSOR_CORE_M))
#define FRAGMENTS_PER_WARP_N (MATRIX_TILE_N / (WARP_COUNT_N * TENSOR_CORE_N))
#define MEMORY_PADDING 8
#define SHARED_MEM_STRIDE_A (MATRIX_TILE_K + MEMORY_PADDING)
#define SHARED_MEM_STRIDE_B (MATRIX_TILE_K + MEMORY_PADDING)
#define ASYNC_PIPELINE_STAGES 2
#define VECTORIZED_LOAD_SIZE 4
#define COMPUTE_TILE_N 32
#define COMPUTE_TILE_C 8
#define HARDWARE_BLOCKS 1024
#define DEFAULT_BLOCK_SIZE 256
#define CEIL(a, b) (((a) + (b) - 1) / (b))

static half *half_precision_input_cache = nullptr;
static half *half_precision_weight_cache = nullptr;
static size_t allocated_input_elements = 0;
static size_t allocated_weight_elements = 0;
struct __align__(8) Half4 {
  half x0, x1, x2, x3;
};

static inline void allocateHalfBuffers(size_t required_input_elems,
                                               size_t required_weight_elems) {
  if (required_input_elems > allocated_input_elements) {
    if (half_precision_input_cache) CHECK_CUDA(cudaFree(half_precision_input_cache));
    CHECK_CUDA(cudaMalloc(&half_precision_input_cache, required_input_elems * sizeof(half)));
    allocated_input_elements = required_input_elems;
  }
  if (required_weight_elems > allocated_weight_elements) {
    if (half_precision_weight_cache) CHECK_CUDA(cudaFree(half_precision_weight_cache));
    CHECK_CUDA(cudaMalloc(&half_precision_weight_cache, required_weight_elems * sizeof(half)));
    allocated_weight_elements = required_weight_elems;
  }
}

__global__ void k_postops_styledconv(float *__restrict__ x,
                                     const float *__restrict__ noise,
                                     const float *__restrict__ bias, int C,
                                     int H, int W, float neg_slope,
                                     float gain) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_hw = H * W;
  const int base_hw = tid * 4;
  
  if (base_hw >= total_hw) return;
  
  const int c = blockIdx.y;
  if (c >= C) return;
  
  const float bias_val = bias[c];
  
  float4 x_vals = {0.0f, 0.0f, 0.0f, 0.0f};
  float4 noise_vals = {0.0f, 0.0f, 0.0f, 0.0f};
  
  if (base_hw + 3 < total_hw) {
    const size_t base_idx = (size_t)c * H * W + base_hw;
    x_vals = *reinterpret_cast<const float4*>(&x[base_idx]);
    noise_vals = *reinterpret_cast<const float4*>(&noise[base_hw]);
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int hw_idx = base_hw + i;
      if (hw_idx < total_hw) {
        const size_t idx = (size_t)c * H * W + hw_idx;
        reinterpret_cast<float*>(&x_vals)[i] = x[idx];
        reinterpret_cast<float*>(&noise_vals)[i] = noise[hw_idx];
      }
    }
  }
  
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int hw_idx = base_hw + i;
    if (hw_idx < total_hw) {
      float v = reinterpret_cast<float*>(&x_vals)[i] + 
                reinterpret_cast<float*>(&noise_vals)[i] + bias_val;
      if (v < 0.f) v *= neg_slope;
      reinterpret_cast<float*>(&x_vals)[i] = v * gain;
    }
  }
  
  if (base_hw + 3 < total_hw) {
    const size_t base_idx = (size_t)c * H * W + base_hw;
    *reinterpret_cast<float4*>(&x[base_idx]) = x_vals;
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int hw_idx = base_hw + i;
      if (hw_idx < total_hw) {
        const size_t idx = (size_t)c * H * W + hw_idx;
        x[idx] = reinterpret_cast<float*>(&x_vals)[i];
      }
    }
  }
}

static inline void postOperationsStyledConv(Tensor *out, Tensor *noise,
                                            Tensor *bias) {
  
  const int C = (int)out->shape[1];
  const int H = (int)out->shape[2];
  const int W = (int)out->shape[3];

  const float negative_slope = 0.2f;
  const float gain = sqrtf(2.0f);

  const int HW = H * W;
  const int threads_per_hw = (HW + 3) / 4;

  dim3 block(256, 1, 1);
  dim3 grid((threads_per_hw + block.x - 1) / block.x, C, 1);
  k_postops_styledconv<<<grid, block>>>(
      out->buf, noise->buf, bias->buf, C, H, W, negative_slope, gain);
  CHECK_CUDA(cudaGetLastError());
  
}

/*
 * PixelNorm
 * @param [in & out] inout: [N, C]
 * Normalizes the input tensor along dim=1.
 * Equivalent to: input * torch.rsqrt(torch.mean(input ** 2, dim=1,
 * keepdim=True) + 1e-8)
 */
__global__ void k_pixelnorm_add(const float *__restrict__ x, size_t C,
                                float *sumsq) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < C) {
    float t = x[i];
    float v = t * t;
    atomicAdd(sumsq, v);
  }
}

__global__ void k_pixelnorm_scale(float *__restrict__ x, size_t C,
                                  float factor) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < C) x[i] *= factor;
}

void PixelNorm(Tensor *inout) {
  
  size_t C = inout->shape[1];

  float *d_sum = nullptr;
  CHECK_CUDA(cudaMalloc((void **)&d_sum, sizeof(float)));
  CHECK_CUDA(cudaMemset(d_sum, 0, sizeof(float)));

  int threads = 256;
  int blocks = CEIL((int)C, threads);
  k_pixelnorm_add<<<blocks, threads>>>(inout->buf, C, d_sum);
  CHECK_CUDA(cudaGetLastError());

  float h_sum = 0.f;
  CHECK_CUDA(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_sum));

  float mean_squares = h_sum / (float)C;
  float norm_factor = rsqrtf(mean_squares + 1e-8f);

  k_pixelnorm_scale<<<blocks, threads>>>(inout->buf, C, norm_factor);
  CHECK_CUDA(cudaGetLastError());
  
}

/*
 * Upsample and Pad
 * input shape = (N, C, H, W)
 * output shape = (N, C, OH, OW)
 *   where OH = H * up + pad0 + pad1,
 *         OW = W * up + pad0 + pad1
 */

__global__ void k_upsample_pad(const float *__restrict__ in,
                                         float *__restrict__ out, int C, int H,
                                         int W, int OH, int OW, int up,
                                         int pad0) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_input_elements = C * H * W;

  const int base_idx = tid * 4;

  if (base_idx >= total_input_elements) return;

  float4 input_vals = {0.0f, 0.0f, 0.0f, 0.0f};
  if (base_idx + 3 < total_input_elements) {
    input_vals = *reinterpret_cast<const float4 *>(&in[base_idx]);
  } else {
    for (int i = 0; i < 4 && (base_idx + i) < total_input_elements; ++i) {
      reinterpret_cast<float *>(&input_vals)[i] = in[base_idx + i];
    }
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

    out[out_idx] = reinterpret_cast<float *>(&input_vals)[i];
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
  dim3 grid((threads_needed + block.x - 1) / block.x);

  k_upsample_pad<<<grid, block>>>(input->buf, output->buf, C, H, W,
                                            OH, OW, up, pad0);
  CHECK_CUDA(cudaGetLastError());
  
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
float *gpu_memory_pool_input;
float *gpu_memory_pool_output;

bool memory_pool_ready = false;

void setupMemoryPool() {
  if (memory_pool_ready) {
    return;
  }
  CHECK_CUDA(cudaMalloc(&gpu_memory_pool_input, 1212715008 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&gpu_memory_pool_output, 75497472 * sizeof(float)));
  memory_pool_ready = true;
}
__global__ void k_matmul_tc(const float *__restrict__ A,
                            const float *__restrict__ B, float *__restrict__ C,
                            int M, int N, int K) {
  __shared__ half sh_A[ASYNC_PIPELINE_STAGES][MATRIX_TILE_M * SHARED_MEM_STRIDE_A];
  __shared__ half sh_B[ASYNC_PIPELINE_STAGES][MATRIX_TILE_N * SHARED_MEM_STRIDE_B];

  const int block_row = blockIdx.y;
  const int block_col = blockIdx.x;
  const int warp_id = threadIdx.x / warpSize;
  const int warp_m = warp_id / WARP_COUNT_N;
  const int warp_n = warp_id % WARP_COUNT_N;

  wmma::fragment<wmma::accumulator, TENSOR_CORE_M, TENSOR_CORE_N, TENSOR_CORE_K, float>
      acc_frag[FRAGMENTS_PER_WARP_M][FRAGMENTS_PER_WARP_N];
#pragma unroll
  for (int i = 0; i < FRAGMENTS_PER_WARP_M; ++i)
#pragma unroll
    for (int j = 0; j < FRAGMENTS_PER_WARP_N; ++j)
      wmma::fill_fragment(acc_frag[i][j], 0.0f);

  wmma::fragment<wmma::matrix_a, TENSOR_CORE_M, TENSOR_CORE_N, TENSOR_CORE_K, half, wmma::row_major>
      a_frag;
  wmma::fragment<wmma::matrix_b, TENSOR_CORE_M, TENSOR_CORE_N, TENSOR_CORE_K, half, wmma::col_major>
      b_frag;

  auto pipe = cuda::make_pipeline();
  const int num_k_tiles = (K + MATRIX_TILE_K - 1) / MATRIX_TILE_K;

  for (int stage = 0;
       stage < (num_k_tiles < ASYNC_PIPELINE_STAGES ? num_k_tiles : ASYNC_PIPELINE_STAGES);
       ++stage) {
    pipe.producer_acquire();
    const int k_tile_offset = stage * MATRIX_TILE_K;

    const int num_vec_A = (MATRIX_TILE_M * MATRIX_TILE_K) / VECTORIZED_LOAD_SIZE;
    for (int i = threadIdx.x; i < num_vec_A; i += CUDA_THREADS_PER_BLOCK) {
      const int elem = i * VECTORIZED_LOAD_SIZE;
      const int row = elem / MATRIX_TILE_K;
      const int col = elem % MATRIX_TILE_K;
      const int gr = block_row * MATRIX_TILE_M + row;
      const int gc = k_tile_offset + col;

      float tmp[VECTORIZED_LOAD_SIZE] = {0, 0, 0, 0};
      if (gr < M && gc < K) {
        if (gc + VECTORIZED_LOAD_SIZE <= K) {
          *reinterpret_cast<float4 *>(tmp) =
              *reinterpret_cast<const float4 *>(&A[gr * K + gc]);
        } else {
#pragma unroll
          for (int j = 0; j < VECTORIZED_LOAD_SIZE; ++j)
            if (gc + j < K) tmp[j] = A[gr * K + gc + j];
        }
      }
      half *dst = &sh_A[stage][row * SHARED_MEM_STRIDE_A + col];
      dst[0] = __float2half(tmp[0]);
      dst[1] = __float2half(tmp[1]);
      dst[2] = __float2half(tmp[2]);
      dst[3] = __float2half(tmp[3]);
    }

    for (int i = threadIdx.x; i < MATRIX_TILE_K * MATRIX_TILE_N;
         i += CUDA_THREADS_PER_BLOCK) {
      const int sr = i / MATRIX_TILE_N;
      const int sc = i % MATRIX_TILE_N;
      const int gr = k_tile_offset + sr;
      const int gc = block_col * MATRIX_TILE_N + sc;
      sh_B[stage][sc * SHARED_MEM_STRIDE_B + sr] = (gr < K && gc < N)
                                                  ? __float2half(B[gr * N + gc])
                                                  : __float2half(0.0f);
    }
    pipe.producer_commit();
  }
  __syncthreads();

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int stage = kt % ASYNC_PIPELINE_STAGES;
    pipe.consumer_wait();
    __syncthreads();

#pragma unroll
    for (int kfrag = 0; kfrag < MATRIX_TILE_K; kfrag += TENSOR_CORE_K) {
#pragma unroll
      for (int fm = 0; fm < FRAGMENTS_PER_WARP_M; ++fm) {
#pragma unroll
        for (int fn = 0; fn < FRAGMENTS_PER_WARP_N; ++fn) {
          const int a_row = (warp_m * FRAGMENTS_PER_WARP_M + fm) * TENSOR_CORE_M;
          const int b_row = (warp_n * FRAGMENTS_PER_WARP_N + fn) * TENSOR_CORE_N;
          const half *ap = &sh_A[stage][a_row * SHARED_MEM_STRIDE_A + kfrag];
          const half *bp = &sh_B[stage][b_row * SHARED_MEM_STRIDE_B + kfrag];
          wmma::load_matrix_sync(a_frag, ap, SHARED_MEM_STRIDE_A);
          wmma::load_matrix_sync(b_frag, bp, SHARED_MEM_STRIDE_B);
          wmma::mma_sync(acc_frag[fm][fn], a_frag, b_frag, acc_frag[fm][fn]);
        }
      }
    }
    __syncthreads();
    pipe.consumer_release();

    const int next = kt + ASYNC_PIPELINE_STAGES;
    if (next < num_k_tiles) {
      const int load_stage = next % ASYNC_PIPELINE_STAGES;
      const int k_tile_offset = next * MATRIX_TILE_K;
      pipe.producer_acquire();

      const int num_vec_A = (MATRIX_TILE_M * MATRIX_TILE_K) / VECTORIZED_LOAD_SIZE;
      for (int i = threadIdx.x; i < num_vec_A; i += CUDA_THREADS_PER_BLOCK) {
        const int elem = i * VECTORIZED_LOAD_SIZE;
        const int row = elem / MATRIX_TILE_K;
        const int col = elem % MATRIX_TILE_K;
        const int gr = block_row * MATRIX_TILE_M + row;
        const int gc = k_tile_offset + col;

        float tmp[VECTORIZED_LOAD_SIZE] = {0, 0, 0, 0};
        if (gr < M && gc < K) {
          if (gc + VECTORIZED_LOAD_SIZE <= K) {
            *reinterpret_cast<float4 *>(tmp) =
                *reinterpret_cast<const float4 *>(&A[gr * K + gc]);
          } else {
#pragma unroll
            for (int j = 0; j < VECTORIZED_LOAD_SIZE; ++j)
              if (gc + j < K) tmp[j] = A[gr * K + gc + j];
          }
        }
        half *dst = &sh_A[load_stage][row * SHARED_MEM_STRIDE_A + col];
        dst[0] = __float2half(tmp[0]);
        dst[1] = __float2half(tmp[1]);
        dst[2] = __float2half(tmp[2]);
        dst[3] = __float2half(tmp[3]);
      }

      for (int i = threadIdx.x; i < MATRIX_TILE_K * MATRIX_TILE_N;
           i += CUDA_THREADS_PER_BLOCK) {
        const int sr = i / MATRIX_TILE_N;
        const int sc = i % MATRIX_TILE_N;
        const int gr = k_tile_offset + sr;
        const int gc = block_col * MATRIX_TILE_N + sc;
        sh_B[load_stage][sc * SHARED_MEM_STRIDE_B + sr] =
            (gr < K && gc < N) ? __float2half(B[gr * N + gc])
                               : __float2half(0.0f);
      }
      pipe.producer_commit();
    }
  }

#pragma unroll
  for (int fm = 0; fm < FRAGMENTS_PER_WARP_M; ++fm) {
#pragma unroll
    for (int fn = 0; fn < FRAGMENTS_PER_WARP_N; ++fn) {
      const int orow =
          block_row * MATRIX_TILE_M + (warp_m * FRAGMENTS_PER_WARP_M + fm) * TENSOR_CORE_M;
      const int ocol =
          block_col * MATRIX_TILE_N + (warp_n * FRAGMENTS_PER_WARP_N + fn) * TENSOR_CORE_N;
      if (orow < M && ocol < N)
        wmma::store_matrix_sync(C + orow * N + ocol, acc_frag[fm][fn], N,
                                wmma::mem_row_major);
    }
  }
}

void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
  
  dim3 grid((N + MATRIX_TILE_N - 1) / MATRIX_TILE_N,
            (M + MATRIX_TILE_M - 1) / MATRIX_TILE_M);
  dim3 block(256);
  k_matmul_tc<<<grid, block>>>(A, B, C, M, N, K);
  
}

__global__ void k_conv2d(float *input, float *weight, float *bias,
                         float *output, int N, int C, int H, int W, int K,
                         int R, int S, int OH, int OW, int stride, int pad,
                         int dilation, bool has_bias) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_outputs = N * K * OH * OW;
  if (idx >= total_outputs) return;

  int ow = idx % OW;
  int oh = (idx / OW) % OH;
  int k = (idx / (OW * OH)) % K;
  int n = idx / (OW * OH * K);

  float result = has_bias ? bias[k] : 0.0f;

#pragma unroll
  for (int c = 0; c < C; c++) {
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
      for (int s = 0; s < S; s++) {
        int h = oh * stride - pad + r * dilation;
        int w = ow * stride - pad + s * dilation;
        if (h >= 0 && h < H && w >= 0 && w < W) {
          int input_idx = ((n * C + c) * H + h) * W + w;
          int weight_idx = ((k * C + c) * R + r) * S + s;
          result = __fmaf_rn(input[input_idx], weight[weight_idx], result);
        }
      }
    }
  }

  output[idx] = result;
}

template <int R, int S, int KMAX>
__global__ void k_conv2d_smallK_tiled(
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

          if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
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

template <int KMAX>
__global__ void k_conv2d_1x1_smallK(const float *__restrict__ input,
                                    const float *__restrict__ weight,
                                    const float *__restrict__ bias,
                                    float *__restrict__ output, int N, int C,
                                    int H, int W, int K) {
  const int n = blockIdx.z;
  const int oh = blockIdx.y * blockDim.y + threadIdx.y;
  const int ow = blockIdx.x * blockDim.x + threadIdx.x;
  if (oh >= H || ow >= W) return;

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;

  int c = 0;
  for (; c + 4 <= C; c += 4) {
    size_t base_in = (((size_t)n * C) + c) * H * W + (size_t)oh * W + ow;
    float x0 = input[base_in + 0 * (size_t)H * W];
    float x1 = input[base_in + 1 * (size_t)H * W];
    float x2 = input[base_in + 2 * (size_t)H * W];
    float x3 = input[base_in + 3 * (size_t)H * W];

    const int wbase = c;
    const int wstride_k = C;
    if (K > 0) {
      float w00 = weight[0 * wstride_k + wbase + 0];
      float w01 = weight[0 * wstride_k + wbase + 1];
      float w02 = weight[0 * wstride_k + wbase + 2];
      float w03 = weight[0 * wstride_k + wbase + 3];
      acc0 = fmaf(x0, w00, acc0);
      acc0 = fmaf(x1, w01, acc0);
      acc0 = fmaf(x2, w02, acc0);
      acc0 = fmaf(x3, w03, acc0);
    }
    if (K > 1) {
      float w10 = weight[1 * wstride_k + wbase + 0];
      float w11 = weight[1 * wstride_k + wbase + 1];
      float w12 = weight[1 * wstride_k + wbase + 2];
      float w13 = weight[1 * wstride_k + wbase + 3];
      acc1 = fmaf(x0, w10, acc1);
      acc1 = fmaf(x1, w11, acc1);
      acc1 = fmaf(x2, w12, acc1);
      acc1 = fmaf(x3, w13, acc1);
    }
    if (K > 2) {
      float w20 = weight[2 * wstride_k + wbase + 0];
      float w21 = weight[2 * wstride_k + wbase + 1];
      float w22 = weight[2 * wstride_k + wbase + 2];
      float w23 = weight[2 * wstride_k + wbase + 3];
      acc2 = fmaf(x0, w20, acc2);
      acc2 = fmaf(x1, w21, acc2);
      acc2 = fmaf(x2, w22, acc2);
      acc2 = fmaf(x3, w23, acc2);
    }
  }
  for (; c < C; ++c) {
    size_t in_idx = (((size_t)n * C) + c) * H * W + (size_t)oh * W + ow;
    float x = input[in_idx];
    const int wbase = c;
    if (K > 0) acc0 = fmaf(x, weight[0 * C + wbase], acc0);
    if (K > 1) acc1 = fmaf(x, weight[1 * C + wbase], acc1);
    if (K > 2) acc2 = fmaf(x, weight[2 * C + wbase], acc2);
  }

  if (K > 0) {
    float v = acc0 + (bias ? bias[0] : 0.f);
    size_t out0 = (((size_t)n * K + 0) * H + oh) * W + ow;
    output[out0] = v;
  }
  if (K > 1) {
    float v = acc1 + (bias ? bias[1] : 0.f);
    size_t out1 = (((size_t)n * K + 1) * H + oh) * W + ow;
    output[out1] = v;
  }
  if (K > 2) {
    float v = acc2 + (bias ? bias[2] : 0.f);
    size_t out2 = (((size_t)n * K + 2) * H + oh) * W + ow;
    output[out2] = v;
  }
}

__global__ void k_im2col(const float *__restrict__ input,
                              half *__restrict__ out_h, int N, int C, int H,
                              int W, int OH, int OW, int R, int S, int stride,
                              int pad, int dilation, int Mp, int Kp, int OHxOW,
                              int RxS) {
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
__global__ void k_matmul_tc_hh(const half *__restrict__ A,
                               const half *__restrict__ B,
                               float *__restrict__ C, int M, int N, int K) {
  __shared__ half sh_A[ASYNC_PIPELINE_STAGES][MATRIX_TILE_M * SHARED_MEM_STRIDE_A];
  __shared__ half sh_B[ASYNC_PIPELINE_STAGES][MATRIX_TILE_N * SHARED_MEM_STRIDE_B];

  const int block_row = blockIdx.y;
  const int block_col = blockIdx.x;
  const int warp_id = threadIdx.x / warpSize;
  const int warp_m = warp_id / WARP_COUNT_N;
  const int warp_n = warp_id % WARP_COUNT_N;

  using fragA = wmma::fragment<wmma::matrix_a, TENSOR_CORE_M, TENSOR_CORE_N, TENSOR_CORE_K, half,
                               wmma::row_major>;
  using fragB = wmma::fragment<wmma::matrix_b, TENSOR_CORE_M, TENSOR_CORE_N, TENSOR_CORE_K, half,
                               wmma::col_major>;
  using fragC =
      wmma::fragment<wmma::accumulator, TENSOR_CORE_M, TENSOR_CORE_N, TENSOR_CORE_K, float>;

  fragC acc[FRAGMENTS_PER_WARP_M][FRAGMENTS_PER_WARP_N];
#pragma unroll
  for (int i = 0; i < FRAGMENTS_PER_WARP_M; i++)
#pragma unroll
    for (int j = 0; j < FRAGMENTS_PER_WARP_N; j++)
      wmma::fill_fragment(acc[i][j], 0.0f);

  fragA a_frag;
  fragB b_frag;

  auto pipe = cuda::make_pipeline();
  const int num_k_tiles = (K + MATRIX_TILE_K - 1) / MATRIX_TILE_K;

  for (int stage = 0;
       stage < (num_k_tiles < ASYNC_PIPELINE_STAGES ? num_k_tiles : ASYNC_PIPELINE_STAGES);
       ++stage) {
    pipe.producer_acquire();
    const int k_off = stage * MATRIX_TILE_K;

    const int num_vec_A = (MATRIX_TILE_M * MATRIX_TILE_K) / 4;  // Half4
    for (int i = threadIdx.x; i < num_vec_A; i += CUDA_THREADS_PER_BLOCK) {
      const int elem = i * 4;
      const int row = elem / MATRIX_TILE_K;
      const int col = elem % MATRIX_TILE_K;
      const int gr = block_row * MATRIX_TILE_M + row;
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
      *reinterpret_cast<Half4 *>(&sh_A[stage][row * SHARED_MEM_STRIDE_A + col]) = v;
    }

    const int num_vec_B =
        (MATRIX_TILE_K * MATRIX_TILE_N);  // scalar, coalesced enough
    for (int i = threadIdx.x; i < num_vec_B; i += CUDA_THREADS_PER_BLOCK) {
      const int sr = i / MATRIX_TILE_N;
      const int sc = i % MATRIX_TILE_N;
      const int gr = k_off + sr;
      const int gc = block_col * MATRIX_TILE_N + sc;
      sh_B[stage][sc * SHARED_MEM_STRIDE_B + sr] =
          (gr < K && gc < N) ? B[gr * N + gc] : __float2half(0.f);
    }

    pipe.producer_commit();
  }
  __syncthreads();

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int stage = kt % ASYNC_PIPELINE_STAGES;
    pipe.consumer_wait();
    __syncthreads();

#pragma unroll
    for (int kfrag = 0; kfrag < MATRIX_TILE_K; kfrag += TENSOR_CORE_K) {
#pragma unroll
      for (int fm = 0; fm < FRAGMENTS_PER_WARP_M; ++fm) {
#pragma unroll
        for (int fn = 0; fn < FRAGMENTS_PER_WARP_N; ++fn) {
          const int a_row = (warp_m * FRAGMENTS_PER_WARP_M + fm) * TENSOR_CORE_M;
          const int b_row = (warp_n * FRAGMENTS_PER_WARP_N + fn) * TENSOR_CORE_N;
          const half *ap = &sh_A[stage][a_row * SHARED_MEM_STRIDE_A + kfrag];
          const half *bp = &sh_B[stage][b_row * SHARED_MEM_STRIDE_B + kfrag];
          wmma::load_matrix_sync(a_frag, ap, SHARED_MEM_STRIDE_A);
          wmma::load_matrix_sync(b_frag, bp, SHARED_MEM_STRIDE_B);
          wmma::mma_sync(acc[fm][fn], a_frag, b_frag, acc[fm][fn]);
        }
      }
    }
    __syncthreads();
    pipe.consumer_release();

    const int next = kt + ASYNC_PIPELINE_STAGES;
    if (next < num_k_tiles) {
      const int load_stage = next % ASYNC_PIPELINE_STAGES;
      const int k_off = next * MATRIX_TILE_K;
      pipe.producer_acquire();

      const int num_vec_A = (MATRIX_TILE_M * MATRIX_TILE_K) / 4;
      for (int i = threadIdx.x; i < num_vec_A; i += CUDA_THREADS_PER_BLOCK) {
        const int elem = i * 4;
        const int row = elem / MATRIX_TILE_K;
        const int col = elem % MATRIX_TILE_K;
        const int gr = block_row * MATRIX_TILE_M + row;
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
            &sh_A[load_stage][row * SHARED_MEM_STRIDE_A + col]) = v;
      }

      const int num_vec_B = (MATRIX_TILE_K * MATRIX_TILE_N);
      for (int i = threadIdx.x; i < num_vec_B; i += CUDA_THREADS_PER_BLOCK) {
        const int sr = i / MATRIX_TILE_N;
        const int sc = i % MATRIX_TILE_N;
        const int gr = k_off + sr;
        const int gc = block_col * MATRIX_TILE_N + sc;
        sh_B[load_stage][sc * SHARED_MEM_STRIDE_B + sr] =
            (gr < K && gc < N) ? B[gr * N + gc] : __float2half(0.f);
      }

      pipe.producer_commit();
    }
  }

#pragma unroll
  for (int fm = 0; fm < FRAGMENTS_PER_WARP_M; ++fm)
#pragma unroll
    for (int fn = 0; fn < FRAGMENTS_PER_WARP_N; ++fn) {
      const int orow =
          block_row * MATRIX_TILE_M + (warp_m * FRAGMENTS_PER_WARP_M + fm) * TENSOR_CORE_M;
      const int ocol =
          block_col * MATRIX_TILE_N + (warp_n * FRAGMENTS_PER_WARP_N + fn) * TENSOR_CORE_N;
      if (orow < M && ocol < N) {
        wmma::store_matrix_sync(C + orow * N + ocol, acc[fm][fn], N,
                                wmma::mem_row_major);
      }
    }
}

static inline void matmul_fp16AB_acc32C(const half *A_h, const half *B_h,
                                        float *C, int M, int N, int K) {
  dim3 grid((N + MATRIX_TILE_N - 1) / MATRIX_TILE_N,
            (M + MATRIX_TILE_M - 1) / MATRIX_TILE_M);
  dim3 block(256);
  k_matmul_tc_hh<<<grid, block>>>(A_h, B_h, C, M, N, K);
  CHECK_CUDA(cudaGetLastError());
}
__global__ void k_f2h(const float *__restrict__ x, half *__restrict__ y,
                      size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half(x[i]);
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
      k_conv2d_1x1_smallK<3><<<grid, block>>>(input->buf, weight->buf,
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
      k_conv2d_smallK_tiled<3, 3, 3><<<grid, block, smem_bytes>>>(
          input->buf, weight->buf, has_bias ? bias->buf : nullptr, output->buf,
          N, C, H, W, K, OH, OW, stride, pad, dilation);
    } else if (R == 4 && S == 4) {
      k_conv2d_smallK_tiled<4, 4, 3><<<grid, block, smem_bytes>>>(
          input->buf, weight->buf, has_bias ? bias->buf : nullptr, output->buf,
          N, C, H, W, K, OH, OW, stride, pad, dilation);
    }
    CHECK_CUDA(cudaGetLastError());
    
    return;
  }

  const int Mp = N * OH * OW;
  const int Np = K;
  const int Kp = C * R * S;

  allocateHalfBuffers((size_t)Mp * (size_t)Kp, (size_t)Np * (size_t)Kp);

  {
    const int total_items = Mp * Kp;
    const int vec_items = (total_items + 3) / 4;
    dim3 grid((vec_items + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE);
    dim3 block(DEFAULT_BLOCK_SIZE);
    k_im2col<<<grid, block>>>(input->buf, half_precision_input_cache, N, C, H, W, OH, OW,
                                   R, S, stride, pad, dilation, Mp, Kp, OH * OW,
                                   R * S);
    CHECK_CUDA(cudaGetLastError());
  }

  {
    const size_t n = (size_t)Np * (size_t)Kp;
    dim3 grid((int)CEIL((int)n, DEFAULT_BLOCK_SIZE));
    dim3 block(DEFAULT_BLOCK_SIZE);
    k_f2h<<<grid, block>>>(weight->buf, half_precision_weight_cache, n);
    CHECK_CUDA(cudaGetLastError());
  }

  matmul_fp16AB_acc32C(half_precision_weight_cache, half_precision_input_cache, output->buf, Np, Mp, Kp);
  CHECK_CUDA(cudaGetLastError());

  
}

/*
 * Transposed convolution
 * input shape = (N, C, H, W)
 * weight shape = (C, K, R, S)
 * output shape = (N, K, OH, OW)
 *   where OH = (H - 1) * stride - 2 * pad + R
 *         OW = (W - 1) * stride - 2 * pad + S
 */

__global__ void k_init_output(float *output, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    output[idx] = 0.0f;
  }
}

__global__ void k_reshape_input(const float *input, float *input_buf, int N,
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
      if (elem_idx < total_elements) {
        input_buf[elem_idx] = reinterpret_cast<float *>(&vals)[i];
      }
    }
  }
}

__global__ void k_col2im(const float *output_buf, float *output, int N, int C,
                         int H, int W, int K, int OH, int OW, int R, int S,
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

  setupMemoryPool();

  dim3 input_block(DEFAULT_BLOCK_SIZE);
  dim3 input_grid((N * H * W * C + input_block.x - 1) / input_block.x);

  k_reshape_input<<<input_grid, input_block>>>(input->buf, gpu_memory_pool_input, N, C, H,
                                               W);

  matmul(gpu_memory_pool_input, weight->buf, gpu_memory_pool_output, Mp, Np, Kp);

  dim3 init_block(DEFAULT_BLOCK_SIZE);
  dim3 init_grid((N * K * OH * OW + init_block.x - 1) / init_block.x);

  k_init_output<<<init_grid, init_block>>>(output->buf, N * K * OH * OW);

  dim3 col2im_block(DEFAULT_BLOCK_SIZE);
  dim3 col2im_grid((N * H * W * K * R * S + col2im_block.x - 1) /
                   col2im_block.x);

  k_col2im<<<col2im_grid, col2im_block>>>(gpu_memory_pool_output, output->buf, N, C, H, W,
                                          K, OH, OW, R, S, stride, pad);
  
}

/* Transpose
 * input shape = (N, C, H, W)
 * output shape = (C, N, H, W)
 * Transposes the first two dimensions of the input tensor.
 */

__global__ void k_transpose(const float *__restrict__ x,
                                      float *__restrict__ y, int N, int C,
                                      int H, int W) {
  const int HW = H * W;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_elements = N * C * HW;

  const int base_idx = tid * 4;

  if (base_idx >= total_elements) return;

  float4 input_vals = {0.0f, 0.0f, 0.0f, 0.0f};
  if (base_idx + 3 < total_elements) {
    input_vals = *reinterpret_cast<const float4 *>(&x[base_idx]);
  } else {
    for (int i = 0; i < 4 && (base_idx + i) < total_elements; ++i) {
      reinterpret_cast<float *>(&input_vals)[i] = x[base_idx + i];
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = base_idx + i;
    if (idx >= total_elements) break;

    const int hw = idx % HW;
    const int c = (idx / HW) % C;
    const int n = idx / (C * HW);

    const size_t out_idx = ((size_t)c * N + n) * HW + hw;
    y[out_idx] = reinterpret_cast<float *>(&input_vals)[i];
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
  dim3 grid((threads_needed + block.x - 1) / block.x);

  k_transpose<<<grid, block>>>(input->buf, output->buf, N, C, H, W);
  CHECK_CUDA(cudaGetLastError());
  
}

/* Linear
 * @param [in1]  in: [M, K]
 * @param [in2]   w: [N, K]
 * @param [in3]   b: [N]
 * @param [out] out: [M, N]
 */
__global__ void k_linear(const float *__restrict__ A,
                         const float *__restrict__ Wt,
                         const float *__restrict__ b, float *__restrict__ O,
                         int M, int N, int K, float scale, float lr_mul) {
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

  for (; k < K; ++k) {
    acc = fmaf(A_row[k], W_row[k], acc);
  }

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
  k_linear<<<grid, block>>>(in->buf, w->buf, b->buf, out->buf, M, N, K, scale,
                            lr_mul);
  CHECK_CUDA(cudaGetLastError());
  
}

/* LeakyReLU
 * @param [in & out] inout: [N]
 * 'N' is the number of elements in the tensor.
 */
__global__ void k_lrelu(float *__restrict__ x, size_t N, float neg_slope,
                        float scale) {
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
  k_lrelu<<<blocks, threads>>>(inout->buf, N, 0.2f, sqrtf(2.0f));
  CHECK_CUDA(cudaGetLastError());
  
}

/* Add noise to the input tensor
 * @param [in & out] inout: [N, C, H, W]
 * @param [in] noise: [H, W]
 * Adds noise to the input tensor in-place.
 */
__global__ void k_add_noise(float *__restrict__ x,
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
  k_add_noise<<<grid, block>>>(inout->buf, noise->buf, C, H, W);
  CHECK_CUDA(cudaGetLastError());
  
}

/* Add bias to the input tensor
 * @param [in & out] inout: [N, C, H, W]
 * @param [in] bias: [C]
 * Adds bias to the input tensor in-place.
 */
__global__ void k_add_bias(float *__restrict__ x, const float *__restrict__ b,
                           int C, int H, int W) {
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
  k_add_bias<<<grid, block>>>(inout->buf, bias->buf, C, H, W);
  CHECK_CUDA(cudaGetLastError());
  
}

/*
 * Element-wise addition of two tensors
 * @param [in & out] inout: [N, C, H, W]
 * @param [in] addend: [N, C, H, W]
 * Adds the elements of addend to inout in-place.
 */
__global__ void k_elem_add(float *__restrict__ a, const float *__restrict__ b,
                           size_t N) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) a[i] += b[i];
}

void elemAdd(Tensor *inout, Tensor *addend) {
  
  size_t N = inout->num_elem();
  int threads = 256;
  int blocks = CEIL((int)N, threads);
  k_elem_add<<<blocks, threads>>>(inout->buf, addend->buf, N);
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

__global__ void modulateWeightKernel(float *conv_weight, float *style,
                                     float *weight_out, size_t out_C,
                                     size_t in_C, size_t kernel_size,
                                     float scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = out_C * in_C * kernel_size * kernel_size;

  if (idx >= total_elements) return;

  int ic = (idx / (kernel_size * kernel_size)) % in_C;

  weight_out[idx] = conv_weight[idx] * style[ic] * scale;
}

__global__ void k_demodulate_weight(float *weight, float *demod, size_t out_C,
                                    size_t in_C, size_t kernel_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = out_C * in_C * kernel_size * kernel_size;

  if (idx >= total_elements) return;

  int oc = idx / (in_C * kernel_size * kernel_size);
  weight[idx] *= demod[oc];
}

__global__ void k_compute_demod(float *weight, float *demod, size_t out_C,
                                size_t in_C, size_t kernel_size) {
  int oc = blockIdx.x;

  __shared__ float s_sum[DEFAULT_BLOCK_SIZE];

  int tid = threadIdx.x;
  s_sum[tid] = 0.0f;

  size_t num_elements = in_C * kernel_size * kernel_size;

  float *w_oc = weight + oc * num_elements;

  for (size_t i = tid; i < num_elements; i += DEFAULT_BLOCK_SIZE) {
    float val = w_oc[i];
    s_sum[tid] += val * val;
  }
  __syncthreads();

  for (int s = DEFAULT_BLOCK_SIZE / 2; s > 0; s >>= 1) {
    if (tid < s) {
      s_sum[tid] += s_sum[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    demod[oc] = __frsqrt_rn(s_sum[0] + 1e-8f);
  }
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
  dim3 block(DEFAULT_BLOCK_SIZE);
  dim3 grid((total_weight_elements + block.x - 1) / block.x);

  modulateWeightKernel<<<grid, block>>>(conv_weight->buf, style_a->buf,
                                        weight_a->buf, out_C, in_C, kernel_size,
                                        scale);

  if (demodulate) {
    dim3 demod_grid(out_C);
    k_compute_demod<<<demod_grid, block>>>(weight_a->buf, demod_a->buf, out_C,
                                           in_C, kernel_size);

    k_demodulate_weight<<<grid, block>>>(weight_a->buf, demod_a->buf, out_C,
                                         in_C, kernel_size);
  }

  if (upsample) {
    transpose(weight_a, transpose_a);
    ConvTranspose2d(input, transpose_a, conv_a, 2, 0);
    upfir2d(conv_a, kernel, output, upsample_a, conv2_a, up, 1, 1);
  } else {
    Conv2d(input, weight_a, nullptr, output, 1, padding, 1, false);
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
