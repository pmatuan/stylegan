#include <cstdio>
#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <cstddef>
#include "layer.h"
#include "model.h"

#define CHECK_CUDA(call)                                                 \
  do {                                                                   \
    cudaError_t status_ = call;                                          \
    if (status_ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error (%s:%d): %s:%s\n", __FILE__, __LINE__, \
              cudaGetErrorName(status_), cudaGetErrorString(status_));   \
      exit(EXIT_FAILURE);                                                \
    }                                                                    \
  } while (0)

/* [Model Parameters]
 * _w: Weight parameter
 * _b: Bias parameter
 */
// Multi-layer perceptron (MLP) parameters
Parameter *mlp0_w, *mlp0_b;
Parameter *mlp1_w, *mlp1_b;
Parameter *mlp2_w, *mlp2_b;
Parameter *mlp3_w, *mlp3_b;
Parameter *mlp4_w, *mlp4_b;
Parameter *mlp5_w, *mlp5_b;
Parameter *mlp6_w, *mlp6_b;
Parameter *mlp7_w, *mlp7_b;
Parameter *constant_input;  // Constant input for the model
Parameter *kernel;  // Blur kernel

// conv1
Parameter *conv1_modulate_w, *conv1_modulate_b;
Parameter *conv1_w, *conv1_b;

// torgb1
Parameter *to_rgb_modulate_w, *to_rgb_modulate_b;
Parameter *to_rgb_w, *to_rgb_b;

// Parameters for 7 blocks
Parameter *block0_conv_up_modulate_w, *block0_conv_up_modulate_b, *block0_conv_up_w, *block0_conv_up_b;
Parameter *block0_conv_modulate_w, *block0_conv_modulate_b, *block0_conv_w, *block0_conv_b;
Parameter *block0_to_rgb_modulate_w, *block0_to_rgb_modulate_b, *block0_to_rgb_w, *block0_to_rgb_b;

Parameter *block1_conv_up_modulate_w, *block1_conv_up_modulate_b, *block1_conv_up_w, *block1_conv_up_b;
Parameter *block1_conv_modulate_w, *block1_conv_modulate_b, *block1_conv_w, *block1_conv_b;
Parameter *block1_to_rgb_modulate_w, *block1_to_rgb_modulate_b, *block1_to_rgb_w, *block1_to_rgb_b;

Parameter *block2_conv_up_modulate_w, *block2_conv_up_modulate_b, *block2_conv_up_w, *block2_conv_up_b;
Parameter *block2_conv_modulate_w, *block2_conv_modulate_b, *block2_conv_w, *block2_conv_b;
Parameter *block2_to_rgb_modulate_w, *block2_to_rgb_modulate_b, *block2_to_rgb_w, *block2_to_rgb_b;

Parameter *block3_conv_up_modulate_w, *block3_conv_up_modulate_b, *block3_conv_up_w, *block3_conv_up_b;
Parameter *block3_conv_modulate_w, *block3_conv_modulate_b, *block3_conv_w, *block3_conv_b;
Parameter *block3_to_rgb_modulate_w, *block3_to_rgb_modulate_b, *block3_to_rgb_w, *block3_to_rgb_b;

Parameter *block4_conv_up_modulate_w, *block4_conv_up_modulate_b, *block4_conv_up_w, *block4_conv_up_b;
Parameter *block4_conv_modulate_w, *block4_conv_modulate_b, *block4_conv_w, *block4_conv_b;
Parameter *block4_to_rgb_modulate_w, *block4_to_rgb_modulate_b, *block4_to_rgb_w, *block4_to_rgb_b;

Parameter *block5_conv_up_modulate_w, *block5_conv_up_modulate_b, *block5_conv_up_w, *block5_conv_up_b;
Parameter *block5_conv_modulate_w, *block5_conv_modulate_b, *block5_conv_w, *block5_conv_b;
Parameter *block5_to_rgb_modulate_w, *block5_to_rgb_modulate_b, *block5_to_rgb_w, *block5_to_rgb_b;

Parameter *block6_conv_up_modulate_w, *block6_conv_up_modulate_b, *block6_conv_up_w, *block6_conv_up_b;
Parameter *block6_conv_modulate_w, *block6_conv_modulate_b, *block6_conv_w, *block6_conv_b;
Parameter *block6_to_rgb_modulate_w, *block6_to_rgb_modulate_b, *block6_to_rgb_w, *block6_to_rgb_b;

// Noise parameters for each layer
Parameter *conv1_noise;
Parameter *block0_noise1, *block0_noise2;
Parameter *block1_noise1, *block1_noise2;
Parameter *block2_noise1, *block2_noise2;
Parameter *block3_noise1, *block3_noise2;
Parameter *block4_noise1, *block4_noise2;
Parameter *block5_noise1, *block5_noise2;
Parameter *block6_noise1, *block6_noise2;


void alloc_and_set_parameters(float *param, size_t param_size) {
  MPI_Comm local_comm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                      &local_comm);
  int local_rank = 0;
  MPI_Comm_rank(local_comm, &local_rank);
  MPI_Comm_free(&local_comm);

  int ngpu = 0;
  CHECK_CUDA(cudaGetDeviceCount(&ngpu));
  int dev = (ngpu > 0) ? (local_rank % ngpu) : 0;
  CHECK_CUDA(cudaSetDevice(dev));
  size_t pos = 0;

  mlp0_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp0_b = new Parameter({512}, param + pos); pos += 512;

  mlp1_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp1_b = new Parameter({512}, param + pos); pos += 512;

  mlp2_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp2_b = new Parameter({512}, param + pos); pos += 512;

  mlp3_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp3_b = new Parameter({512}, param + pos); pos += 512;

  mlp4_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp4_b = new Parameter({512}, param + pos); pos += 512;

  mlp5_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp5_b = new Parameter({512}, param + pos); pos += 512;

  mlp6_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp6_b = new Parameter({512}, param + pos); pos += 512;

  mlp7_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  mlp7_b = new Parameter({512}, param + pos); pos += 512;

  constant_input = new Parameter({1, 512, 4, 4}, param + pos); pos += 512 * 4 * 4;

  kernel = new Parameter({1, 1, 4, 4}, param + pos); pos += 4 * 4;

  conv1_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  conv1_modulate_b = new Parameter({512}, param + pos); pos += 512;
  conv1_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  conv1_b = new Parameter({512}, param + pos); pos += 512;

  to_rgb_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  to_rgb_modulate_b = new Parameter({512}, param + pos); pos += 512;
  to_rgb_w = new Parameter({3, 512, 1, 1}, param + pos); pos += 3 * 512 * 1 * 1;
  to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  block0_conv_up_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block0_conv_up_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block0_conv_up_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block0_conv_up_b = new Parameter({512}, param + pos); pos += 512;

  block0_conv_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block0_conv_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block0_conv_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block0_conv_b = new Parameter({512}, param + pos); pos += 512;

  block0_to_rgb_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block0_to_rgb_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block0_to_rgb_w = new Parameter({3, 512, 1, 1}, param + pos); pos += 3 * 512;
  block0_to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  block1_conv_up_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block1_conv_up_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block1_conv_up_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block1_conv_up_b = new Parameter({512}, param + pos); pos += 512;

  block1_conv_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block1_conv_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block1_conv_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block1_conv_b = new Parameter({512}, param + pos); pos += 512;

  block1_to_rgb_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block1_to_rgb_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block1_to_rgb_w = new Parameter({3, 512, 1, 1}, param + pos); pos += 3 * 512;
  block1_to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  block2_conv_up_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block2_conv_up_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block2_conv_up_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block2_conv_up_b = new Parameter({512}, param + pos); pos += 512;

  block2_conv_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block2_conv_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block2_conv_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block2_conv_b = new Parameter({512}, param + pos); pos += 512;

  block2_to_rgb_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block2_to_rgb_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block2_to_rgb_w = new Parameter({3, 512, 1, 1}, param + pos); pos += 3 * 512;
  block2_to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  block3_conv_up_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block3_conv_up_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block3_conv_up_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block3_conv_up_b = new Parameter({512}, param + pos); pos += 512;
  
  block3_conv_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block3_conv_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block3_conv_w = new Parameter({512, 512, 3, 3}, param + pos); pos += 512 * 512 * 3 * 3;
  block3_conv_b = new Parameter({512}, param + pos); pos += 512;

  block3_to_rgb_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block3_to_rgb_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block3_to_rgb_w = new Parameter({3, 512, 1, 1}, param + pos); pos += 3 * 512;
  block3_to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  block4_conv_up_modulate_w = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block4_conv_up_modulate_b = new Parameter({512}, param + pos); pos += 512;
  block4_conv_up_w = new Parameter({256, 512, 3, 3}, param + pos); pos += 256 * 512 * 3 * 3;
  block4_conv_up_b = new Parameter({256}, param + pos); pos += 256;

  block4_conv_modulate_w = new Parameter({256, 512}, param + pos); pos += 256 * 512;
  block4_conv_modulate_b = new Parameter({256}, param + pos); pos += 256;
  block4_conv_w = new Parameter({256, 256, 3, 3}, param + pos); pos += 256 * 256 * 3 * 3;
  block4_conv_b = new Parameter({256}, param + pos); pos += 256;

  block4_to_rgb_modulate_w = new Parameter({256, 512}, param + pos); pos += 256 * 512;
  block4_to_rgb_modulate_b = new Parameter({256}, param + pos); pos += 256;
  block4_to_rgb_w = new Parameter({3, 256, 1, 1}, param + pos); pos += 3 * 256;
  block4_to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  block5_conv_up_modulate_w = new Parameter({256, 512}, param + pos); pos += 256 * 512;
  block5_conv_up_modulate_b = new Parameter({256}, param + pos); pos += 256;
  block5_conv_up_w = new Parameter({128, 256, 3, 3}, param + pos); pos += 128 * 256 * 3 * 3;
  block5_conv_up_b = new Parameter({128}, param + pos); pos += 128;

  block5_conv_modulate_w = new Parameter({128, 512}, param + pos); pos += 128 * 512;
  block5_conv_modulate_b = new Parameter({128}, param + pos); pos += 128;
  block5_conv_w = new Parameter({128, 128, 3, 3}, param + pos); pos += 128 * 128 * 3 * 3;
  block5_conv_b = new Parameter({128}, param + pos); pos += 128;

  block5_to_rgb_modulate_w = new Parameter({128, 512}, param + pos); pos += 128 * 512;
  block5_to_rgb_modulate_b = new Parameter({128}, param + pos); pos += 128;
  block5_to_rgb_w = new Parameter({3, 128, 1, 1}, param + pos); pos += 3 * 128;
  block5_to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  block6_conv_up_modulate_w = new Parameter({128, 512}, param + pos); pos += 128 * 512;
  block6_conv_up_modulate_b = new Parameter({128}, param + pos); pos += 128;
  block6_conv_up_w = new Parameter({64, 128, 3, 3}, param + pos); pos += 64 * 128 * 3 * 3;
  block6_conv_up_b = new Parameter({64}, param + pos); pos += 64;

  block6_conv_modulate_w = new Parameter({64, 512}, param + pos); pos += 64 * 512;
  block6_conv_modulate_b = new Parameter({64}, param + pos); pos += 64;
  block6_conv_w = new Parameter({64, 64, 3, 3}, param + pos); pos += 64 * 64 * 3 * 3;
  block6_conv_b = new Parameter({64}, param + pos); pos += 64;

  block6_to_rgb_modulate_w = new Parameter({64, 512}, param + pos); pos += 64 * 512;
  block6_to_rgb_modulate_b = new Parameter({64}, param + pos); pos += 64;
  block6_to_rgb_w = new Parameter({3, 64, 1, 1}, param + pos); pos += 3 * 64;
  block6_to_rgb_b = new Parameter({3}, param + pos); pos += 3;

  conv1_noise = new Parameter({4, 4}, param + pos); pos += 4 * 4;
  block0_noise1 = new Parameter({8, 8}, param + pos); pos += 8 * 8;
  block0_noise2 = new Parameter({8, 8}, param + pos); pos += 8 * 8;
  block1_noise1 = new Parameter({16, 16}, param + pos); pos += 16 * 16;
  block1_noise2 = new Parameter({16, 16}, param + pos); pos += 16 * 16;
  block2_noise1 = new Parameter({32, 32}, param + pos); pos += 32 * 32;
  block2_noise2 = new Parameter({32, 32}, param + pos); pos += 32 * 32;
  block3_noise1 = new Parameter({64, 64}, param + pos); pos += 64 * 64;
  block3_noise2 = new Parameter({64, 64}, param + pos); pos += 64 * 64;
  block4_noise1 = new Parameter({128, 128}, param + pos); pos += 128 * 128;
  block4_noise2 = new Parameter({128, 128}, param + pos); pos += 128 * 128;
  block5_noise1 = new Parameter({256, 256}, param + pos); pos += 256 * 256;
  block5_noise2 = new Parameter({256, 256}, param + pos); pos += 256 * 256;
  block6_noise1 = new Parameter({512, 512}, param + pos); pos += 512 * 512;
  block6_noise2 = new Parameter({512, 512}, param + pos); pos += 512 * 512;

  if (pos != param_size) {
    fprintf(stderr, "Parameter size mismatched: %zu != %zu\n", 
            pos, param_size);
    exit(EXIT_FAILURE);
  }
}

void free_parameters() {
  delete mlp0_w;
  delete mlp0_b;
  delete mlp1_w;
  delete mlp1_b;
  delete mlp2_w;
  delete mlp2_b;
  delete mlp3_w;
  delete mlp3_b;
  delete mlp4_w;
  delete mlp4_b;
  delete mlp5_w;
  delete mlp5_b;
  delete mlp6_w;
  delete mlp6_b;
  delete mlp7_w;
  delete mlp7_b;

  delete constant_input;
  delete kernel;
  delete conv1_modulate_w;
  delete conv1_modulate_b;
  delete conv1_w;
  delete conv1_b;
  delete to_rgb_modulate_w;
  delete to_rgb_modulate_b;
  delete to_rgb_w;
  delete to_rgb_b;

  delete block0_conv_up_modulate_w; delete block0_conv_up_modulate_b; delete block0_conv_up_w; delete block0_conv_up_b;
  delete block0_conv_modulate_w; delete block0_conv_modulate_b; delete block0_conv_w; delete block0_conv_b;
  delete block0_to_rgb_modulate_w; delete block0_to_rgb_modulate_b; delete block0_to_rgb_w; delete block0_to_rgb_b;

  delete block1_conv_up_modulate_w; delete block1_conv_up_modulate_b; delete block1_conv_up_w; delete block1_conv_up_b;
  delete block1_conv_modulate_w; delete block1_conv_modulate_b; delete block1_conv_w; delete block1_conv_b;
  delete block1_to_rgb_modulate_w; delete block1_to_rgb_modulate_b; delete block1_to_rgb_w; delete block1_to_rgb_b;

  delete block2_conv_up_modulate_w; delete block2_conv_up_modulate_b; delete block2_conv_up_w; delete block2_conv_up_b;
  delete block2_conv_modulate_w; delete block2_conv_modulate_b; delete block2_conv_w; delete block2_conv_b;
  delete block2_to_rgb_modulate_w; delete block2_to_rgb_modulate_b; delete block2_to_rgb_w; delete block2_to_rgb_b;

  delete block3_conv_up_modulate_w; delete block3_conv_up_modulate_b; delete block3_conv_up_w; delete block3_conv_up_b;
  delete block3_conv_modulate_w; delete block3_conv_modulate_b; delete block3_conv_w; delete block3_conv_b;
  delete block3_to_rgb_modulate_w; delete block3_to_rgb_modulate_b; delete block3_to_rgb_w; delete block3_to_rgb_b;

  delete block4_conv_up_modulate_w; delete block4_conv_up_modulate_b; delete block4_conv_up_w; delete block4_conv_up_b;
  delete block4_conv_modulate_w; delete block4_conv_modulate_b; delete block4_conv_w; delete block4_conv_b;
  delete block4_to_rgb_modulate_w; delete block4_to_rgb_modulate_b; delete block4_to_rgb_w; delete block4_to_rgb_b;

  delete block5_conv_up_modulate_w; delete block5_conv_up_modulate_b; delete block5_conv_up_w; delete block5_conv_up_b;
  delete block5_conv_modulate_w; delete block5_conv_modulate_b; delete block5_conv_w; delete block5_conv_b;
  delete block5_to_rgb_modulate_w; delete block5_to_rgb_modulate_b; delete block5_to_rgb_w; delete block5_to_rgb_b;

  delete block6_conv_up_modulate_w; delete block6_conv_up_modulate_b; delete block6_conv_up_w; delete block6_conv_up_b;
  delete block6_conv_modulate_w; delete block6_conv_modulate_b; delete block6_conv_w; delete block6_conv_b;
  delete block6_to_rgb_modulate_w; delete block6_to_rgb_modulate_b; delete block6_to_rgb_w; delete block6_to_rgb_b;

  delete conv1_noise;
  delete block0_noise1; delete block0_noise2;
  delete block1_noise1; delete block1_noise2;
  delete block2_noise1; delete block2_noise2;
  delete block3_noise1; delete block3_noise2;
  delete block4_noise1; delete block4_noise2;
  delete block5_noise1; delete block5_noise2;
  delete block6_noise1; delete block6_noise2;
}

/* [Model Activations] 
 * _a: Activation buffer
 */
Activation *mlp0_a, *mlp1_a, *mlp2_a, *mlp3_a, *mlp4_a, *mlp5_a, *mlp6_a, *mlp7_a;
Activation *constant_input_a;

// conv1 activations
Activation *conv1_style_a, *conv1_weight_a, *conv1_demod_a;
Activation *conv1_output_a;

// ToRGB activations
Activation *to_rgb_style_a, *to_rgb_weight_a;
Activation *to_rgb_output_a;

// Activations for 7 blocks
Activation *block0_conv_up_style_a, *block0_conv_up_weight_a, *block0_conv_up_demod_a, *block0_conv_up_transpose_a;
Activation *block0_conv_up_conv_a, *block0_conv_up_upsample_a, *block0_conv_up_conv2_a, *block0_conv_up_output_a;
Activation *block0_conv_style_a, *block0_conv_weight_a, *block0_conv_demod_a;
Activation *block0_conv_output_a;
Activation *block0_to_rgb_style_a, *block0_to_rgb_weight_a;
Activation *block0_to_rgb_output_a;
Activation *block0_skip_a;
Activation *block0_to_rgb_skip_upsample_a, *block0_to_rgb_skip_conv_a;

Activation *block1_conv_up_style_a, *block1_conv_up_weight_a, *block1_conv_up_demod_a, *block1_conv_up_transpose_a;
Activation *block1_conv_up_conv_a, *block1_conv_up_upsample_a, *block1_conv_up_conv2_a, *block1_conv_up_output_a;
Activation *block1_conv_style_a, *block1_conv_weight_a, *block1_conv_demod_a;
Activation *block1_conv_output_a;
Activation *block1_to_rgb_style_a, *block1_to_rgb_weight_a;
Activation *block1_to_rgb_output_a;
Activation *block1_skip_a;
Activation *block1_to_rgb_skip_upsample_a, *block1_to_rgb_skip_conv_a;

Activation *block2_conv_up_style_a, *block2_conv_up_weight_a, *block2_conv_up_demod_a, *block2_conv_up_transpose_a;
Activation *block2_conv_up_conv_a, *block2_conv_up_upsample_a, *block2_conv_up_conv2_a, *block2_conv_up_output_a;
Activation *block2_conv_style_a, *block2_conv_weight_a, *block2_conv_demod_a;
Activation *block2_conv_output_a;
Activation *block2_to_rgb_style_a, *block2_to_rgb_weight_a;
Activation *block2_to_rgb_output_a;
Activation *block2_skip_a;
Activation *block2_to_rgb_skip_upsample_a, *block2_to_rgb_skip_conv_a;

Activation *block3_conv_up_style_a, *block3_conv_up_weight_a, *block3_conv_up_demod_a, *block3_conv_up_transpose_a;
Activation *block3_conv_up_conv_a, *block3_conv_up_upsample_a, *block3_conv_up_conv2_a, *block3_conv_up_output_a;
Activation *block3_conv_style_a, *block3_conv_weight_a, *block3_conv_demod_a;
Activation *block3_conv_output_a;
Activation *block3_to_rgb_style_a, *block3_to_rgb_weight_a;
Activation *block3_to_rgb_output_a;
Activation *block3_skip_a;
Activation *block3_to_rgb_skip_upsample_a, *block3_to_rgb_skip_conv_a;

Activation *block4_conv_up_style_a, *block4_conv_up_weight_a, *block4_conv_up_demod_a, *block4_conv_up_transpose_a;
Activation *block4_conv_up_conv_a, *block4_conv_up_upsample_a, *block4_conv_up_conv2_a, *block4_conv_up_output_a;
Activation *block4_conv_style_a, *block4_conv_weight_a, *block4_conv_demod_a;
Activation *block4_conv_output_a;
Activation *block4_to_rgb_style_a, *block4_to_rgb_weight_a;
Activation *block4_to_rgb_output_a;
Activation *block4_skip_a;
Activation *block4_to_rgb_skip_upsample_a, *block4_to_rgb_skip_conv_a;

Activation *block5_conv_up_style_a, *block5_conv_up_weight_a, *block5_conv_up_demod_a, *block5_conv_up_transpose_a;
Activation *block5_conv_up_conv_a, *block5_conv_up_upsample_a, *block5_conv_up_conv2_a, *block5_conv_up_output_a;
Activation *block5_conv_style_a, *block5_conv_weight_a, *block5_conv_demod_a;
Activation *block5_conv_output_a;
Activation *block5_to_rgb_style_a, *block5_to_rgb_weight_a;
Activation *block5_to_rgb_output_a;
Activation *block5_skip_a;
Activation *block5_to_rgb_skip_upsample_a, *block5_to_rgb_skip_conv_a;

Activation *block6_conv_up_style_a, *block6_conv_up_weight_a, *block6_conv_up_demod_a, *block6_conv_up_transpose_a;
Activation *block6_conv_up_conv_a, *block6_conv_up_upsample_a, *block6_conv_up_conv2_a, *block6_conv_up_output_a;
Activation *block6_conv_style_a, *block6_conv_weight_a, *block6_conv_demod_a;
Activation *block6_conv_output_a;
Activation *block6_to_rgb_style_a, *block6_to_rgb_weight_a;
Activation *block6_to_rgb_output_a;
Activation *block6_skip_a;
Activation *block6_to_rgb_skip_upsample_a, *block6_to_rgb_skip_conv_a;

void alloc_activations() {
  MPI_Comm local_comm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                      &local_comm);
  int local_rank = 0;
  MPI_Comm_rank(local_comm, &local_rank);
  MPI_Comm_free(&local_comm);

  int ngpu = 0;
  CHECK_CUDA(cudaGetDeviceCount(&ngpu));
  int dev = (ngpu > 0) ? (local_rank % ngpu) : 0;
  CHECK_CUDA(cudaSetDevice(dev));
  mlp0_a = new Activation({1, 512});
  mlp1_a = new Activation({1, 512});
  mlp2_a = new Activation({1, 512});
  mlp3_a = new Activation({1, 512});
  mlp4_a = new Activation({1, 512});
  mlp5_a = new Activation({1, 512});
  mlp6_a = new Activation({1, 512});
  mlp7_a = new Activation({1, 512});

  constant_input_a = new Activation({1, 512, 4, 4});

  // ModulatedConv2d activations for conv1
  conv1_style_a = new Activation({1, 512});
  conv1_weight_a = new Activation({512, 512, 3, 3});
  conv1_demod_a = new Activation({1, 512});
  conv1_output_a = new Activation({1, 512, 4, 4});

  // ToRGB activations
  to_rgb_style_a = new Activation({1, 512});
  to_rgb_weight_a = new Activation({3, 512, 1, 1});
  to_rgb_output_a = new Activation({1, 3, 4, 4});

  // Block 0: 8x8, 512 channels
  block0_conv_up_style_a = new Activation({1, 512});
  block0_conv_up_weight_a = new Activation({512, 512, 3, 3});
  block0_conv_up_demod_a = new Activation({1, 512});
  block0_conv_up_transpose_a = new Activation({512, 512, 3, 3});
  block0_conv_up_conv_a = new Activation({1, 512, 9, 9});
  block0_conv_up_upsample_a = new Activation({1, 512, 11, 11});
  block0_conv_up_conv2_a = new Activation({1, 512, 8, 8});
  block0_conv_up_output_a = new Activation({1, 512, 8, 8});
  
  block0_conv_style_a = new Activation({1, 512});
  block0_conv_weight_a = new Activation({512, 512, 3, 3});
  block0_conv_demod_a = new Activation({1, 512});
  block0_conv_output_a = new Activation({1, 512, 8, 8});
  
  block0_to_rgb_style_a = new Activation({1, 512});
  block0_to_rgb_weight_a = new Activation({3, 512, 1, 1});
  block0_to_rgb_output_a = new Activation({1, 3, 8, 8});
  block0_skip_a = new Activation({1, 3, 8, 8});
  block0_to_rgb_skip_upsample_a = new Activation({1, 3, 11, 11});
  block0_to_rgb_skip_conv_a = new Activation({1, 3, 8, 8});

  // Block 1: 16x16, 512 channels
  block1_conv_up_style_a = new Activation({1, 512});
  block1_conv_up_weight_a = new Activation({512, 512, 3, 3});
  block1_conv_up_demod_a = new Activation({1, 512});
  block1_conv_up_transpose_a = new Activation({512, 512, 3, 3});
  block1_conv_up_conv_a = new Activation({1, 512, 17, 17});
  block1_conv_up_upsample_a = new Activation({1, 512, 19, 19});
  block1_conv_up_conv2_a = new Activation({1, 512, 16, 16});
  block1_conv_up_output_a = new Activation({1, 512, 16, 16});
  
  block1_conv_style_a = new Activation({1, 512});
  block1_conv_weight_a = new Activation({512, 512, 3, 3});
  block1_conv_demod_a = new Activation({1, 512});
  block1_conv_output_a = new Activation({1, 512, 16, 16});
  
  block1_to_rgb_style_a = new Activation({1, 512});
  block1_to_rgb_weight_a = new Activation({3, 512, 1, 1});
  block1_to_rgb_output_a = new Activation({1, 3, 16, 16});
  block1_skip_a = new Activation({1, 3, 16, 16});
  block1_to_rgb_skip_upsample_a = new Activation({1, 3, 19, 19});
  block1_to_rgb_skip_conv_a = new Activation({1, 3, 16, 16});

  // Block 2: 32x32, 512 channels
  block2_conv_up_style_a = new Activation({1, 512});
  block2_conv_up_weight_a = new Activation({512, 512, 3, 3});
  block2_conv_up_demod_a = new Activation({1, 512});
  block2_conv_up_transpose_a = new Activation({512, 512, 3, 3});
  block2_conv_up_conv_a = new Activation({1, 512, 33, 33});
  block2_conv_up_upsample_a = new Activation({1, 512, 35, 35});
  block2_conv_up_conv2_a = new Activation({1, 512, 32, 32});
  block2_conv_up_output_a = new Activation({1, 512, 32, 32});
  
  block2_conv_style_a = new Activation({1, 512});
  block2_conv_weight_a = new Activation({512, 512, 3, 3});
  block2_conv_demod_a = new Activation({1, 512});
  block2_conv_output_a = new Activation({1, 512, 32, 32});
  
  block2_to_rgb_style_a = new Activation({1, 512});
  block2_to_rgb_weight_a = new Activation({3, 512, 1, 1});
  block2_to_rgb_output_a = new Activation({1, 3, 32, 32});
  block2_skip_a = new Activation({1, 3, 32, 32});
  block2_to_rgb_skip_upsample_a = new Activation({1, 3, 35, 35});
  block2_to_rgb_skip_conv_a = new Activation({1, 3, 32, 32});

  // Block 3: 64x64, 512 channels
  block3_conv_up_style_a = new Activation({1, 512});
  block3_conv_up_weight_a = new Activation({512, 512, 3, 3});
  block3_conv_up_demod_a = new Activation({1, 512});
  block3_conv_up_transpose_a = new Activation({512, 512, 3, 3});
  block3_conv_up_conv_a = new Activation({1, 512, 65, 65});
  block3_conv_up_upsample_a = new Activation({1, 512, 67, 67});
  block3_conv_up_conv2_a = new Activation({1, 512, 64, 64});
  block3_conv_up_output_a = new Activation({1, 512, 64, 64});
  
  block3_conv_style_a = new Activation({1, 512});
  block3_conv_weight_a = new Activation({512, 512, 3, 3});
  block3_conv_demod_a = new Activation({1, 512});
  block3_conv_output_a = new Activation({1, 512, 64, 64});
  
  block3_to_rgb_style_a = new Activation({1, 512});
  block3_to_rgb_weight_a = new Activation({3, 512, 1, 1});
  block3_to_rgb_output_a = new Activation({1, 3, 64, 64});
  block3_skip_a = new Activation({1, 3, 64, 64});
  block3_to_rgb_skip_upsample_a = new Activation({1, 3, 67, 67});
  block3_to_rgb_skip_conv_a = new Activation({1, 3, 64, 64});

  // Block 4: 128x128, 256 channels  
  block4_conv_up_style_a = new Activation({1, 512});
  block4_conv_up_weight_a = new Activation({256, 512, 3, 3});
  block4_conv_up_demod_a = new Activation({1, 256});
  block4_conv_up_transpose_a = new Activation({512, 256, 3, 3});
  block4_conv_up_conv_a = new Activation({1, 256, 129, 129});
  block4_conv_up_upsample_a = new Activation({1, 256, 131, 131});
  block4_conv_up_conv2_a = new Activation({1, 256, 128, 128});
  block4_conv_up_output_a = new Activation({1, 256, 128, 128});
  
  block4_conv_style_a = new Activation({1, 256});
  block4_conv_weight_a = new Activation({256, 256, 3, 3});
  block4_conv_demod_a = new Activation({1, 256});
  block4_conv_output_a = new Activation({1, 256, 128, 128});
  
  block4_to_rgb_style_a = new Activation({1, 256});
  block4_to_rgb_weight_a = new Activation({3, 256, 1, 1});
  block4_to_rgb_output_a = new Activation({1, 3, 128, 128});
  block4_skip_a = new Activation({1, 3, 128, 128});
  block4_to_rgb_skip_upsample_a = new Activation({1, 3, 131, 131});
  block4_to_rgb_skip_conv_a = new Activation({1, 3, 128, 128});

  // Block 5: 256x256, 128 channels
  block5_conv_up_style_a = new Activation({1, 256});
  block5_conv_up_weight_a = new Activation({128, 256, 3, 3});
  block5_conv_up_demod_a = new Activation({1, 128});
  block5_conv_up_transpose_a = new Activation({256, 128, 3, 3});
  block5_conv_up_conv_a = new Activation({1, 128, 257, 257});
  block5_conv_up_upsample_a = new Activation({1, 128, 259, 259});
  block5_conv_up_conv2_a = new Activation({1, 128, 256, 256});
  block5_conv_up_output_a = new Activation({1, 128, 256, 256});
  
  block5_conv_style_a = new Activation({1, 128});
  block5_conv_weight_a = new Activation({128, 128, 3, 3});
  block5_conv_demod_a = new Activation({1, 128});
  block5_conv_output_a = new Activation({1, 128, 256, 256});
  
  block5_to_rgb_style_a = new Activation({1, 128});
  block5_to_rgb_weight_a = new Activation({3, 128, 1, 1});
  block5_to_rgb_output_a = new Activation({1, 3, 256, 256});
  block5_skip_a = new Activation({1, 3, 256, 256});
  block5_to_rgb_skip_upsample_a = new Activation({1, 3, 259, 259});
  block5_to_rgb_skip_conv_a = new Activation({1, 3, 256, 256});

  // Block 6: 512x512, 64 channels
  block6_conv_up_style_a = new Activation({1, 128});
  block6_conv_up_weight_a = new Activation({64, 128, 3, 3});
  block6_conv_up_demod_a = new Activation({1, 64});
  block6_conv_up_transpose_a = new Activation({128, 64, 3, 3});
  block6_conv_up_conv_a = new Activation({1, 64, 513, 513});
  block6_conv_up_upsample_a = new Activation({1, 64, 515, 515});
  block6_conv_up_conv2_a = new Activation({1, 64, 512, 512});
  block6_conv_up_output_a = new Activation({1, 64, 512, 512});
  
  block6_conv_style_a = new Activation({1, 64});
  block6_conv_weight_a = new Activation({64, 64, 3, 3});
  block6_conv_demod_a = new Activation({1, 64});
  block6_conv_output_a = new Activation({1, 64, 512, 512});
  
  block6_to_rgb_style_a = new Activation({1, 64});
  block6_to_rgb_weight_a = new Activation({3, 64, 1, 1});
  block6_to_rgb_output_a = new Activation({1, 3, 512, 512});
  block6_skip_a = new Activation({1, 3, 512, 512});
  block6_to_rgb_skip_upsample_a = new Activation({1, 3, 515, 515});
  block6_to_rgb_skip_conv_a = new Activation({1, 3, 512, 512});
}

void free_activations() {
  delete mlp0_a;
  delete mlp1_a;
  delete mlp2_a;
  delete mlp3_a;
  delete mlp4_a;
  delete mlp5_a;
  delete mlp6_a;
  delete mlp7_a;

  delete constant_input_a;

  delete conv1_style_a;
  delete conv1_weight_a;
  delete conv1_demod_a;
  delete conv1_output_a;

  delete to_rgb_style_a;
  delete to_rgb_weight_a;
  delete to_rgb_output_a;

  delete block0_conv_up_style_a; delete block0_conv_up_weight_a; delete block0_conv_up_demod_a; delete block0_conv_up_transpose_a;
  delete block0_conv_up_conv_a; delete block0_conv_up_upsample_a; delete block0_conv_up_conv2_a; delete block0_conv_up_output_a;
  delete block0_conv_style_a; delete block0_conv_weight_a; delete block0_conv_demod_a; 
  delete block0_conv_output_a;
  delete block0_to_rgb_style_a; delete block0_to_rgb_weight_a;
  delete block0_to_rgb_output_a;
  delete block0_skip_a;
  delete block0_to_rgb_skip_upsample_a; delete block0_to_rgb_skip_conv_a;

  delete block1_conv_up_style_a; delete block1_conv_up_weight_a; delete block1_conv_up_demod_a; delete block1_conv_up_transpose_a;
  delete block1_conv_up_conv_a; delete block1_conv_up_upsample_a; delete block1_conv_up_conv2_a; delete block1_conv_up_output_a;
  delete block1_conv_style_a; delete block1_conv_weight_a; delete block1_conv_demod_a; 
  delete block1_conv_output_a;
  delete block1_to_rgb_style_a; delete block1_to_rgb_weight_a;
  delete block1_to_rgb_output_a;
  delete block1_skip_a;
  delete block1_to_rgb_skip_upsample_a; delete block1_to_rgb_skip_conv_a;

  delete block2_conv_up_style_a; delete block2_conv_up_weight_a; delete block2_conv_up_demod_a; delete block2_conv_up_transpose_a;
  delete block2_conv_up_conv_a; delete block2_conv_up_upsample_a; delete block2_conv_up_conv2_a; delete block2_conv_up_output_a;
  delete block2_conv_style_a; delete block2_conv_weight_a; delete block2_conv_demod_a; 
  delete block2_conv_output_a;
  delete block2_to_rgb_style_a; delete block2_to_rgb_weight_a;
  delete block2_to_rgb_output_a;
  delete block2_skip_a;
  delete block2_to_rgb_skip_upsample_a; delete block2_to_rgb_skip_conv_a;

  delete block3_conv_up_style_a; delete block3_conv_up_weight_a; delete block3_conv_up_demod_a; delete block3_conv_up_transpose_a;
  delete block3_conv_up_conv_a; delete block3_conv_up_upsample_a; delete block3_conv_up_conv2_a; delete block3_conv_up_output_a;
  delete block3_conv_style_a; delete block3_conv_weight_a; delete block3_conv_demod_a; 
  delete block3_conv_output_a;
  delete block3_to_rgb_style_a; delete block3_to_rgb_weight_a;
  delete block3_to_rgb_output_a;
  delete block3_skip_a;
  delete block3_to_rgb_skip_upsample_a; delete block3_to_rgb_skip_conv_a;

  delete block4_conv_up_style_a; delete block4_conv_up_weight_a; delete block4_conv_up_demod_a; delete block4_conv_up_transpose_a;
  delete block4_conv_up_conv_a; delete block4_conv_up_upsample_a; delete block4_conv_up_conv2_a; delete block4_conv_up_output_a;
  delete block4_conv_style_a; delete block4_conv_weight_a; delete block4_conv_demod_a; 
  delete block4_conv_output_a;
  delete block4_to_rgb_style_a; delete block4_to_rgb_weight_a;
  delete block4_to_rgb_output_a;
  delete block4_skip_a;
  delete block4_to_rgb_skip_upsample_a; delete block4_to_rgb_skip_conv_a;

  delete block5_conv_up_style_a; delete block5_conv_up_weight_a; delete block5_conv_up_demod_a; delete block5_conv_up_transpose_a;
  delete block5_conv_up_conv_a; delete block5_conv_up_upsample_a; delete block5_conv_up_conv2_a; delete block5_conv_up_output_a;
  delete block5_conv_style_a; delete block5_conv_weight_a; delete block5_conv_demod_a; 
  delete block5_conv_output_a;
  delete block5_to_rgb_style_a; delete block5_to_rgb_weight_a;
  delete block5_to_rgb_output_a;
  delete block5_skip_a;
  delete block5_to_rgb_skip_upsample_a; delete block5_to_rgb_skip_conv_a;

  delete block6_conv_up_style_a; delete block6_conv_up_weight_a; delete block6_conv_up_demod_a; delete block6_conv_up_transpose_a;
  delete block6_conv_up_conv_a; delete block6_conv_up_upsample_a; delete block6_conv_up_conv2_a; delete block6_conv_up_output_a;
  delete block6_conv_style_a; delete block6_conv_weight_a; delete block6_conv_demod_a; 
  delete block6_conv_output_a;
  delete block6_to_rgb_style_a; delete block6_to_rgb_weight_a;
  delete block6_to_rgb_output_a;
  delete block6_skip_a;
  delete block6_to_rgb_skip_upsample_a; delete block6_to_rgb_skip_conv_a;
}

/* [Model Computation] */

void generate(float *inputs, float *outputs, size_t n_samples) {
  int world_size = 1, world_rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

  MPI_Comm local_comm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
  int local_rank = 0;
  MPI_Comm_rank(local_comm, &local_rank);

  int ngpu = 0;
  CHECK_CUDA(cudaGetDeviceCount(&ngpu));
  const int dev = (ngpu > 0) ? (local_rank % ngpu) : 0;
  CHECK_CUDA(cudaSetDevice(dev));

  static constexpr int    STYLE_DIM = 512;
  static constexpr size_t OUT_DIM   = 3ULL * 512ULL * 512ULL;

  const size_t base = (world_size > 0) ? (n_samples / (size_t)world_size) : 0;
  const size_t rem  = (world_size > 0) ? (n_samples % (size_t)world_size) : 0;
  const size_t my_n = base + (size_t)(world_rank < (int)rem);
  const int rounds  = (int)(base + (rem > 0));

  int    *rn  = (int*)   malloc((size_t)world_size * sizeof(int));
  size_t *off = (size_t*)malloc((size_t)world_size * sizeof(size_t));
  for (int r = 0; r < world_size; ++r) {
    const size_t rrn = base + (size_t)(r < (int)rem);
    const size_t rof = (size_t)r * base + (size_t)((r < (int)rem) ? r : (int)rem);
    rn[r]  = (int)rrn;
    off[r] = rof;
  }

  int *sc_counts = (int*)malloc((size_t)world_size * sizeof(int));
  int *sc_displs = (int*)malloc((size_t)world_size * sizeof(int));
  int *gt_counts = (int*)malloc((size_t)world_size * sizeof(int));
  int *gt_displs = (int*)malloc((size_t)world_size * sizeof(int));

  MPI_Request req_scatter[2] = { MPI_REQUEST_NULL, MPI_REQUEST_NULL };
  MPI_Request req_gather[2]  = { MPI_REQUEST_NULL, MPI_REQUEST_NULL };

  float *h_in [2] = {nullptr, nullptr};
  float *h_out[2] = {nullptr, nullptr};
  CHECK_CUDA(cudaHostAlloc(&h_in [0], (size_t)STYLE_DIM * sizeof(float), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_in [1], (size_t)STYLE_DIM * sizeof(float), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_out[0], (size_t)OUT_DIM   * sizeof(float), cudaHostAllocDefault));
  CHECK_CUDA(cudaHostAlloc(&h_out[1], (size_t)OUT_DIM   * sizeof(float), cudaHostAllocDefault));

  cudaStream_t s_xfer; CHECK_CUDA(cudaStreamCreateWithFlags(&s_xfer, cudaStreamNonBlocking));
  cudaEvent_t  ev_comp_done[2], ev_d2h_done[2];
  CHECK_CUDA(cudaEventCreateWithFlags(&ev_comp_done[0], cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&ev_comp_done[1], cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&ev_d2h_done[0],  cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&ev_d2h_done[1],  cudaEventDisableTiming));

  Tensor *input = (my_n > 0) ? new Tensor({1, STYLE_DIM}) : nullptr;

  if (rounds > 0) {
    if (world_rank == 0) {
      for (int r = 0; r < world_size; ++r) {
        const int have = (0 < rn[r]) ? 1 : 0;
        sc_counts[r] = have ? STYLE_DIM : 0;
        sc_displs[r] = (int)((off[r] + 0) * (size_t)STYLE_DIM);
      }
    }
    const int recvcount0 = (my_n > 0) ? STYLE_DIM : 0;
    MPI_Iscatterv(world_rank == 0 ? (const void*)inputs : NULL,
                  sc_counts, sc_displs, MPI_FLOAT,
                  (recvcount0 ? (void*)h_in[0] : NULL), recvcount0, MPI_FLOAT,
                  0, MPI_COMM_WORLD, &req_scatter[0]);
  }
  const size_t cbytes = 1ULL * 512 * 4 * 4 * sizeof(float);
      CHECK_CUDA(cudaMemcpyAsync(constant_input_a->buf, constant_input->buf,
                                 cbytes, cudaMemcpyDeviceToDevice, 0));
  for (int t = 0; t < rounds; ++t) {
    const int cur = (t & 1);
    const int nxt = cur ^ 1;

    if (req_scatter[cur] != MPI_REQUEST_NULL) {
      MPI_Wait(&req_scatter[cur], MPI_STATUS_IGNORE);
      req_scatter[cur] = MPI_REQUEST_NULL;
    }

    if (t < (int)my_n) {
      CHECK_CUDA(cudaMemcpyAsync(input->buf, h_in[cur],
                                 (size_t)STYLE_DIM * sizeof(float),
                                 cudaMemcpyHostToDevice, 0));


      PixelNorm(input);
      Linear(input,  mlp0_w, mlp0_b, mlp0_a, 0.01f);  LeakyReLU(mlp0_a);
      Linear(mlp0_a, mlp1_w, mlp1_b, mlp1_a, 0.01f);  LeakyReLU(mlp1_a);
      Linear(mlp1_a, mlp2_w, mlp2_b, mlp2_a, 0.01f);  LeakyReLU(mlp2_a);
      Linear(mlp2_a, mlp3_w, mlp3_b, mlp3_a, 0.01f);  LeakyReLU(mlp3_a);
      Linear(mlp3_a, mlp4_w, mlp4_b, mlp4_a, 0.01f);  LeakyReLU(mlp4_a);
      Linear(mlp4_a, mlp5_w, mlp5_b, mlp5_a, 0.01f);  LeakyReLU(mlp5_a);
      Linear(mlp5_a, mlp6_w, mlp6_b, mlp6_a, 0.01f);  LeakyReLU(mlp6_a);
      Linear(mlp6_a, mlp7_w, mlp7_b, mlp7_a, 0.01f);  LeakyReLU(mlp7_a);

      StyledConv(constant_input_a, mlp7_a, conv1_modulate_w, conv1_modulate_b,
                 conv1_w, conv1_b, kernel, conv1_noise, conv1_output_a,
                 conv1_style_a, conv1_weight_a, conv1_demod_a,
                 nullptr, nullptr, nullptr, nullptr, true, false, 1);

      ToRGB(conv1_output_a, nullptr, mlp7_a, to_rgb_modulate_w, to_rgb_modulate_b,
            to_rgb_w, to_rgb_b, kernel, to_rgb_output_a, to_rgb_style_a,
            to_rgb_weight_a, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, false, false, 0);

      StyledConv(conv1_output_a, mlp7_a,
                 block0_conv_up_modulate_w, block0_conv_up_modulate_b,
                 block0_conv_up_w, block0_conv_up_b, kernel, block0_noise1,
                 block0_conv_up_output_a, block0_conv_up_style_a, block0_conv_up_weight_a,
                 block0_conv_up_demod_a, block0_conv_up_transpose_a,
                 block0_conv_up_conv_a, block0_conv_up_upsample_a,
                 block0_conv_up_conv2_a, true, true, 0);

      StyledConv(block0_conv_up_output_a, mlp7_a, block0_conv_modulate_w,
                 block0_conv_modulate_b, block0_conv_w, block0_conv_b, kernel,
                 block0_noise2, block0_conv_output_a, block0_conv_style_a,
                 block0_conv_weight_a, block0_conv_demod_a, nullptr, nullptr,
                 nullptr, nullptr, true, false, 1);

      ToRGB(block0_conv_output_a, to_rgb_output_a, mlp7_a, block0_to_rgb_modulate_w,
            block0_to_rgb_modulate_b, block0_to_rgb_w, block0_to_rgb_b, kernel,
            block0_to_rgb_output_a, block0_to_rgb_style_a, block0_to_rgb_weight_a,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            block0_to_rgb_skip_upsample_a, block0_to_rgb_skip_conv_a, block0_skip_a,
            false, false, 0);

      StyledConv(block0_conv_output_a, mlp7_a,
                 block1_conv_up_modulate_w, block1_conv_up_modulate_b,
                 block1_conv_up_w, block1_conv_up_b, kernel, block1_noise1,
                 block1_conv_up_output_a, block1_conv_up_style_a, block1_conv_up_weight_a,
                 block1_conv_up_demod_a, block1_conv_up_transpose_a,
                 block1_conv_up_conv_a, block1_conv_up_upsample_a,
                 block1_conv_up_conv2_a, true, true, 0);

      StyledConv(block1_conv_up_output_a, mlp7_a, block1_conv_modulate_w,
                 block1_conv_modulate_b, block1_conv_w, block1_conv_b, kernel,
                 block1_noise2, block1_conv_output_a, block1_conv_style_a,
                 block1_conv_weight_a, block1_conv_demod_a, nullptr, nullptr,
                 nullptr, nullptr, true, false, 1);

      ToRGB(block1_conv_output_a, block0_to_rgb_output_a, mlp7_a, block1_to_rgb_modulate_w,
            block1_to_rgb_modulate_b, block1_to_rgb_w, block1_to_rgb_b, kernel,
            block1_to_rgb_output_a, block1_to_rgb_style_a, block1_to_rgb_weight_a,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            block1_to_rgb_skip_upsample_a, block1_to_rgb_skip_conv_a, block1_skip_a,
            false, false, 0);

      StyledConv(block1_conv_output_a, mlp7_a,
                 block2_conv_up_modulate_w, block2_conv_up_modulate_b,
                 block2_conv_up_w, block2_conv_up_b, kernel, block2_noise1,
                 block2_conv_up_output_a, block2_conv_up_style_a, block2_conv_up_weight_a,
                 block2_conv_up_demod_a, block2_conv_up_transpose_a,
                 block2_conv_up_conv_a, block2_conv_up_upsample_a,
                 block2_conv_up_conv2_a, true, true, 0);

      StyledConv(block2_conv_up_output_a, mlp7_a, block2_conv_modulate_w,
                 block2_conv_modulate_b, block2_conv_w, block2_conv_b, kernel,
                 block2_noise2, block2_conv_output_a, block2_conv_style_a,
                 block2_conv_weight_a, block2_conv_demod_a, nullptr, nullptr,
                 nullptr, nullptr, true, false, 1);

      ToRGB(block2_conv_output_a, block1_to_rgb_output_a, mlp7_a, block2_to_rgb_modulate_w,
            block2_to_rgb_modulate_b, block2_to_rgb_w, block2_to_rgb_b, kernel,
            block2_to_rgb_output_a, block2_to_rgb_style_a, block2_to_rgb_weight_a,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            block2_to_rgb_skip_upsample_a, block2_to_rgb_skip_conv_a, block2_skip_a,
            false, false, 0);

      StyledConv(block2_conv_output_a, mlp7_a,
                 block3_conv_up_modulate_w, block3_conv_up_modulate_b,
                 block3_conv_up_w, block3_conv_up_b, kernel, block3_noise1,
                 block3_conv_up_output_a, block3_conv_up_style_a, block3_conv_up_weight_a,
                 block3_conv_up_demod_a, block3_conv_up_transpose_a,
                 block3_conv_up_conv_a, block3_conv_up_upsample_a,
                 block3_conv_up_conv2_a, true, true, 0);

      StyledConv(block3_conv_up_output_a, mlp7_a, block3_conv_modulate_w,
                 block3_conv_modulate_b, block3_conv_w, block3_conv_b, kernel,
                 block3_noise2, block3_conv_output_a, block3_conv_style_a,
                 block3_conv_weight_a, block3_conv_demod_a, nullptr, nullptr,
                 nullptr, nullptr, true, false, 1);

      ToRGB(block3_conv_output_a, block2_to_rgb_output_a, mlp7_a, block3_to_rgb_modulate_w,
            block3_to_rgb_modulate_b, block3_to_rgb_w, block3_to_rgb_b, kernel,
            block3_to_rgb_output_a, block3_to_rgb_style_a, block3_to_rgb_weight_a,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            block3_to_rgb_skip_upsample_a, block3_to_rgb_skip_conv_a, block3_skip_a,
            false, false, 0);

      StyledConv(block3_conv_output_a, mlp7_a,
                 block4_conv_up_modulate_w, block4_conv_up_modulate_b,
                 block4_conv_up_w, block4_conv_up_b, kernel, block4_noise1,
                 block4_conv_up_output_a, block4_conv_up_style_a, block4_conv_up_weight_a,
                 block4_conv_up_demod_a, block4_conv_up_transpose_a,
                 block4_conv_up_conv_a, block4_conv_up_upsample_a,
                 block4_conv_up_conv2_a, true, true, 0);

      StyledConv(block4_conv_up_output_a, mlp7_a, block4_conv_modulate_w,
                 block4_conv_modulate_b, block4_conv_w, block4_conv_b, kernel,
                 block4_noise2, block4_conv_output_a, block4_conv_style_a,
                 block4_conv_weight_a, block4_conv_demod_a, nullptr, nullptr,
                 nullptr, nullptr, true, false, 1);

      ToRGB(block4_conv_output_a, block3_to_rgb_output_a, mlp7_a, block4_to_rgb_modulate_w,
            block4_to_rgb_modulate_b, block4_to_rgb_w, block4_to_rgb_b, kernel,
            block4_to_rgb_output_a, block4_to_rgb_style_a, block4_to_rgb_weight_a,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            block4_to_rgb_skip_upsample_a, block4_to_rgb_skip_conv_a, block4_skip_a,
            false, false, 0);

      StyledConv(block4_conv_output_a, mlp7_a,
                 block5_conv_up_modulate_w, block5_conv_up_modulate_b,
                 block5_conv_up_w, block5_conv_up_b, kernel, block5_noise1,
                 block5_conv_up_output_a, block5_conv_up_style_a, block5_conv_up_weight_a,
                 block5_conv_up_demod_a, block5_conv_up_transpose_a,
                 block5_conv_up_conv_a, block5_conv_up_upsample_a,
                 block5_conv_up_conv2_a, true, true, 0);

      StyledConv(block5_conv_up_output_a, mlp7_a, block5_conv_modulate_w,
                 block5_conv_modulate_b, block5_conv_w, block5_conv_b, kernel,
                 block5_noise2, block5_conv_output_a, block5_conv_style_a,
                 block5_conv_weight_a, block5_conv_demod_a, nullptr, nullptr,
                 nullptr, nullptr, true, false, 1);

      ToRGB(block5_conv_output_a, block4_to_rgb_output_a, mlp7_a, block5_to_rgb_modulate_w,
            block5_to_rgb_modulate_b, block5_to_rgb_w, block5_to_rgb_b, kernel,
            block5_to_rgb_output_a, block5_to_rgb_style_a, block5_to_rgb_weight_a,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            block5_to_rgb_skip_upsample_a, block5_to_rgb_skip_conv_a, block5_skip_a,
            false, false, 0);

      StyledConv(block5_conv_output_a, mlp7_a,
                 block6_conv_up_modulate_w, block6_conv_up_modulate_b,
                 block6_conv_up_w, block6_conv_up_b, kernel, block6_noise1,
                 block6_conv_up_output_a, block6_conv_up_style_a, block6_conv_up_weight_a,
                 block6_conv_up_demod_a, block6_conv_up_transpose_a,
                 block6_conv_up_conv_a, block6_conv_up_upsample_a,
                 block6_conv_up_conv2_a, true, true, 0);

      StyledConv(block6_conv_up_output_a, mlp7_a, block6_conv_modulate_w,
                 block6_conv_modulate_b, block6_conv_w, block6_conv_b, kernel,
                 block6_noise2, block6_conv_output_a, block6_conv_style_a,
                 block6_conv_weight_a, block6_conv_demod_a, nullptr, nullptr,
                 nullptr, nullptr, true, false, 1);

      ToRGB(block6_conv_output_a, block5_to_rgb_output_a, mlp7_a, block6_to_rgb_modulate_w,
            block6_to_rgb_modulate_b, block6_to_rgb_w, block6_to_rgb_b, kernel,
            block6_to_rgb_output_a, block6_to_rgb_style_a, block6_to_rgb_weight_a,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            block6_to_rgb_skip_upsample_a, block6_to_rgb_skip_conv_a, block6_skip_a,
            false, false, 0);

      CHECK_CUDA(cudaEventRecord(ev_comp_done[cur], 0));
      CHECK_CUDA(cudaStreamWaitEvent(s_xfer, ev_comp_done[cur], 0));
      CHECK_CUDA(cudaMemcpyAsync(h_out[cur], block6_to_rgb_output_a->buf,
                                 OUT_DIM * sizeof(float),
                                 cudaMemcpyDeviceToHost, s_xfer));
      CHECK_CUDA(cudaEventRecord(ev_d2h_done[cur], s_xfer));
    }

    if (req_gather[cur] != MPI_REQUEST_NULL) {
      MPI_Wait(&req_gather[cur], MPI_STATUS_IGNORE);
      req_gather[cur] = MPI_REQUEST_NULL;
    }

    if (t < (int)my_n) {
      while (cudaEventQuery(ev_d2h_done[cur]) == cudaErrorNotReady) {
        int flag = 0;
        if (req_scatter[nxt] != MPI_REQUEST_NULL) {
          MPI_Test(&req_scatter[nxt], &flag, MPI_STATUS_IGNORE);
        }
      }
    }
    if (world_rank == 0) {
      for (int r = 0; r < world_size; ++r) {
        const int have = (t < rn[r]) ? 1 : 0;
        gt_counts[r] = have ? (int)OUT_DIM : 0;
        gt_displs[r] = (int)((off[r] + (size_t)t) * OUT_DIM);
      }
    }
    MPI_Igatherv((t < (int)my_n) ? (const void*)h_out[cur] : NULL,
                 (t < (int)my_n) ? (int)OUT_DIM : 0, MPI_FLOAT,
                 world_rank == 0 ? (void*)outputs : NULL,
                 gt_counts, gt_displs, MPI_FLOAT,
                 0, MPI_COMM_WORLD, &req_gather[cur]);

    if (t + 1 < rounds) {
      if (world_rank == 0) {
        for (int r = 0; r < world_size; ++r) {
          const int have = ((t + 1) < rn[r]) ? 1 : 0;
          sc_counts[r] = have ? STYLE_DIM : 0;
          sc_displs[r] = (int)((off[r] + (size_t)(t + 1)) * (size_t)STYLE_DIM);
        }
      }
      const int recvcount_next = ((t + 1) < (int)my_n) ? STYLE_DIM : 0;
      MPI_Iscatterv(world_rank == 0 ? (const void*)inputs : NULL,
                    sc_counts, sc_displs, MPI_FLOAT,
                    (recvcount_next ? (void*)h_in[nxt] : NULL), recvcount_next, MPI_FLOAT,
                    0, MPI_COMM_WORLD, &req_scatter[nxt]);
    }
  }

  if (req_gather[0] != MPI_REQUEST_NULL) MPI_Wait(&req_gather[0], MPI_STATUS_IGNORE);
  if (req_gather[1] != MPI_REQUEST_NULL) MPI_Wait(&req_gather[1], MPI_STATUS_IGNORE);

  if (input) { delete input; input = nullptr; }

  CHECK_CUDA(cudaEventDestroy(ev_comp_done[0]));
  CHECK_CUDA(cudaEventDestroy(ev_comp_done[1]));
  CHECK_CUDA(cudaEventDestroy(ev_d2h_done[0]));
  CHECK_CUDA(cudaEventDestroy(ev_d2h_done[1]));
  CHECK_CUDA(cudaStreamDestroy(s_xfer));

  CHECK_CUDA(cudaFreeHost(h_in[0]));
  CHECK_CUDA(cudaFreeHost(h_in[1]));
  CHECK_CUDA(cudaFreeHost(h_out[0]));
  CHECK_CUDA(cudaFreeHost(h_out[1]));

  free(sc_counts); free(sc_displs);
  free(gt_counts); free(gt_displs);
  free(rn); free(off);

  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Comm_free(&local_comm);
}

