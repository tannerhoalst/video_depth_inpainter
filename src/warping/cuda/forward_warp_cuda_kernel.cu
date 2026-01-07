// cuda/forward_warp_cuda_kernel.cu
#include <ATen/ATen.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "forward_warp.h"

// Custom atomicMin for float types (CUDA doesn't provide this natively)
__device__ inline float atomicMinCustom(float* addr, float value) {
    float old = __int_as_float(atomicMin(reinterpret_cast<int*>(addr), __float_as_int(value)));
    while (old > value) {
        float assumed = old;
        old = __int_as_float(atomicCAS(reinterpret_cast<int*>(addr),
                                       __float_as_int(assumed),
                                       __float_as_int(value)));
        if (old == assumed) {
            break;
        }
    }
    return old;
}

__device__ inline double atomicMinCustom(double* addr, double value) {
    double old = __longlong_as_double(atomicMin(reinterpret_cast<unsigned long long*>(addr),
                                                __double_as_longlong(value)));
    while (old > value) {
        double assumed = old;
        old = __longlong_as_double(atomicCAS(reinterpret_cast<unsigned long long*>(addr),
                                             __double_as_longlong(assumed),
                                             __double_as_longlong(value)));
        if (old == assumed) {
            break;
        }
    }
    return old;
}

static __forceinline__ __device__ int get_im_index(
    const int b, const int c, const int h, const int w,
    const size_t C, const size_t H, const size_t W)
{
  return b * C * H * W + c * H * W + h * W + w;
}

static __forceinline__ __device__ int get_2d_index(
    const int b, const int h, const int w,
    const size_t H, const size_t W)
{
  return b * H * W + h * W + w;
}

template <typename scalar_t>
__global__ void forward_warp_cuda_forward_kernel(
    int total_step,
    const scalar_t *im0,
    const scalar_t *flow,
    const scalar_t *confidence,
    const scalar_t *depth,
    scalar_t *im1,
    scalar_t *conf1,
    scalar_t *depth_buffer,
    int B, int C, int H, int W,
    bool has_conf,
    bool has_depth)
{
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_step; idx += blockDim.x * gridDim.x)
  {
    const int b = idx / (H * W);
    const int h = (idx - b * H * W) / W;
    const int w = idx % W;
    const scalar_t x = scalar_t(w) + flow[idx * 2 + 0];
    const scalar_t y = scalar_t(h) + flow[idx * 2 + 1];

    const int xn = int(::round(x));
    const int yn = int(::round(y));
    if (xn < 0 || xn >= W || yn < 0 || yn >= H) {
        continue;
    }

    const int dst_idx = get_2d_index(b, yn, xn, H, W);
    const scalar_t src_conf = has_conf ? confidence[idx] : scalar_t(1.0);
    const scalar_t src_depth = has_depth ? depth[idx] : scalar_t(1.0);

    if (has_depth) {
        scalar_t old_depth = atomicMinCustom(&depth_buffer[dst_idx], src_depth);
        if (old_depth < src_depth) {
            continue;
        }
    }

    const scalar_t *src = im0 + get_im_index(b, 0, h, w, C, H, W);
    scalar_t *dst = im1 + get_im_index(b, 0, yn, xn, C, H, W);
    for (int c = 0; c < C; ++c, src += H * W, dst += H * W) {
        *dst = *src;
    }
    if (has_conf) {
        conf1[dst_idx] = src_conf;
    }
  }
}

template <typename scalar_t>
__global__ void forward_warp_cuda_backward_kernel(
    int total_step,
    const scalar_t *grad_out,
    const scalar_t *im0,
    const scalar_t *flow,
    scalar_t *im0_grad,
    scalar_t *flow_grad,
    int B, int C, int H, int W)
{
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_step; idx += blockDim.x * gridDim.x)
  {
    const int b = idx / (H * W);
    const int h = (idx - b * H * W) / W;
    const int w = idx % W;
    const scalar_t x = scalar_t(w) + flow[idx * 2 + 0];
    const scalar_t y = scalar_t(h) + flow[idx * 2 + 1];

    const int xn = int(::round(x));
    const int yn = int(::round(y));
    if (xn < 0 || xn >= W || yn < 0 || yn >= H) {
        continue;
    }

    scalar_t *grad_p = im0_grad + get_im_index(b, 0, h, w, C, H, W);
    const scalar_t *out_p = grad_out + get_im_index(b, 0, yn, xn, C, H, W);
    for (int c = 0; c < C; ++c, grad_p += H * W, out_p += H * W) {
        *grad_p = *out_p;
    }

    // Flow gradient is zero for nearest-neighbour splat since output moves discontinuously
    flow_grad[idx * 2 + 0] = scalar_t(0);
    flow_grad[idx * 2 + 1] = scalar_t(0);
  }
}

template <typename scalar_t>
void launch_forward_warp_forward(
    int total_step,
    const scalar_t *im0,
    const scalar_t *flow,
    const scalar_t *confidence,
    const scalar_t *depth,
    scalar_t *im1,
    scalar_t *conf1,
    scalar_t *depth_buffer,
    int B, int C, int H, int W,
    bool has_conf,
    bool has_depth)
{
  const int threads = 256;
  const int blocks = (total_step + threads - 1) / threads;
  forward_warp_cuda_forward_kernel<scalar_t><<<blocks, threads>>>(
      total_step, im0, flow, confidence, depth, im1, conf1, depth_buffer, B, C, H, W, has_conf, has_depth);
}

template <typename scalar_t>
void launch_forward_warp_backward(
    int total_step,
    const scalar_t *grad_out,
    const scalar_t *im0,
    const scalar_t *flow,
    scalar_t *im0_grad,
    scalar_t *flow_grad,
    int B, int C, int H, int W)
{
  const int threads = 256;
  const int blocks = (total_step + threads - 1) / threads;
  forward_warp_cuda_backward_kernel<scalar_t><<<blocks, threads>>>(
      total_step, grad_out, im0, flow, im0_grad, flow_grad, B, C, H, W);
}

// explicit template instantiations
template void launch_forward_warp_forward<float>(
    int total_step,
    const float *im0,
    const float *flow,
    const float *confidence,
    const float *depth,
    float *im1,
    float *conf1,
    float *depth_buffer,
    int B, int C, int H, int W,
    bool has_conf,
    bool has_depth);

template void launch_forward_warp_backward<float>(
    int total_step,
    const float *grad_out,
    const float *im0,
    const float *flow,
    float *im0_grad,
    float *flow_grad,
    int B, int C, int H, int W);

template void launch_forward_warp_forward<double>(
    int total_step,
    const double *im0,
    const double *flow,
    const double *confidence,
    const double *depth,
    double *im1,
    double *conf1,
    double *depth_buffer,
    int B, int C, int H, int W,
    bool has_conf,
    bool has_depth);

template void launch_forward_warp_backward<double>(
    int total_step,
    const double *grad_out,
    const double *im0,
    const double *flow,
    double *im0_grad,
    double *flow_grad,
    int B, int C, int H, int W);
