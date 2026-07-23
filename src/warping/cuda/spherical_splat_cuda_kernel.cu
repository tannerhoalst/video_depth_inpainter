#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace {

__device__ inline void atomic_min_positive(float* address, float value) {
    atomicMin(reinterpret_cast<int*>(address), __float_as_int(value));
}

__device__ inline void atomic_max_positive(float* address, float value) {
    atomicMax(reinterpret_cast<int*>(address), __float_as_int(value));
}

__device__ inline bool splat_candidate(
    float u,
    float v,
    float edge,
    int offset_x,
    int offset_y,
    int face_size,
    float radius,
    float sigma,
    float edge_threshold,
    float edge_radius_scale,
    float minimum_weight,
    int& target_x,
    int& target_y,
    float& weight) {
    target_x = static_cast<int>(floorf(u)) + offset_x;
    target_y = static_cast<int>(floorf(v)) + offset_y;
    if (target_x < 0 || target_x >= face_size || target_y < 0 || target_y >= face_size) {
        return false;
    }
    const float scale = edge >= edge_threshold ? edge_radius_scale : 1.0F;
    const float effective_radius = radius * scale;
    const float effective_sigma = sigma * fmaxf(scale, 0.35F);
    const float delta_x = u - static_cast<float>(target_x);
    const float delta_y = v - static_cast<float>(target_y);
    const float distance_squared = delta_x * delta_x + delta_y * delta_y;
    if (distance_squared > effective_radius * effective_radius) {
        return false;
    }
    weight = __expf(-0.5F * distance_squared / (effective_sigma * effective_sigma));
    return weight >= minimum_weight;
}

__global__ void nearest_range_kernel(
    const float* atlas_pixels,
    const float* target_range,
    const bool* valid,
    const float* source_edge,
    float* minimum_range,
    float* maximum_range,
    int mappings,
    int sources,
    int faces,
    int face_size,
    int bound,
    float radius,
    float sigma,
    float edge_threshold,
    float edge_radius_scale,
    float minimum_weight) {
    for (int mapping = blockIdx.x * blockDim.x + threadIdx.x;
         mapping < mappings;
         mapping += blockDim.x * gridDim.x) {
        if (!valid[mapping]) {
            continue;
        }
        const int source = mapping % sources;
        const int plane = mapping / sources;
        const int batch = plane / faces;
        const float u = atlas_pixels[mapping * 2];
        const float v = atlas_pixels[mapping * 2 + 1];
        const float range = target_range[mapping];
        const float edge = source_edge[batch * sources + source];
        for (int oy = -bound + 1; oy <= bound; ++oy) {
            for (int ox = -bound + 1; ox <= bound; ++ox) {
                int x;
                int y;
                float weight;
                if (!splat_candidate(u, v, edge, ox, oy, face_size, radius, sigma,
                                     edge_threshold, edge_radius_scale, minimum_weight,
                                     x, y, weight)) {
                    continue;
                }
                const int target = plane * face_size * face_size + y * face_size + x;
                atomic_min_positive(minimum_range + target, range);
                atomic_max_positive(maximum_range + target, range);
            }
        }
    }
}

__global__ void visible_accumulation_kernel(
    const float* source_values,
    const float* source_confidence,
    const float* source_edge,
    const float* source_pixels,
    const float* atlas_pixels,
    const float* target_range,
    const bool* valid,
    const float* minimum_range,
    float* denominator,
    float* numerator,
    float* confidence_sum,
    float* edge_sum,
    float* source_uv_sum,
    float* contribution_count,
    int mappings,
    int sources,
    int faces,
    int channels,
    int face_size,
    int bound,
    float radius,
    float sigma,
    float edge_threshold,
    float edge_radius_scale,
    float minimum_weight,
    float absolute_tolerance,
    float relative_tolerance) {
    for (int mapping = blockIdx.x * blockDim.x + threadIdx.x;
         mapping < mappings;
         mapping += blockDim.x * gridDim.x) {
        if (!valid[mapping]) {
            continue;
        }
        const int source = mapping % sources;
        const int plane = mapping / sources;
        const int batch = plane / faces;
        const int source_index = batch * sources + source;
        const float u = atlas_pixels[mapping * 2];
        const float v = atlas_pixels[mapping * 2 + 1];
        const float range = target_range[mapping];
        const float edge = source_edge[source_index];
        for (int oy = -bound + 1; oy <= bound; ++oy) {
            for (int ox = -bound + 1; ox <= bound; ++ox) {
                int x;
                int y;
                float weight;
                if (!splat_candidate(u, v, edge, ox, oy, face_size, radius, sigma,
                                     edge_threshold, edge_radius_scale, minimum_weight,
                                     x, y, weight)) {
                    continue;
                }
                const int target = plane * face_size * face_size + y * face_size + x;
                const float nearest = minimum_range[target];
                if (range > nearest + absolute_tolerance + relative_tolerance * nearest) {
                    continue;
                }
                atomicAdd(denominator + target, weight);
                atomicAdd(confidence_sum + target, source_confidence[source_index] * weight);
                atomicAdd(edge_sum + target, edge * weight);
                atomicAdd(source_uv_sum + target * 2, source_pixels[source_index * 2] * weight);
                atomicAdd(source_uv_sum + target * 2 + 1,
                          source_pixels[source_index * 2 + 1] * weight);
                atomicAdd(contribution_count + target, 1.0F);
                for (int channel = 0; channel < channels; ++channel) {
                    atomicAdd(numerator + target * channels + channel,
                              source_values[source_index * channels + channel] * weight);
                }
            }
        }
    }
}

}  // namespace

void launch_spherical_splat_cuda(
    const at::Tensor& source_values,
    const at::Tensor& source_confidence,
    const at::Tensor& source_edge,
    const at::Tensor& source_pixels,
    const at::Tensor& atlas_pixels,
    const at::Tensor& target_range,
    const at::Tensor& valid,
    at::Tensor& minimum_range,
    at::Tensor& maximum_range,
    at::Tensor& denominator,
    at::Tensor& numerator,
    at::Tensor& confidence_sum,
    at::Tensor& edge_sum,
    at::Tensor& source_uv_sum,
    at::Tensor& contribution_count,
    int face_size,
    float splat_radius,
    float splat_sigma,
    float edge_threshold,
    float edge_radius_scale,
    float minimum_weight,
    float absolute_tolerance,
    float relative_tolerance) {
    const c10::cuda::CUDAGuard device_guard(source_values.device());
    const int batch = static_cast<int>(source_values.size(0));
    const int sources = static_cast<int>(source_values.size(1));
    const int channels = static_cast<int>(source_values.size(2));
    const int faces = static_cast<int>(atlas_pixels.size(1));
    const int mappings = batch * faces * sources;
    const int threads = 256;
    const int blocks = std::min((mappings + threads - 1) / threads, 65535);
    const int bound = static_cast<int>(ceilf(splat_radius));
    const auto stream = at::cuda::getCurrentCUDAStream();
    nearest_range_kernel<<<blocks, threads, 0, stream>>>(
        atlas_pixels.data_ptr<float>(), target_range.data_ptr<float>(), valid.data_ptr<bool>(),
        source_edge.data_ptr<float>(), minimum_range.data_ptr<float>(),
        maximum_range.data_ptr<float>(), mappings, sources, faces, face_size, bound,
        splat_radius, splat_sigma, edge_threshold, edge_radius_scale, minimum_weight);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    visible_accumulation_kernel<<<blocks, threads, 0, stream>>>(
        source_values.data_ptr<float>(), source_confidence.data_ptr<float>(),
        source_edge.data_ptr<float>(), source_pixels.data_ptr<float>(),
        atlas_pixels.data_ptr<float>(), target_range.data_ptr<float>(), valid.data_ptr<bool>(),
        minimum_range.data_ptr<float>(), denominator.data_ptr<float>(), numerator.data_ptr<float>(),
        confidence_sum.data_ptr<float>(), edge_sum.data_ptr<float>(), source_uv_sum.data_ptr<float>(),
        contribution_count.data_ptr<float>(), mappings, sources, faces, channels, face_size, bound,
        splat_radius, splat_sigma, edge_threshold, edge_radius_scale, minimum_weight,
        absolute_tolerance, relative_tolerance);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
