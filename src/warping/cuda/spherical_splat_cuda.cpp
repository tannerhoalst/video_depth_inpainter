#include <torch/extension.h>

#include <limits>
#include <vector>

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
    float relative_tolerance);

std::vector<at::Tensor> spherical_splat_forward(
    const at::Tensor& source_values,
    const at::Tensor& source_confidence,
    const at::Tensor& source_edge,
    const at::Tensor& source_pixels,
    const at::Tensor& atlas_pixels,
    const at::Tensor& target_range,
    const at::Tensor& valid,
    int64_t face_size,
    double splat_radius,
    double splat_sigma,
    double edge_threshold,
    double edge_radius_scale,
    double minimum_weight,
    double absolute_tolerance,
    double relative_tolerance) {
    TORCH_CHECK(source_values.is_cuda(), "source_values must be CUDA-resident");
    TORCH_CHECK(source_values.scalar_type() == at::kFloat, "geometry and values must be float32");
    TORCH_CHECK(source_values.dim() == 3, "source_values must have shape [B,N,C]");
    TORCH_CHECK(atlas_pixels.dim() == 4 && atlas_pixels.size(3) == 2,
                "atlas_pixels must have shape [B,F,N,2]");
    TORCH_CHECK(target_range.sizes() == atlas_pixels.sizes().slice(0, 3),
                "target_range must have shape [B,F,N]");
    TORCH_CHECK(valid.sizes() == target_range.sizes(), "valid must match target_range");
    TORCH_CHECK(source_pixels.dim() == 3 && source_pixels.size(2) == 2,
                "source_pixels must have shape [B,N,2]");
    TORCH_CHECK(face_size > 0, "face_size must be positive");
    TORCH_CHECK(source_values.is_contiguous() && source_confidence.is_contiguous() &&
                    source_edge.is_contiguous() && source_pixels.is_contiguous() &&
                    atlas_pixels.is_contiguous() && target_range.is_contiguous() &&
                    valid.is_contiguous(),
                "all spherical splat inputs must be contiguous");

    const auto batch = source_values.size(0);
    const auto faces = atlas_pixels.size(1);
    const auto channels = source_values.size(2);
    const auto output_count = batch * faces * face_size * face_size;
    auto options = source_values.options();
    auto minimum_range = at::full({output_count}, std::numeric_limits<float>::infinity(), options);
    auto maximum_range = at::full({output_count}, -std::numeric_limits<float>::infinity(), options);
    auto denominator = at::zeros({output_count}, options);
    auto numerator = at::zeros({output_count, channels}, options);
    auto confidence_sum = at::zeros({output_count}, options);
    auto edge_sum = at::zeros({output_count}, options);
    auto source_uv_sum = at::zeros({output_count, 2}, options);
    auto contribution_count = at::zeros({output_count}, options);

    launch_spherical_splat_cuda(
        source_values, source_confidence, source_edge, source_pixels, atlas_pixels,
        target_range, valid, minimum_range, maximum_range, denominator, numerator,
        confidence_sum, edge_sum, source_uv_sum, contribution_count,
        static_cast<int>(face_size), static_cast<float>(splat_radius),
        static_cast<float>(splat_sigma), static_cast<float>(edge_threshold),
        static_cast<float>(edge_radius_scale), static_cast<float>(minimum_weight),
        static_cast<float>(absolute_tolerance), static_cast<float>(relative_tolerance));
    return {minimum_range, maximum_range, denominator, numerator, confidence_sum,
            edge_sum, source_uv_sum, contribution_count};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &spherical_splat_forward, "Two-pass spherical EWA splat (CUDA)");
}
