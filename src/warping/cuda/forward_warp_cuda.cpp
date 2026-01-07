// cuda/forward_warp_cuda.cpp
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>
#include <limits>
#include "forward_warp.h"

// Declare the launcher functions from the .cu file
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
    bool has_depth);

template <typename scalar_t>
void launch_forward_warp_backward(
    int total_step,
    const scalar_t *grad_out,
    const scalar_t *im0,
    const scalar_t *flow,
    scalar_t *im0_grad,
    scalar_t *flow_grad,
    int B, int C, int H, int W);

// Forward function exposed to Python
std::vector<at::Tensor> forward_warp_cuda_forward_interface(
    const at::Tensor &im0,
    const at::Tensor &flow,
    const at::optional<at::Tensor> &confidence,
    const at::optional<at::Tensor> &depth)
{
    TORCH_CHECK(im0.is_cuda(), "Input tensor 'im0' must be a CUDA tensor");
    TORCH_CHECK(flow.is_cuda(), "Input tensor 'flow' must be a CUDA tensor");
    TORCH_CHECK(im0.is_contiguous(), "Input tensor 'im0' must be contiguous");
    TORCH_CHECK(flow.is_contiguous(), "Input tensor 'flow' must be contiguous");

    auto im1 = at::empty_like(im0);
    im1.zero_();

    const int B = im0.size(0);
    const int C = im0.size(1);
    const int H = im0.size(2);
    const int W = im0.size(3);
    const int total_elements = B * H * W;

    at::Tensor conf1;
    at::Tensor depth_buffer;
    const bool has_conf = confidence.has_value();
    const bool has_depth = depth.has_value();

    if (has_conf) {
        conf1 = at::zeros({B, H, W}, im0.options().dtype(im0.scalar_type()));
    }
    if (has_depth) {
        depth_buffer = at::full({B, H, W}, std::numeric_limits<float>::infinity(),
                                im0.options().dtype(im0.scalar_type()));
    }

    AT_DISPATCH_FLOATING_TYPES(im0.scalar_type(), "forward_warp_forward", [&] {
        launch_forward_warp_forward<scalar_t>(
            total_elements,
            im0.data_ptr<scalar_t>(),
            flow.data_ptr<scalar_t>(),
            has_conf ? confidence->data_ptr<scalar_t>() : nullptr,
            has_depth ? depth->data_ptr<scalar_t>() : nullptr,
            im1.data_ptr<scalar_t>(),
            has_conf ? conf1.data_ptr<scalar_t>() : nullptr,
            has_depth ? depth_buffer.data_ptr<scalar_t>() : nullptr,
            B, C, H, W,
            has_conf,
            has_depth);
    });

    std::vector<at::Tensor> outputs = {im1};
    if (has_conf) outputs.push_back(conf1);
    if (has_depth) outputs.push_back(depth_buffer);
    return outputs;
}

// Backward function exposed to Python
std::vector<at::Tensor> forward_warp_cuda_backward_interface(
    const at::Tensor &grad_output,
    const at::Tensor &im0,
    const at::Tensor &flow)
{
    TORCH_CHECK(grad_output.is_cuda(), "Input tensor 'grad_output' must be a CUDA tensor");
    TORCH_CHECK(im0.is_cuda(), "Input tensor 'im0' must be a CUDA tensor");
    TORCH_CHECK(flow.is_cuda(), "Input tensor 'flow' must be a CUDA tensor");
    TORCH_CHECK(grad_output.is_contiguous(), "Input tensor 'grad_output' must be contiguous");
    TORCH_CHECK(im0.is_contiguous(), "Input tensor 'im0' must be contiguous");
    TORCH_CHECK(flow.is_contiguous(), "Input tensor 'flow' must be contiguous");

    auto im0_grad = at::zeros_like(im0);
    auto flow_grad = at::zeros_like(flow);

    const int B = im0.size(0);
    const int C = im0.size(1);
    const int H = im0.size(2);
    const int W = im0.size(3);
    const int total_elements = B * H * W;

    AT_DISPATCH_FLOATING_TYPES(grad_output.scalar_type(), "forward_warp_backward", [&] {
        launch_forward_warp_backward<scalar_t>(
            total_elements,
            grad_output.data_ptr<scalar_t>(),
            im0.data_ptr<scalar_t>(),
            flow.data_ptr<scalar_t>(),
            im0_grad.data_ptr<scalar_t>(),
            flow_grad.data_ptr<scalar_t>(),
            B, C, H, W);
    });

    return {im0_grad, flow_grad};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("forward", &forward_warp_cuda_forward_interface, "Forward warp (CUDA)",
          py::arg("im0"), py::arg("flow"),
          py::arg("confidence") = py::none(),
          py::arg("depth") = py::none());
    m.def("backward", &forward_warp_cuda_backward_interface, "Backward warp (CUDA)");
}
