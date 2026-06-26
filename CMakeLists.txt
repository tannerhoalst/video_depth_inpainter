cmake_minimum_required(VERSION 3.24)

# Safely default to the host's GPU architecture if none is provided
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "Fallback architecture" FORCE)
endif()

project(video_depth_pro LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Find Python and PyTorch
# scikit-build-core automatically injects the correct paths so CMake finds these instantly
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(Torch REQUIRED CONFIG)

# 2. Define the CUDA extension module
Python_add_library(forward_warp_cuda MODULE
    src/warping/cuda/forward_warp_cuda.cpp
    src/warping/cuda/forward_warp_cuda_kernel.cu
    WITH_SOABI
)

# 3. Configure includes and libraries
target_include_directories(forward_warp_cuda PRIVATE
    "${PROJECT_SOURCE_DIR}/src/warping/cuda"
    ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(forward_warp_cuda PRIVATE
    ${TORCH_LIBRARIES}
)

# 4. Apply PyTorch-specific definitions and flags
target_compile_definitions(forward_warp_cuda PRIVATE TORCH_EXTENSION_NAME=forward_warp_cuda)

if(TORCH_CXX_FLAGS)
    separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(forward_warp_cuda PRIVATE ${TORCH_CXX_FLAGS_LIST})
endif()

target_compile_options(forward_warp_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)

# 5. Install to the correct relative path in the wheel
install(TARGETS forward_warp_cuda DESTINATION warping)