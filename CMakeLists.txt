cmake_minimum_required(VERSION 3.24)

project(video_depth_pro LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 1. Find Python with explicit Module support
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# 2. Find Torch FIRST so it can help guide CUDA flags if needed
# (scikit-build-core adds site-packages to CMAKE_PREFIX_PATH automatically,
# but manual discovery is still a robust fallback for PyTorch)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
find_package(Torch REQUIRED)

# 3. Handle CUDA Architectures (CRITICAL for PyTorch)
# If the user didn't provide CMAKE_CUDA_ARCHITECTURES, default to PyTorch's list
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native") # Or parse TORCH_CUDA_ARCH_LIST env var if needed
endif()

# 4. Use Python_add_library (Standard CMake)
# This automatically handles the .so/.pyd suffixes and linking to Python::Module
Python_add_library(forward_warp_cuda MODULE
    src/warping/cuda/forward_warp_cuda.cpp
    src/warping/cuda/forward_warp_cuda_kernel.cu
    WITH_SOABI
)

target_include_directories(forward_warp_cuda PRIVATE
    "${PROJECT_SOURCE_DIR}/src/warping/cuda"
    ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(forward_warp_cuda PRIVATE
    ${TORCH_LIBRARIES}
    # Python::Module is linked automatically by Python_add_library, but adding it explicitly is safe
)

target_compile_definitions(forward_warp_cuda PRIVATE TORCH_EXTENSION_NAME=forward_warp_cuda)

if (TORCH_CXX_FLAGS)
    separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(forward_warp_cuda PRIVATE ${TORCH_CXX_FLAGS_LIST})
endif()

target_compile_options(forward_warp_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)

# 5. Handle ABI compatibility
if (DEFINED TORCH_CXX11_ABI)
    target_compile_definitions(forward_warp_cuda PRIVATE
        _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
    )
endif()

# 6. CRITICAL FIX: Install to a relative path, NOT Python_SITEARCH
# "." installs into the root of the wheel (or package directory if configured)
install(TARGETS forward_warp_cuda DESTINATION warping)
