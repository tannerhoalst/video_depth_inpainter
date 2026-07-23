cmake_minimum_required(VERSION 3.24)

# CUDA 13.2 is the validated toolkit for the PyTorch 2.13/Blackwell build.
# Keep this a cache setting so callers can select a different compatible toolkit.
if(EXISTS "/usr/local/cuda-13.2/bin/nvcc")
    set(_VIDEO_DEPTH_DEFAULT_CUDA_ROOT "/usr/local/cuda-13.2")
else()
    set(_VIDEO_DEPTH_DEFAULT_CUDA_ROOT "/usr/local/cuda")
endif()
if(EXISTS "${_VIDEO_DEPTH_DEFAULT_CUDA_ROOT}/bin/nvcc")
    set(
        VIDEO_DEPTH_CUDA_ROOT
        "${_VIDEO_DEPTH_DEFAULT_CUDA_ROOT}"
        CACHE PATH
        "CUDA toolkit root"
    )
    set(CMAKE_CUDA_COMPILER "${VIDEO_DEPTH_CUDA_ROOT}/bin/nvcc" CACHE FILEPATH "CUDA compiler")
    set(CUDA_NVCC_EXECUTABLE "${VIDEO_DEPTH_CUDA_ROOT}/bin/nvcc" CACHE FILEPATH "CUDA compiler")
    set(CUDA_TOOLKIT_ROOT_DIR "${VIDEO_DEPTH_CUDA_ROOT}" CACHE PATH "CUDA toolkit root")
    set(CUDAToolkit_ROOT "${VIDEO_DEPTH_CUDA_ROOT}" CACHE PATH "CUDA toolkit root")
endif()

# RTX 5090 / Blackwell. PyTorch wants the dotted form while CMake wants the numeric form.
if(NOT DEFINED TORCH_CUDA_ARCH_LIST OR TORCH_CUDA_ARCH_LIST STREQUAL "")
    set(TORCH_CUDA_ARCH_LIST "12.0" CACHE STRING "PyTorch CUDA architectures")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "CMake CUDA architectures")
endif()

project(video_depth_pro LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Use the project environment for direct CMake/VS Code builds. Scikit-build-core
# supplies its own interpreter explicitly, so packaging builds remain isolated.
if(
    (NOT DEFINED Python_EXECUTABLE OR Python_EXECUTABLE STREQUAL "")
    AND EXISTS "${PROJECT_SOURCE_DIR}/.venv/bin/python"
)
    set(
        Python_EXECUTABLE
        "${PROJECT_SOURCE_DIR}/.venv/bin/python"
        CACHE FILEPATH
        "Python interpreter"
    )
endif()

# 1. Find Python and PyTorch.
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

if(NOT Torch_DIR)
    execute_process(
        COMMAND
            "${Python_EXECUTABLE}"
            -c
            "import torch; print(torch.utils.cmake_prefix_path)"
        RESULT_VARIABLE _TORCH_PREFIX_RESULT
        OUTPUT_VARIABLE _TORCH_CMAKE_PREFIX
        ERROR_VARIABLE _TORCH_PREFIX_ERROR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _TORCH_PREFIX_RESULT EQUAL 0)
        message(
            FATAL_ERROR
            "Could not query PyTorch's CMake prefix using ${Python_EXECUTABLE}: "
            "${_TORCH_PREFIX_ERROR}"
        )
    endif()
    set(
        Torch_DIR
        "${_TORCH_CMAKE_PREFIX}/Torch"
        CACHE PATH
        "Directory containing TorchConfig.cmake"
        FORCE
    )
endif()

# PyTorch computes this through a Python subprocess, which is unreliable in some
# CMake frontends. Compute the same value natively for the selected toolkit.
find_library(
    _VIDEO_DEPTH_NVRTC_LIBRARY
    NAMES nvrtc
    HINTS "${CUDA_TOOLKIT_ROOT_DIR}/lib64" "${CUDAToolkit_ROOT}/lib64"
    NO_DEFAULT_PATH
    REQUIRED
)
file(SHA256 "${_VIDEO_DEPTH_NVRTC_LIBRARY}" _VIDEO_DEPTH_NVRTC_SHA256)
string(SUBSTRING "${_VIDEO_DEPTH_NVRTC_SHA256}" 0 8 CUDA_NVRTC_SHORTHASH)

# Torch's legacy CUDA integration warns whenever CMAKE_CUDA_ARCHITECTURES exists.
# Preserve the value for our target, then keep it out of Torch's configuration scope.
set(_FORWARD_WARP_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
unset(CMAKE_CUDA_ARCHITECTURES)
unset(CMAKE_CUDA_ARCHITECTURES CACHE)

# PyTorch wheels enable Kineto in TorchConfig but do not ship its optional
# static library. Use a removable sentinel to avoid the package's spurious warning.
set(kineto_LIBRARY "_VIDEO_DEPTH_OPTIONAL_KINETO" CACHE STRING "Optional Kineto library")
find_package(Torch REQUIRED CONFIG)
list(REMOVE_ITEM TORCH_LIBRARIES "_VIDEO_DEPTH_OPTIONAL_KINETO")
find_library(
    TORCH_PYTHON_LIBRARY
    NAMES torch_python
    PATHS "${TORCH_INSTALL_PREFIX}/lib"
    NO_DEFAULT_PATH
    REQUIRED
)

# 2. Define the CUDA extension module
Python_add_library(spherical_splat_cuda MODULE
    src/warping/cuda/spherical_splat_cuda.cpp
    src/warping/cuda/spherical_splat_cuda_kernel.cu
    WITH_SOABI
)
target_compile_features(spherical_splat_cuda PRIVATE cxx_std_20 cuda_std_20)

# 3. Configure includes and libraries
target_include_directories(spherical_splat_cuda PRIVATE
    "${PROJECT_SOURCE_DIR}/src/warping/cuda"
    ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(spherical_splat_cuda PRIVATE
    ${TORCH_LIBRARIES}
    ${TORCH_PYTHON_LIBRARY}
)

# 4. Apply PyTorch-specific definitions and flags
target_compile_definitions(spherical_splat_cuda PRIVATE TORCH_EXTENSION_NAME=spherical_splat_cuda)

if(TORCH_CXX_FLAGS)
    separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(spherical_splat_cuda PRIVATE ${TORCH_CXX_FLAGS_LIST})
endif()

target_compile_options(spherical_splat_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)
set_property(
    TARGET spherical_splat_cuda
    PROPERTY CUDA_ARCHITECTURES "${_FORWARD_WARP_CUDA_ARCHITECTURES}"
)

# 5. Install to the correct relative path in the wheel
install(TARGETS spherical_splat_cuda DESTINATION warping)
