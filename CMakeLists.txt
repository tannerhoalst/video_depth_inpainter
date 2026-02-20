cmake_minimum_required(VERSION 3.24)

project(video_depth_pro LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Prefer a project-local virtualenv interpreter unless the caller already set Python_EXECUTABLE.
if(NOT DEFINED Python_EXECUTABLE OR Python_EXECUTABLE STREQUAL "")
    set(_PROJECT_VENV_PYTHON "${CMAKE_SOURCE_DIR}/.venv/bin/python")
    if(EXISTS "${_PROJECT_VENV_PYTHON}")
        set(Python_EXECUTABLE "${_PROJECT_VENV_PYTHON}" CACHE FILEPATH "Python interpreter for the build" FORCE)
    elseif(DEFINED ENV{VIRTUAL_ENV} AND EXISTS "$ENV{VIRTUAL_ENV}/bin/python")
        set(Python_EXECUTABLE "$ENV{VIRTUAL_ENV}/bin/python" CACHE FILEPATH "Python interpreter for the build" FORCE)
    endif()
endif()

# 1. Find Python with explicit Module support
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# 2. Configure Torch CUDA arch list before Torch's CMake files are loaded.
# Torch ignores CMAKE_CUDA_ARCHITECTURES and warns if it is set.
set(_USER_CMAKE_CUDA_ARCHITECTURES "")
if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(_USER_CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()

if(NOT DEFINED TORCH_CUDA_ARCH_LIST AND "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
    if(_USER_CMAKE_CUDA_ARCHITECTURES)
        set(_TORCH_ARCH_FROM_CMAKE "")
        foreach(_arch IN LISTS _USER_CMAKE_CUDA_ARCHITECTURES)
            string(REGEX MATCH "^[0-9]+" _arch_digits "${_arch}")
            if(_arch_digits)
                string(LENGTH "${_arch_digits}" _arch_len)
                if(_arch_len EQUAL 1)
                    list(APPEND _TORCH_ARCH_FROM_CMAKE "${_arch_digits}.0")
                elseif(_arch_len EQUAL 2)
                    string(SUBSTRING "${_arch_digits}" 0 1 _major)
                    string(SUBSTRING "${_arch_digits}" 1 1 _minor)
                    list(APPEND _TORCH_ARCH_FROM_CMAKE "${_major}.${_minor}")
                elseif(_arch_len EQUAL 3)
                    string(SUBSTRING "${_arch_digits}" 0 2 _major)
                    string(SUBSTRING "${_arch_digits}" 2 1 _minor)
                    list(APPEND _TORCH_ARCH_FROM_CMAKE "${_major}.${_minor}")
                endif()
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _TORCH_ARCH_FROM_CMAKE)
        if(_TORCH_ARCH_FROM_CMAKE)
            list(JOIN _TORCH_ARCH_FROM_CMAKE ";" _TORCH_ARCH_FROM_CMAKE_JOINED)
            set(TORCH_CUDA_ARCH_LIST "${_TORCH_ARCH_FROM_CMAKE_JOINED}" CACHE STRING "Torch CUDA architectures" FORCE)
        endif()
    endif()
endif()

if(NOT DEFINED TORCH_CUDA_ARCH_LIST AND "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import torch; caps=sorted({f'{m}.{n}' for i in range(torch.cuda.device_count()) for (m,n) in [torch.cuda.get_device_capability(i)]}) if torch.cuda.is_available() else []; print(';'.join(caps))"
        RESULT_VARIABLE _TORCH_ARCH_PROBE_RESULT
        OUTPUT_VARIABLE _TORCH_ARCH_FROM_PYTHON
        ERROR_VARIABLE _TORCH_ARCH_PROBE_ERROR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(_TORCH_ARCH_PROBE_RESULT EQUAL 0 AND _TORCH_ARCH_FROM_PYTHON)
        set(TORCH_CUDA_ARCH_LIST "${_TORCH_ARCH_FROM_PYTHON}" CACHE STRING "Torch CUDA architectures" FORCE)
    endif()
endif()

if(NOT DEFINED TORCH_CUDA_ARCH_LIST AND "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits
        RESULT_VARIABLE _NVSMI_ARCH_PROBE_RESULT
        OUTPUT_VARIABLE _TORCH_ARCH_FROM_NVSMI_RAW
        ERROR_VARIABLE _NVSMI_ARCH_PROBE_ERROR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(_NVSMI_ARCH_PROBE_RESULT EQUAL 0 AND _TORCH_ARCH_FROM_NVSMI_RAW)
        string(REPLACE "\n" ";" _TORCH_ARCH_FROM_NVSMI_LIST "${_TORCH_ARCH_FROM_NVSMI_RAW}")
        set(_TORCH_ARCH_FROM_NVSMI "")
        foreach(_nvsmi_arch IN LISTS _TORCH_ARCH_FROM_NVSMI_LIST)
            string(STRIP "${_nvsmi_arch}" _nvsmi_arch)
            if(_nvsmi_arch)
                list(APPEND _TORCH_ARCH_FROM_NVSMI "${_nvsmi_arch}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _TORCH_ARCH_FROM_NVSMI)
        if(_TORCH_ARCH_FROM_NVSMI)
            list(JOIN _TORCH_ARCH_FROM_NVSMI ";" _TORCH_ARCH_FROM_NVSMI_JOINED)
            set(TORCH_CUDA_ARCH_LIST "${_TORCH_ARCH_FROM_NVSMI_JOINED}" CACHE STRING "Torch CUDA architectures" FORCE)
        endif()
    endif()
endif()

if(NOT DEFINED TORCH_CUDA_ARCH_LIST AND "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
    set(TORCH_CUDA_ARCH_LIST "12.0" CACHE STRING "Torch CUDA architectures" FORCE)
endif()

if(DEFINED TORCH_CUDA_ARCH_LIST AND NOT TORCH_CUDA_ARCH_LIST STREQUAL "")
    set(ENV{TORCH_CUDA_ARCH_LIST} "${TORCH_CUDA_ARCH_LIST}")
    message(STATUS "Using TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}")
endif()

unset(CMAKE_CUDA_ARCHITECTURES)
unset(CMAKE_CUDA_ARCHITECTURES CACHE)

# 2. Find Torch FIRST so it can help guide CUDA flags if needed
# (scikit-build-core adds site-packages to CMAKE_PREFIX_PATH automatically,
# but manual discovery is still a robust fallback for PyTorch)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    RESULT_VARIABLE _TORCH_PROBE_RESULT
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    ERROR_VARIABLE _TORCH_PROBE_ERROR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
)
if(_TORCH_PROBE_RESULT EQUAL 0 AND TORCH_CMAKE_PREFIX)
    list(PREPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")

    if(NOT Torch_DIR AND EXISTS "${TORCH_CMAKE_PREFIX}/Torch/TorchConfig.cmake")
        set(Torch_DIR "${TORCH_CMAKE_PREFIX}/Torch" CACHE PATH "Path to TorchConfig.cmake")
    endif()

    # Some Torch wheels do not package libkineto, but TorchConfig still probes it and warns.
    # Pre-seed kineto_LIBRARY to an existing Torch shared lib to keep configure output clean.
    set(_TORCH_LIB_DIR "${TORCH_CMAKE_PREFIX}/../../lib")
    if(NOT EXISTS "${_TORCH_LIB_DIR}/libkineto.a" AND NOT EXISTS "${_TORCH_LIB_DIR}/libkineto${CMAKE_SHARED_LIBRARY_SUFFIX}")
        set(_KINETO_FALLBACK_LIBRARY "${_TORCH_LIB_DIR}/libc10${CMAKE_SHARED_LIBRARY_SUFFIX}")
        if(EXISTS "${_KINETO_FALLBACK_LIBRARY}")
            set(kineto_LIBRARY "${_KINETO_FALLBACK_LIBRARY}")
        endif()
    endif()
else()
    message(STATUS "Torch prefix probe failed for Python interpreter: ${Python_EXECUTABLE}")
    if(_TORCH_PROBE_ERROR)
        message(STATUS "Torch probe error: ${_TORCH_PROBE_ERROR}")
    endif()
endif()

find_package(Torch REQUIRED CONFIG)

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

set(_CUDA_ARCHITECTURES_FOR_TARGET "")
if(_USER_CMAKE_CUDA_ARCHITECTURES)
    set(_CUDA_ARCHITECTURES_FOR_TARGET "${_USER_CMAKE_CUDA_ARCHITECTURES}")
elseif(DEFINED TORCH_CUDA_ARCH_LIST AND NOT TORCH_CUDA_ARCH_LIST STREQUAL "")
    foreach(_torch_arch IN LISTS TORCH_CUDA_ARCH_LIST)
        string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" _torch_arch_match "${_torch_arch}")
        if(_torch_arch_match)
            set(_major "${CMAKE_MATCH_1}")
            set(_minor "${CMAKE_MATCH_2}")
            math(EXPR _arch_numeric "${_major} * 10 + ${_minor}")
            list(APPEND _CUDA_ARCHITECTURES_FOR_TARGET "${_arch_numeric}")
        endif()
    endforeach()
endif()

if(_CUDA_ARCHITECTURES_FOR_TARGET)
    list(REMOVE_DUPLICATES _CUDA_ARCHITECTURES_FOR_TARGET)
    set_property(TARGET forward_warp_cuda PROPERTY CUDA_ARCHITECTURES "${_CUDA_ARCHITECTURES_FOR_TARGET}")
endif()

# 5. Handle ABI compatibility
if (DEFINED TORCH_CXX11_ABI)
    target_compile_definitions(forward_warp_cuda PRIVATE
        _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}
    )
endif()

# 6. CRITICAL FIX: Install to a relative path, NOT Python_SITEARCH
# "." installs into the root of the wheel (or package directory if configured)
install(TARGETS forward_warp_cuda DESTINATION warping)
