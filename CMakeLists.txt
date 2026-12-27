cmake_minimum_required(VERSION 3.24)
project(dory2-strix-halo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(D2S_HIP "Build with AMD ROCm/HIP backend for Strix Halo (gfx1151)" ON)
option(D2S_BUILD_TESTS "Build unit and integration tests" ON)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(D2S_CPU_ARCH "x86-64-v3" CACHE STRING "Host CPU -march= target")
else()
    set(D2S_CPU_ARCH "" CACHE STRING "Host CPU -march= target")
endif()

set(D2S_CXX_ARCH_FLAGS "")
if(D2S_CPU_ARCH)
    set(D2S_CXX_ARCH_FLAGS "-march=${D2S_CPU_ARCH}")
endif()

if(D2S_HIP)
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(D2S_HIP_ARCH "gfx1151" CACHE STRING "ROCm GPU offload arch (Strix Halo Radeon 8060S)")
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "${D2S_HIP_ARCH}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "/opt/rocm" "/opt/rocm/hip")
    find_package(hip REQUIRED)
    find_package(hipblaslt REQUIRED)
    find_package(rocblas QUIET)
endif()

find_package(Threads REQUIRED)

set(D2S_CORE_SOURCES
    src/config.cpp
    src/safetensors.cpp
    src/tokenizer.cpp
    src/kv_cache.cpp
    src/lora.cpp
    src/scheduler.cpp
    src/engine_mock.cpp
)

if(D2S_HIP)
    list(APPEND D2S_CORE_SOURCES
        src/hip_blas.cpp
        src/model_hip.cpp
        src/http_server.cpp
        src/train_blas.cpp
        src/train_lora.cpp
        src/trainer.cpp
        kernels/train_loss_optim.hip
        kernels/train_ops.hip
        kernels/train_attn_bwd.hip
        kernels/train_gdp_bwd.hip
        kernels/dory2_ops.hip
        kernels/gdp_prefill_chunked.hip
        kernels/q8_ops.hip
        kernels/q4h_kv_ops.hip
        kernels/sparse_mlp_ops.hip
        kernels/q5h_ops.hip
        kernels/lora_ops.hip
    )
endif()

add_library(d2s_core STATIC ${D2S_CORE_SOURCES})
target_include_directories(d2s_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(d2s_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

if(D2S_HIP)
    target_compile_definitions(d2s_core PUBLIC D2S_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
    target_link_libraries(d2s_core PUBLIC hip::host roc::hipblaslt)
    target_compile_definitions(d2s_core PUBLIC D2S_HAS_HIPBLASLT=1)
    if(rocblas_FOUND)
        target_link_libraries(d2s_core PUBLIC roc::rocblas)
        target_compile_definitions(d2s_core PUBLIC D2S_HAS_ROCBLAS=1)
    endif()
    target_compile_options(d2s_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 ${D2S_CXX_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:HIP>:-O3 --offload-arch=${D2S_HIP_ARCH} -Wno-unused-parameter>
    )
else()
    target_compile_definitions(d2s_core PUBLIC D2S_USE_HIP=0)
    target_compile_options(d2s_core PRIVATE -O2 ${D2S_CXX_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter)
endif()

add_executable(d2s-server src/main.cpp)
target_link_libraries(d2s-server PRIVATE d2s_core)

if(D2S_HIP)
    add_executable(d2s-gradcheck src/train_gradcheck.cpp)
    target_link_libraries(d2s-gradcheck PRIVATE d2s_core)
    add_executable(d2s-train src/train_main.cpp)
    target_link_libraries(d2s-train PRIVATE d2s_core)
endif()

if(D2S_BUILD_TESTS)
    enable_testing()
    add_executable(d2s-tests tests/test_main.cpp)
    target_link_libraries(d2s-tests PRIVATE d2s_core)
    add_test(NAME d2s_unit_tests COMMAND d2s-tests)
endif()

if(D2S_HIP AND D2S_BUILD_TESTS)
    add_executable(d2s-short-answers tests/short_answers.cpp)
    target_link_libraries(d2s-short-answers PRIVATE d2s_core)
endif()
