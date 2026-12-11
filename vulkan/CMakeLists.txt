# Strata on Vulkan GPUs - the engine's Vulkan backend (vulkan/, the BC-250 port).
#
# The shape is sycl/'s, not hip_compat's: this is its own project that takes the engine's host sources from ../src
# and carries Vulkan-migrated device code beside them, so upstream's CUDA and HIP trees stay byte-for-byte.
# A `.cu` becomes `vulkan/src/kernels/<name>.comp` (GLSL, compiled to SPIR-V at build time by glslc) plus a host
# launcher `vulkan/src/kernels/<name>.vk.cpp` implementing the SAME include/strata/kernels/<name>.hpp contract.
# The CUDA runtime calls in ../src's host files (cudaMalloc/cudaMemcpy/streams/events) resolve against
# vulkan/include/strata/vulkan_compat/ on the include path, the way include/strata/platform/hip_compat/ maps them
# to HIP.
#
#   cmake -S vulkan -B build-vulkan && cmake --build build-vulkan && ctest --build-dir build-vulkan
#
# It needs: a Vulkan loader + headers (libvulkan, vulkan-headers), glslc (SPIRV-Tools), a C++20 compiler, and a
# device whose driver exposes VK_KHR_shader_integer_dot_product and VK_EXT_subgroup_size_control (the BC-250's
# RADV GFX1013 does; both are executed and asserted by vk_device_probe).
cmake_minimum_required(VERSION 3.24)
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../CMakeLists.txt _strata_proj REGEX "^project\\(strata VERSION [0-9.]+")
string(REGEX MATCH "VERSION ([0-9.]+)" _m "${_strata_proj}")
if(CMAKE_MATCH_1)
  set(STRATA_VK_VERSION ${CMAKE_MATCH_1})
else()
  set(STRATA_VK_VERSION 0.1.45)
endif()
project(strata_vulkan VERSION ${STRATA_VK_VERSION} LANGUAGES C CXX)
set(STRATA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")

find_package(Vulkan REQUIRED)
# a bare `python3` on Windows is the Microsoft Store alias, not an interpreter
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Front-end selection: the kernels' .comp files compile to .spv next to the build tree and are embedded into
# strata_vk_kernels as a byte array by vulkan/tools/embed_spv.py (no downloads). We prefer a VENDORED glslang
# build if one exists (the llama.cpp fork at third_party/llama.cpp was expected to carry thirdparty/glslang; it
# does not — its .gitmodules is empty and no gitlinks are tracked, so it cannot be `submodule update`d; see
# vulkan/PORT-NOTES.md). Failing that, the system glslc. Both are driven through tools/vk-glslc.sh, a shim that
# accepts the glslc-style invocation and translates to glslangValidator's CLI when that front-end is selected.
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/spv)
find_program(GLSLANG_VENDORED NAMES glslangValidator PATHS "$ENV{HOME}/build-glslang/glslang" NO_DEFAULT_PATH)
find_program(GLSLC NAMES glslc glslc.bat PATHS /usr/bin /usr/local/bin ENV PATH)
if(GLSLANG_VENDORED)
  set(GLSLC_TOOL ${GLSLANG_VENDORED})
  set(GLSLC_MODE glslang)
  message(STATUS "vk kernel compiler: vendored glslangValidator ${GLSLANG_VENDORED}")
elseif(GLSLC)
  set(GLSLC_TOOL ${GLSLC})
  set(GLSLC_MODE glslc)
  message(STATUS "vk kernel compiler: system glslc ${GLSLC}")
else()
  message(FATAL_ERROR "no kernel compiler found: install glslc (Debian/Ubuntu/Mint: apt install glslc, from the shaderc source; universe on Ubuntu/Mint) or build glslang, and the .comp kernels can be built")
endif()
set(VK_GLSLC ${CMAKE_CURRENT_SOURCE_DIR}/tools/vk-glslc.sh)
# Windows cannot exec a .sh; in glslc mode the shim is a pass-through, so call glslc itself
if(WIN32)
  if(NOT GLSLC_MODE STREQUAL "glslc")
    message(FATAL_ERROR "on Windows the .comp kernels need glslc (Vulkan SDK); the glslangValidator shim is POSIX-only")
  endif()
  set(VK_GLSLC ${GLSLC_TOOL})
endif()

# ---- the runtime: device, arena, queue, buffers, the compat headers the ../src host files compile against
add_library(strata_vk_runtime STATIC
  src/runtime/vk_device.cpp
  src/runtime/vk_runtime.cpp)
target_include_directories(strata_vk_runtime PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${STRATA_ROOT}/include)
target_link_libraries(strata_vk_runtime PUBLIC Vulkan::Vulkan)

# ---- vk_compat: the CUDA-shaped surface (cudaMalloc -> arena, cudaMemcpyAsync -> queue copies,
# cudaStream_t -> stream sync, cudaEvent_t -> host-clock timing, cublas -> the CPU fallback in vk_blas.cpp)
# for ../src's host translation units.  BEFORE so these win over any CUDA toolkit headers on the path, the
# way hip_compat does in the HIP build (CMakeLists.txt:166).
# Phase 3 (attempt 2): the GPU tiled SGEMM under the cublas shim. One .comp, four compiled
# variants (TRANS_A x F16AB); embedded .spv.h ride the same vk-glslc + embed_spv pattern as
# the kernel libs, but the launcher lives IN vk_blas.cpp (no separate _vk.cpp), so the blas
# target carries the four generated headers itself.
set(_mm_spvs "")
foreach(_ta 0 1)
  foreach(_f16 0 1)
    set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mm_gemm_t${_ta}f${_f16}.spv)
    add_custom_command(OUTPUT ${_spv}
      COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
              ${VK_GLSLC} --target-env=vulkan1.3 -O -DTRANS_A=${_ta} -DF16AB=${_f16}
              ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/mm_gemm.comp -o ${_spv}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/mm_gemm.comp ${VK_GLSLC}
      COMMENT "vk-glslc mm_gemm.comp TRANS_A=${_ta} F16AB=${_f16}")
    set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mm_gemm_t${_ta}f${_f16}.spv.h)
    add_custom_command(OUTPUT ${_inc}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} mm_gemm_t${_ta}f${_f16}
      DEPENDS ${_spv})
    list(APPEND _mm_spvs ${_inc})
  endforeach()
endforeach()
add_library(strata_vk_blas STATIC src/runtime/vk_blas.cpp ${_mm_spvs})
target_include_directories(strata_vk_blas PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_BINARY_DIR}/spv
  ${STRATA_ROOT}/include)
target_link_libraries(strata_vk_blas PUBLIC strata_vk_runtime)
add_library(strata_vk_compat INTERFACE)
# STRATA_VULKAN: the ONE platform marker the host sources may ask about (native_head.cpp's VRAM
# fallback for the no-alias case); everything else about the compat layer stays name-transparent.
target_compile_definitions(strata_vk_compat INTERFACE STRATA_VULKAN=1)
target_include_directories(strata_vk_compat BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat)
target_link_libraries(strata_vk_compat INTERFACE strata_vk_runtime strata_vk_blas)

# ---- the kernels: each .comp -> .spv -> an embedded array + a host launcher .vk.cpp
function(strata_vk_kernel name)
  cmake_parse_arguments(K "" "SRC_DIR;COMP;LAUNCHER" "" ${ARGN})
  set(_srcdir ${K_SRC_DIR})
  if(NOT _srcdir)
    set(_srcdir ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels)
  endif()
  set(_comp ${K_COMP})
  if(NOT _comp)
    set(_comp ${name}.comp)
  endif()
  set(_launcher ${K_LAUNCHER})
  if(NOT _launcher)
    set(_launcher src/kernels/${name}_vk.cpp)
  endif()
  set(comp ${_srcdir}/${_comp})
  set(spv  ${CMAKE_CURRENT_BINARY_DIR}/spv/${name}.spv)
  add_custom_command(OUTPUT ${spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O ${comp} -o ${spv}
    DEPENDS ${comp} ${VK_GLSLC}
    COMMENT "vk-glslc(${GLSLC_MODE}) ${name}.comp")
  set(inc ${CMAKE_CURRENT_BINARY_DIR}/spv/${name}.spv.h)
  add_custom_command(OUTPUT ${inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${spv} ${inc} ${name}
    DEPENDS ${spv}
    COMMENT "embed ${name}.spv")
  add_custom_target(${name}.spv_h DEPENDS ${inc})   # for launchers that include several spv.h
  add_library(strata_vk_kernel_${name} STATIC ${_launcher} ${inc})
  target_include_directories(strata_vk_kernel_${name} PUBLIC ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
  target_link_libraries(strata_vk_kernel_${name} PUBLIC strata_vk_runtime)
endfunction()

strata_vk_kernel(s2_gemv)
strata_vk_kernel(dequant_s2)

# Task 2.1 (Phase 2): the model-demanded decode trio.  copy2 lives in src/poly/kernels/
# (the poly namespace contract); rms_norm builds ONE launcher lib against four workgroup-size
# variants (-DRMS_THREADS=N, matching the CUDA launcher's sum_threads(n) choice), compiled at
# SPIR-V 1.3 for the subgroup shuffle chain.  native_quantize_q8_1 is the strata::kernels contract.
set(_rms_spvs "")
foreach(_n 128 256 512 1024)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/rms_norm_${_n}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DRMS_THREADS=${_n}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/rms_norm.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/rms_norm.comp ${VK_GLSLC}
    COMMENT "vk-glslc rms_norm.comp RMS_THREADS=${_n}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/rms_norm_${_n}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} rms_norm_${_n}
    DEPENDS ${_spv})
  list(APPEND _rms_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_rms_norm STATIC src/poly/kernels/rms_norm_vk.cpp ${_rms_spvs})
target_include_directories(strata_vk_kernel_rms_norm PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_rms_norm PUBLIC strata_vk_runtime strata_vk_compat)

# Task 2.4: poly gemv_f32 — five workgroup-size variants (-DGEMV_THREADS=N: 32 for the CUDA
# wrapper's narrow-input arm + the four sum_threads values), same shape as rms_norm above.
set(_gemv_spvs "")
foreach(_n 32 128 256 512 1024)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/gemv_${_n}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DGEMV_THREADS=${_n}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/gemv.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/gemv.comp ${VK_GLSLC}
    COMMENT "vk-glslc gemv.comp GEMV_THREADS=${_n}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/gemv_${_n}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} gemv_${_n}
    DEPENDS ${_spv})
  list(APPEND _gemv_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_gemv STATIC src/poly/kernels/gemv_vk.cpp ${_gemv_spvs})
target_include_directories(strata_vk_kernel_gemv PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_gemv PUBLIC strata_vk_runtime strata_vk_compat)

# Task 2.16: poly gemv_bf16 — the bf16-weight twin of gemv.comp (ldw's exact 16-bit shift; the
# partition contract is the CUDA gemv<> wrapper's, shared by both), same five -DGEMV_THREADS variants.
set(_gemv_bf16_spvs "")
foreach(_n 32 128 256 512 1024)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/gemv_bf16_${_n}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DGEMV_THREADS=${_n}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/gemv_bf16.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/gemv_bf16.comp ${VK_GLSLC}
    COMMENT "vk-glslc gemv_bf16.comp GEMV_THREADS=${_n}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/gemv_bf16_${_n}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} gemv_bf16_${_n}
    DEPENDS ${_spv})
  list(APPEND _gemv_bf16_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_gemv_bf16 STATIC src/poly/kernels/gemv_bf16_vk.cpp ${_gemv_bf16_spvs})
target_include_directories(strata_vk_kernel_gemv_bf16 PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_gemv_bf16 PUBLIC strata_vk_runtime strata_vk_compat)

# Qwen4-35B-A3B hyper-connection kernels: gr_down, gr_gate, gr_inject
set(_qwen4_gr_spvs "")
foreach(_k gr_down_qwen4 gr_gate_qwen4 gr_inject_qwen4)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/${_k}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${_k}.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${_k}.comp ${VK_GLSLC}
    COMMENT "vk-glslc ${_k}.comp")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/${_k}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} ${_k}
    DEPENDS ${_spv})
  list(APPEND _qwen4_gr_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_qwen4_gr STATIC 
  src/poly/kernels/gr_down_qwen4_vk.cpp
  src/poly/kernels/gr_gate_qwen4_vk.cpp
  src/poly/kernels/gr_inject_qwen4_vk.cpp
  ${_qwen4_gr_spvs})
target_include_directories(strata_vk_kernel_qwen4_gr PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_qwen4_gr PUBLIC strata_vk_runtime strata_vk_compat)

# Q4Lite MoE kernels for Qwen4-35B-A3B support (port from upstream q4lite)
set(_q4_moe_spvs "")
foreach(_k q4_moe_gu_simple)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/${_k}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.2 -O
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${_k}.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${_k}.comp ${VK_GLSLC}
    COMMENT "vk-glslc ${_k}.comp")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/${_k}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} ${_k}
    DEPENDS ${_spv})
  list(APPEND _q4_moe_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_q4_moe STATIC 
  src/poly/kernels/q4_moe_gu_vk.cpp
  ${_q4_moe_spvs})
target_include_directories(strata_vk_kernel_q4_moe PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_q4_moe PUBLIC strata_vk_runtime strata_vk_compat)

# Task 2.4: poly conv4_silu — three compiled variants of one .comp (CONV_VARIANT=0 the token-walk
# kernel, =1 the rows kernel) plus the separate conv4_state.comp the rows arm pairs with.
set(_conv_spvs "")
foreach(_v walk rows)
  if(_v STREQUAL walk)
    set(_cv 0)
  else()
    set(_cv 1)
  endif()
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/conv4_${_v}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DCONV_VARIANT=${_cv}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/conv4_silu.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/conv4_silu.comp ${VK_GLSLC}
    COMMENT "vk-glslc conv4_silu.comp CONV_VARIANT=${_cv}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/conv4_${_v}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} conv4_${_v}
    DEPENDS ${_spv})
  list(APPEND _conv_spvs ${_inc})
endforeach()
set(_conv_state_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/conv4_state.spv)
add_custom_command(OUTPUT ${_conv_state_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O
          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/conv4_state.comp -o ${_conv_state_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/conv4_state.comp ${VK_GLSLC}
  COMMENT "vk-glslc conv4_state.comp")
set(_conv_state_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/conv4_state.spv.h)
add_custom_command(OUTPUT ${_conv_state_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_conv_state_spv} ${_conv_state_inc} conv4_state
  DEPENDS ${_conv_state_spv})
add_library(strata_vk_kernel_conv4_silu STATIC src/poly/kernels/conv4_silu_vk.cpp ${_conv_spvs} ${_conv_state_inc})
target_include_directories(strata_vk_kernel_conv4_silu PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_conv4_silu PUBLIC strata_vk_runtime strata_vk_compat)

# Task 2.7: poly elementwise batch (axpy, swiglu_clamp, mul_sigmoid, add_scaled) — one .comp,
# three -DEW_VARIANT arms (0 axpy/add_scaled pass, 1 swiglu_clamp, 2 mul_sigmoid), one launcher lib.
set(_ew_spvs "")
foreach(_v axpy swiglu swiglu_rows mul_sigmoid)   # Task 2.8: swiglu_rows = EW_VARIANT 3
  if(_v STREQUAL axpy)
    set(_ev 0)
  elseif(_v STREQUAL swiglu)
    set(_ev 1)
  elseif(_v STREQUAL swiglu_rows)
    set(_ev 3)
  else()
    set(_ev 2)
  endif()
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/elementwise_${_v}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DEW_VARIANT=${_ev}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/elementwise.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/elementwise.comp ${VK_GLSLC}
    COMMENT "vk-glslc elementwise.comp EW_VARIANT=${_ev}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/elementwise_${_v}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} elementwise_${_v}
    DEPENDS ${_spv})
  list(APPEND _ew_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_elementwise STATIC src/poly/kernels/elementwise_vk.cpp ${_ew_spvs})
target_include_directories(strata_vk_kernel_elementwise PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_elementwise PUBLIC strata_vk_runtime strata_vk_compat)

# Task 2.10: poly head_norm_rope - two workgroup-size variants (-DHNR_THREADS=N matching the
# CUDA launcher's `dim >= 256 ? 256 : 128`, kernels.cu:2445), same shape as rms_norm above.
set(_hnr_spvs "")
foreach(_n 128 256)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/head_norm_rope_${_n}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DHNR_THREADS=${_n}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/head_norm_rope.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/head_norm_rope.comp ${VK_GLSLC}
    COMMENT "vk-glslc head_norm_rope.comp HNR_THREADS=${_n}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/head_norm_rope_${_n}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} head_norm_rope_${_n}
    DEPENDS ${_spv})
  list(APPEND _hnr_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_head_norm_rope STATIC src/poly/kernels/head_norm_rope_vk.cpp ${_hnr_spvs})
target_include_directories(strata_vk_kernel_head_norm_rope PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_head_norm_rope PUBLIC strata_vk_runtime strata_vk_compat)

# Task 2.10: poly store_f16 (the f16 KV write; store_f16_at stays a trap - no card-time row
# read wired for it yet). f16 packing is RN via f16_rn_bits, NOT packHalf2x16 (law 1).
strata_vk_kernel(store_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels COMP store_f16.comp LAUNCHER src/poly/kernels/store_f16_vk.cpp)

# q8_0 KV cache (the 64K-context unlock, law 11): poly store_q8 (the q8 KV write). store_q8_at
# stays a trap (no card-time row read wired under --no-graphs). rint ties-to-even (q8_rint), NOT
# GLSL round(); scales are f16_rn_bits; codes/scales word layouts per store_f16's law.
strata_vk_kernel(store_q8 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels COMP store_q8.comp LAUNCHER src/poly/kernels/store_q8_vk.cpp)

# Phase 4.2: the _at twins (card-time rows from the engine's at_ cell; the graph replay path).
strata_vk_kernel(store_f16_at SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels COMP store_f16_at.comp LAUNCHER src/poly/kernels/store_f16_at_vk.cpp)

# Phase 7.1: the pack path's first real kernel. strata::prefill::rms_rows — one workgroup a row, the
# CUDA launcher's fixed block of 256 (kernels.cu:2737), so there is ONE variant rather than poly
# rms_norm's four sum_threads sizes and the strided ss loop's partition matches by construction.
# x is normalised IN PLACE (CUDA writes r[c] back), so X is bound read-write and the rw mask names it.
strata_vk_kernel(rms_rows SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP rms_rows.comp LAUNCHER src/pack/kernels/rms_rows_vk.cpp)
# Phase 7.1: the f32 -> f16 image (kernels.cu:2083).  CUDA's hf() is NOT saturating — only the HIP
# build's hf_sat() is — so this ports the CUDA rule and leaves saturation out deliberately.
strata_vk_kernel(to_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP to_f16.comp LAUNCHER src/pack/kernels/to_f16_vk.cpp)
# Phase 7.1: round_f16 (kernels.cu:2091) — f32 -> f16 -> f32, bit-exact like to_f16 since the result
# is exactly representable in f32.  copy_i32 (kernels.cu:2590) — its launcher clamps at 256 blocks,
# NOT to_f16's 4096 (kernels.cu:2611), so the stride differs and is reproduced per kernel.
strata_vk_kernel(round_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP round_f16.comp LAUNCHER src/pack/kernels/round_f16_vk.cpp)
strata_vk_kernel(copy_i32 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP copy_i32.comp LAUNCHER src/pack/kernels/copy_i32_vk.cpp)
# Phase 7.1: to_bf16 (kernels.cu:2095) with its optional low-half residual for the BF16x2 GEMMs.
# CUDA's act16 is bf(f) — the flag-reading hf_sat() arm is inside #if defined(__HIPCC__), so this
# ports the CUDA path and no saturation is involved.
strata_vk_kernel(to_bf16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP to_bf16.comp LAUNCHER src/pack/kernels/to_bf16_vk.cpp)
# Phase 7.1: f16_to_f32_wide (kernels.cu:2678) — eight f16 widened to eight f32 per thread.  NOT a
# grid-stride kernel: one index per thread, grid sized exactly by blocks_for(n/8), and the push
# constant carries the GROUP count as CUDA passes it.  A partial trailing group is not processed,
# which is what integer division does in CUDA too.
strata_vk_kernel(f16_to_f32_wide SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP f16_to_f32_wide.comp LAUNCHER src/pack/kernels/f16_to_f32_wide_vk.cpp)
# Phase 7.1: copy_f32_wide (kernels.cu:2596/2601) — a float4 bulk copy PLUS a trailing partial group
# handled by calling the already-ported copy_i32 on the remainder (kernels.cu:2605).  Skipping that
# second half would leave up to three floats uncopied for any n not divisible by four: a silent wrong
# answer, not a crash.  The .comp is named copy_f4 because that is the CUDA kernel's name.
strata_vk_kernel(copy_f4 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP copy_f4.comp LAUNCHER src/pack/kernels/copy_f32_wide_vk.cpp)
# Phase 7.1: sums_to_f16 (kernels.cu:2674) — the SATURATING f32 -> f16, hf_sat not hf: clamps to
# +-65504 so a massive activation cannot become inf and then NaN downstream, while NaN itself passes
# through untouched (clamp() would destroy it).  blocks_for(n) with NO cap, unlike to_f16's 4096.
strata_vk_kernel(sums_to_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP sums_to_f16.comp LAUNCHER src/pack/kernels/sums_to_f16_vk.cpp)
# Phase 7.1: gate_attn (kernels.cu:2030) — the attention output gated by a sigmoid over the query's
# SECOND half (+256 within each head's 512-wide unsplit row; split_q_kernel takes the first half).
# 24 heads and 256 dims are hardcoded in CUDA, as in split_q_kernel, so they are not parameters here.
strata_vk_kernel(gate_attn SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gate_attn.comp LAUNCHER src/pack/kernels/gate_attn_vk.cpp)
# Phase 7.1: split_q (kernels.cu:2024) — gate_attn's sibling, same index decomposition, but it gathers
# the FIRST half (+d) of each head's unsplit query row where gate_attn reads the second (+256+d).
# A pure gather with no arithmetic, so parity is exact by construction.
strata_vk_kernel(split_q SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP split_q.comp LAUNCHER src/pack/kernels/split_q_vk.cpp)
# Phase 7.1: swiglu_pair (kernels.cu:1926) — SiLU(gate)*up as SATURATING f16 (hf_sat).  Uses __expf,
# CUDA's FAST intrinsic, not expf; GLSL has no fast-exp so the band absorbs a real difference.  The 640
# is Flash-Next's n_ff hardcoded in CUDA — Qwen4 uses 512, so this kernel does not fit that width.
strata_vk_kernel(swiglu_pair SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP swiglu_pair.comp LAUNCHER src/pack/kernels/swiglu_pair_vk.cpp)
# Phase 7.1: gather_rows16 (kernels.cu:1933) — a ROW-indexed gather of 16-bit rows, eight elements
# (one uint4) per thread, source row taken from an index table.  width must be a multiple of 8; CUDA's
# width/8 truncates and drops a partial trailing group, reproduced rather than fixed.  The caller passes
# N=2560 (Flash-Next's n_embd); Qwen4 uses 2048 — the kernel takes width as a parameter, the call site is bound.
strata_vk_kernel(gather_rows16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gather_rows16.comp LAUNCHER src/pack/kernels/gather_rows16_vk.cpp)
# Phase 7.1: moe_combine (kernels.cu:1941) — the routed experts' weighted sum plus the shared expert's
# gated contribution.  CUDA prefers a float4 twin when aligned and states the two are BITWISE EQUAL, so
# the scalar arm covers both.  N=2560 and K=10 are Flash-Next's; Qwen4 uses 2048 and 8 — ported verbatim.
strata_vk_kernel(moe_combine SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP moe_combine.comp LAUNCHER src/pack/kernels/moe_combine_vk.cpp)
strata_vk_kernel(rope SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP rope.comp LAUNCHER src/pack/kernels/rope_vk.cpp)
# Named prefill_gdn_gates, NOT gdn_gates: poly already compiles src/poly/kernels/gdn_gates.comp
# (the DECODE step, from src/poly/kernels.cu:2002) and both would emit spv/gdn_gates.spv — CMake
# rejects a second custom rule for the same output.  Different kernels, unrelated contracts.
strata_vk_kernel(prefill_gdn_gates SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP prefill_gdn_gates.comp LAUNCHER src/pack/kernels/prefill_gdn_gates_vk.cpp)
strata_vk_kernel(gdn_conv SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gdn_conv.comp LAUNCHER src/pack/kernels/gdn_conv_vk.cpp)
strata_vk_kernel(gr_silu SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_silu.comp LAUNCHER src/pack/kernels/gr_silu_vk.cpp)
strata_vk_kernel(gr_norm SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_norm.comp LAUNCHER src/pack/kernels/gr_norm_vk.cpp)
strata_vk_kernel(gr_mix SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_mix.comp LAUNCHER src/pack/kernels/gr_mix_vk.cpp)
strata_vk_kernel(gr_broadcast SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_broadcast.comp LAUNCHER src/pack/kernels/gr_broadcast_vk.cpp)
strata_vk_kernel(gr_write SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_write.comp LAUNCHER src/pack/kernels/gr_write_vk.cpp)
strata_vk_kernel(gr_norm_rs SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_norm_rs.comp LAUNCHER src/pack/kernels/gr_norm_rs_vk.cpp)
strata_vk_kernel(swiglu_interleaved SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP swiglu_interleaved.comp LAUNCHER src/pack/kernels/swiglu_interleaved_vk.cpp)
strata_vk_kernel(kv_append SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP kv_append.comp LAUNCHER src/pack/kernels/kv_append_vk.cpp)
strata_vk_kernel(gr_mix_r SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_mix_r.comp LAUNCHER src/pack/kernels/gr_mix_r_vk.cpp)
strata_vk_kernel(iq_dequant SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP iq_dequant.comp LAUNCHER src/pack/kernels/iq_dequant_vk.cpp)
strata_vk_kernel(k_moe_combine SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP k_moe_combine.comp LAUNCHER src/pack/kernels/k_moe_combine_vk.cpp)
strata_vk_kernel(qsa_indexer_append SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP qsa_indexer_append.comp LAUNCHER src/pack/kernels/qsa_indexer_append_vk.cpp)
strata_vk_kernel(ple_history SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP ple_history.comp LAUNCHER src/pack/kernels/ple_history_vk.cpp)
strata_vk_kernel(qsa_decode_attn SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP qsa_decode_attn.comp LAUNCHER src/pack/kernels/qsa_decode_attn_vk.cpp)
strata_vk_kernel(qsa_block_scores SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP qsa_block_scores.comp LAUNCHER src/pack/kernels/qsa_block_scores_vk.cpp)
strata_vk_kernel(qsa_block_topk SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP qsa_block_topk.comp LAUNCHER src/pack/kernels/qsa_block_topk_vk.cpp)
strata_vk_kernel(ple_ops SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP ple_ops.comp LAUNCHER src/pack/kernels/ple_ops_vk.cpp)
strata_vk_kernel(s2_gemv_q8 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP s2_gemv_q8.comp LAUNCHER src/pack/kernels/s2_gemv_q8_vk.cpp)
strata_vk_kernel(embedding_gather SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP embedding_gather.comp LAUNCHER src/pack/kernels/embedding_gather_vk.cpp)
strata_vk_kernel(add_streams_broadcast SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP add_streams_broadcast.comp LAUNCHER src/pack/kernels/add_streams_broadcast_vk.cpp)
# Phase 7.1: embedding_gather_dev — Qwen4's token_embd.weight is IQ4_NL (measured from its GGUF header), so
# prefill.cpp:2555 takes the quantized branch and calls this for every token.
# Phase 7.1: s2_gemv_q8 and quantize_q8_0 in one shader (pc.mode). ple_block calls them in sequence when the PLE
# key is quantized — Qwen4's case, since its GGUF ships IQ quants.
# Phase 7.1: the seven small kernels ple_block launches, in ONE shader selected by pc.mode — they share block_sum
# and must not drift apart in how they reduce. Qwen4 carries ple.layers = 5, so these run on five of its layers.
# Phase 7.1: qsa_block_topk — the indexer's radix-select top-k. prefill.cpp:3161 calls it UNCONDITIONALLY, so it
# cannot be declined; one block of 256 threads per query.
# Phase 7.1: qsa_block_scores — the indexer's WARP kernel, which is what gfx1013 runs: CUDA's _tc variant returns
# false on every non-NVIDIA target (qsa_select.cu:1828-1840), so prefill.cpp:3157 falls through to this one.
# Phase 7.1: qsa_decode_attn_batch, KV MODE 0 (fp16 pools) — the engine's DEFAULT configuration, since kv_q4
# and kv_int8 both default to FALSE.  TWO LAUNCHES by pc.mode: the chunk kernel then the merge.  The other three
# KV modes refuse by name.
# Phase 7.1: ple_history_advance (ple.cu:46) — a column shift, the simplest kernel in the port but on Qwen4's
# PLE path.  NG_HC_DIM is GEOMETRY-DEPENDENT (NG_HC * n_embd), so it static_asserts against kCompiledGeometry.
# Phase 7.1: native_qsa_indexer_append (native_qsa_indexer.cu:335) — ONE block of 256 threads.  Its D=128,
# R=4, ROT=64 are GEOMETRY-INDEPENDENT and Qwen4's indexer matches them exactly, so no static_assert.
# Phase 7.1: strata::kernels::moe_combine (shared_expert.cu:145) — NOT the prefill one.  prefill.cpp:4478
# calls this on the pack path; verified trapped in the engine binary.  Accumulates in DOUBLE (the reference
# is float64) and adds the shared output PLAIN, unweighted.
# Phase 7.1: iq_dequant_f16 (iq_kernels.cu:3529) — the FIRST strata::kernels trap this port touches, and the
# function Qwen4's pack path calls (prefill.cpp:4357).  One super-block per thread-group of 32; only Q4_K (12)
# is ported so far, the rest refuse by name.
strata_vk_kernel(gr_write_norm_rs SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gr_write_norm_rs.comp LAUNCHER src/pack/kernels/gr_write_norm_rs_vk.cpp)
strata_vk_kernel(gdn_rec SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels COMP gdn_rec.comp LAUNCHER src/pack/kernels/gdn_rec_vk.cpp)
# Phase 7.1: gdn_recurrence (kernels.cu:485 cols + :1837 out_norm) — the gated delta net's recurrence, TWO
# LAUNCHES OF ONE SHADER by pc.mode.  THE STATE IS CARRIED ACROSS CALLS like gdn_conv's history.  The reduction
# is two explicit four-way sums in shared memory, not a tree -- the fold order is part of the contract.
# Covers 30 of Qwen4's 40 layers.
# Phase 7.1: gr_write_norm_rs (kernels.cu:172) — gr_write AND gr_norm_rs fused into ONE pass over R: the FMA
# lands on the existing value, which is KEPT IN A REGISTER so pass 2 never re-reads R.  Same thread mapping and
# block_sum as the two individual kernels, so rs and the image are the same bits (:168).
# Phase 7.1: gr_mix_r (kernels.cu:146) — gr_mix's sibling, REDOING the normalisation itself rather than reading
# a stored xn: x = R[j] * rs[t*HC+c] * w[c*N+d], "bit for bit" per :156.  The multiplication ORDER is the
# contract; folding rs and w together would diverge in the last bits.
# Phase 7.1: kv_append (kernels.cu:2040) — write a prompt's K/V into the cache as fp16 OR int8-quantised.
# dim3(T,2,8) with 64 threads; z encodes BOTH the group (z>>1) and K-vs-V (z&1).  TWO DIFFERENT ROW INDEXES:
# the device pool is PAGED via the page table, the host/staging mirrors are contiguous.  21 bindings.
# Phase 7.1: swiglu_interleaved (kernels.cu:1919) — SwiGLU over an INTERLEAVED gate/up buffer [n][1280]
# (gate at 2k, up at 2k+1), where swiglu_pair takes two separate [n][640] buffers.  Saturating f16 via
# hf_sat.  The 640 is Flash-Next's n_ff; Qwen4 uses 512.

# Phase 7.1: route (kernels.cu:1855) — the MoE router's top-k selection, ONE WARP PER TOKEN.  TWO template
# arms as CUDA has them: REG=16 for 512 experts, REG=8 for 256 (Qwen4's count).  Built the rms_norm way —
# one library, two -DROUTE_REG variants — since strata_vk_kernel takes a single COMP.
set(_route_spvs "")
foreach(_reg 8 16)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/route${_reg}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DROUTE_REG=${_reg}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/route.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/route.comp ${VK_GLSLC}
    COMMENT "vk-glslc route.comp ROUTE_REG=${_reg}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/route${_reg}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} route${_reg}
    DEPENDS ${_spv})
  list(APPEND _route_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_route STATIC src/pack/kernels/route_vk.cpp ${_route_spvs})
target_include_directories(strata_vk_kernel_route PUBLIC ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_route PUBLIC strata_vk_runtime strata_vk_compat)
# Phase 7.1: gr_norm_rs (kernels.cu:127) — gr_norm's sibling: the ROW SCALE only plus the 16-bit image, with
# NO FP32 normalised copy (gr_mix_r recomputes r*rs*w itself, so T*10240 floats of traffic are saved).  The
# image's row uses a DIFFERENT stride than R's: token (row/HC) at runtime `ldx`, not N.
# Phase 7.1: gr_write (kernels.cu:298) — fold the block output into the residual stream, gated per
# (token, stream).  IN PLACE via an FMA onto the EXISTING value, not an assignment.  THREE divisors:
# t = i/D, c = (i%D)/N (the STREAM index), d = i%N.  inj_ld is a runtime parameter, not assumed to be D.
# Phase 7.1: gr_broadcast (kernels.cu:305) — copy each token's N-wide row into all HC stream slots.  The
# two divisors DIFFER on purpose: t = i/D (destination stride) but d = i%N (source width), so d wraps and
# streams 1..HC-1 read the same e columns as stream 0.  That wrap IS the broadcast.
# Phase 7.1: gr_mix (kernels.cu:277) — combine the HC gated streams into one mixed row.  THREE optional
# outputs, each independently null in CUDA: mixed16 (BF16 image), mixed_h (FP16 via hf(), a DIFFERENT
# encoder), mixed16_lo (the residual from the BF16 image).  `gated` shares xn's [T][D] layout.
# Phase 7.1: gr_norm (kernels.cu:107) — RMS-normalise the hyper-connection's residual rows, then write a
# 16-bit image plus an optional BF16 residual.  ONE BLOCK PER ROW (t*HC+c), grid T*HC not an element count.
# TWO image formats: f16img converts the BF16 image to FP16 (clamping +-65504 but leaving infinities alone);
# the residual is computed from the UNCONVERTED image either way, which is CUDA's asymmetry at :122.
# Phase 7.1: gr_silu (kernels.cu:267) — the hyper-connection's low-rank stream through SiLU, as a BF16
# activation image plus its optional residual.  act16 is bf() on the CUDA path (the hf_sat() arm is HIP-only).
# HC=4 and LR=320 are Flash-Next's constants; Qwen4 differs.  The /HC division is part of the contract.
# Phase 7.1: gdn_conv (kernels.cu:324 conv + :410 l2 norm) — TWO LAUNCHES OF ONE SHADER selected by
# pc.mode, because the conv writes h and the norm then rescales it; they cannot fuse without a barrier
# across channels in different blocks.  The conv is STATEFUL: hist[c*3..] is input AND output, so a
# second call continues the conv rather than restarting it.  C=10240/S=128 are Flash-Next's constants.
# Phase 7.1: gdn_gates (kernels.cu:313) — the gated delta net's decay gate and beta.  Softplus with the
# LINEAR branch above 20 (dropping it would overflow, not merely lose precision); beta is a sigmoid over
# `ab`'s SECOND half.  HV=48 is Flash-Next's value-head count hardcoded in CUDA; Qwen4 uses 32.
# Phase 7.1: rope (kernels.cu:2004) — the rotary position embedding, IN PLACE.  ONE BLOCK PER
# (token, head) row with 32 threads (a warp, one thread per frequency pair), so the grid is T*heads
# rather than an element count.  Two sources of (cos,sin): a precomputed table when usable, else the
# analytic path — pinned ggml arithmetic where the yarn ramp and mscale's log term apply ONLY when
# ext_factor != 0.  CUDA branches on TAB as a template parameter; here it is a push constant.
strata_vk_kernel(store_q8_at SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels COMP store_q8_at.comp LAUNCHER src/poly/kernels/store_q8_at_vk.cpp)

# Task 2.19: poly likeliest (the sampler argmax; one workgroup of 1024 like the CUDA <<<1,1024>>>).
strata_vk_kernel(likeliest SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels COMP likeliest.comp LAUNCHER src/poly/kernels/likeliest_vk.cpp)

# Hybrid bring-up: poly bf16_to_f32 (the exact bf16 -> f32 widening; demanded by the long-context
# prefill when a BF16 dense matrix crosses kStageRows into the compat cuBLAS gemm_f32 path).
strata_vk_kernel(bf16_to_f32 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels COMP bf16_to_f32.comp LAUNCHER src/poly/kernels/bf16_to_f32_vk.cpp)

# Hybrid bring-up: poly gemm_f32 - a HOST launcher (no .comp): the CUDA body is pure cuBLAS
# (cublasSgemm / StridedBatched), real in the compat surface (vk_blas.cpp, ordered fp32).
add_library(strata_vk_kernel_gemm_f32 STATIC src/poly/kernels/gemm_f32_vk.cpp)
target_include_directories(strata_vk_kernel_gemm_f32 PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_vk_kernel_gemm_f32 PUBLIC strata_vk_runtime strata_vk_compat strata_vk_blas)

# Task 2.11: poly attend - the general fp16-KV chain: one score kernel (reg<4,1,false>, the
# model's dim-128 per=8 arm), one softmax kernel, and THREE value arms compiled from one .comp
# (-DATT_VARIANT 0 = attn_value_t<1>, 1 = attn_value_t<2>, 2 = the plain kernel) so the launcher
# mirrors the CUDA wrapper's value-arm pick exactly. Every other attend arm (split/join dim-64,
# reg dim 256/512, plain score kernel, kq8/vq8) traps by name inside the launcher.
set(_att_spvs "")
set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_softmax.spv)
add_custom_command(OUTPUT ${_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O
          ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_softmax.comp -o ${_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_softmax.comp ${VK_GLSLC}
  COMMENT "vk-glslc attend_softmax.comp")
set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_softmax.spv.h)
add_custom_command(OUTPUT ${_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} attend_softmax
  DEPENDS ${_spv})
list(APPEND _att_spvs ${_inc})
# the four reg<> score variants the CUDA chain instantiates (kernels.cu:2488-2499)
foreach(_ns 4_1 8_2 4_2 4_4)
  string(REPLACE "_" ";" _nv ${_ns})
  list(GET _nv 0 _n)
  list(GET _nv 1 _st)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_score_${_ns}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DATT_N=${_n} -DATT_STEPS=${_st}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_score.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_score.comp ${VK_GLSLC}
    COMMENT "vk-glslc attend_score.comp ATT_N=${_n} ATT_STEPS=${_st}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_score_${_ns}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} attend_score_${_ns}
    DEPENDS ${_spv})
  list(APPEND _att_spvs ${_inc})
  # the fused q8 score arm of the SAME variant (the kvq8 decode read; law 11's unlock)
  set(_spvq ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_score_${_ns}_q8.spv)
  add_custom_command(OUTPUT ${_spvq}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DATT_N=${_n} -DATT_STEPS=${_st} -DATT_Q8=1
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_score.comp -o ${_spvq}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_score.comp ${VK_GLSLC}
    COMMENT "vk-glslc attend_score.comp ATT_N=${_n} ATT_STEPS=${_st} Q8")
  set(_incq ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_score_${_ns}_q8.spv.h)
  add_custom_command(OUTPUT ${_incq}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spvq} ${_incq} attend_score_${_ns}_q8
    DEPENDS ${_spvq})
  list(APPEND _att_spvs ${_incq})
endforeach()
foreach(_n t1 t2 plain)
  if(_n STREQUAL "t1")
    set(_var 0)
  elseif(_n STREQUAL "t2")
    set(_var 1)
  else()
    set(_var 2)
  endif()
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_value_${_n}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DATT_VARIANT=${_var}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_value.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_value.comp ${VK_GLSLC}
    COMMENT "vk-glslc attend_value.comp ATT_VARIANT=${_var}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_value_${_n}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} attend_value_${_n}
    DEPENDS ${_spv})
  list(APPEND _att_spvs ${_inc})
  set(_spvq ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_value_${_n}_q8.spv)
  add_custom_command(OUTPUT ${_spvq}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O -DATT_VARIANT=${_var} -DATT_Q8=1
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_value.comp -o ${_spvq}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/attend_value.comp ${VK_GLSLC}
    COMMENT "vk-glslc attend_value.comp ATT_VARIANT=${_var} Q8")
  set(_incq ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_value_${_n}_q8.spv.h)
  add_custom_command(OUTPUT ${_incq}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spvq} ${_incq} attend_value_${_n}_q8
    DEPENDS ${_spvq})
  list(APPEND _att_spvs ${_incq})
endforeach()
add_library(strata_vk_kernel_attend STATIC src/poly/kernels/attend_vk.cpp ${_att_spvs})
target_include_directories(strata_vk_kernel_attend PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_attend PUBLIC strata_vk_runtime strata_vk_compat)

# Task: poly attend_batch - the prefill/multi-token chain: the wrapper's chunk/key-block loop
# over the compat CPU cublas's two strided-batched products (vk_blas.cpp, transcribed arg for
# arg), plus three .comp arms (group/ungroup one file with -DUNGROUP, softmax-block, scale).
# The kq8/vq8 and dim-64 flash arms are covered the way attend_vk.cpp traps: by name, here.
set(_ab_spvs "")
foreach(_n group group_ungroup softmax scale dequant)
  if(_n STREQUAL "group")
    set(_comp attend_batch_group.comp)
    set(_def "-DUNGROUP=0")
  elseif(_n STREQUAL "group_ungroup")
    set(_comp attend_batch_group.comp)
    set(_def "-DUNGROUP=1")
  elseif(_n STREQUAL "softmax")
    set(_comp attend_batch_softmax.comp)
    set(_def "")
  else()
    if(_n STREQUAL "dequant")
      set(_comp dequant_q8.comp)          # the q8 arm: rows of the q8 cache -> the f16 workspace
    else()
      set(_comp attend_batch_scale.comp)
    endif()
    set(_def "")
  endif()
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_batch_${_n}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O ${_def}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${_comp} -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${_comp} ${VK_GLSLC}
    COMMENT "vk-glslc ${_comp} -> attend_batch_${_n}")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/attend_batch_${_n}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} attend_batch_${_n}
    DEPENDS ${_spv})
  list(APPEND _ab_spvs ${_inc})
endforeach()
add_library(strata_vk_kernel_attend_batch STATIC src/poly/kernels/attend_batch_vk.cpp ${_ab_spvs})
target_include_directories(strata_vk_kernel_attend_batch PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_attend_batch PUBLIC strata_vk_runtime strata_vk_compat strata_vk_blas)

strata_vk_kernel(native_quantize_q8_1 COMP quantize_q8_1.comp LAUNCHER src/kernels/native_quantize_q8_1_vk.cpp)
# Task 2.2: native_mmvq for IQ2_XXS (type 16) — the model's routed experts. The .spv embeds under
# the entry point's name (native_mmvq.spv.h) so the launcher includes it like the others.
strata_vk_kernel(native_mmvq COMP mmvq_iq2_xxs.comp LAUNCHER src/kernels/native_mmvq_vk.cpp)
# Task 2.3: the Q5_K (type 13) variant rides in the SAME launcher lib: compile mmvq_q5_k.comp to
# its own embedded .spv.h and add it as a source (the launcher includes both headers).
set(_q5k_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q5_k.spv)
add_custom_command(OUTPUT ${_q5k_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q5_k.comp -o ${_q5k_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q5_k.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_q5_k.comp")
set(_q5k_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q5_k.spv.h)
add_custom_command(OUTPUT ${_q5k_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_q5k_spv} ${_q5k_inc} mmvq_q5_k
  DEPENDS ${_q5k_spv})
add_custom_target(mmvq_q5_k.spv_h DEPENDS ${_q5k_inc})
# Task 2.6: the Q6_K (type 14) variant, same pattern (mmvq_q6_k.comp -> its own embedded .spv.h).
set(_q6k_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q6_k.spv)
add_custom_command(OUTPUT ${_q6k_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q6_k.comp -o ${_q6k_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q6_k.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_q6_k.comp")
set(_q6k_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q6_k.spv.h)
add_custom_command(OUTPUT ${_q6k_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_q6k_spv} ${_q6k_inc} mmvq_q6_k
  DEPENDS ${_q6k_spv})
add_custom_target(mmvq_q6_k.spv_h DEPENDS ${_q6k_inc})
# Task 2.8: native_mmvq_slots for types 16/13/14 — one slots .comp per format (24-25 storage
# bindings: w/x/y per slot, + the iq2xxs grid table for type 16), same embed pattern.
set(_slots_names mmvq_slots_iq2_xxs mmvq_slots_q5_k mmvq_slots_q6_k mmvq_slots_q2_0)
foreach(_s ${_slots_names})
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/${_s}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${_s}.comp -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${_s}.comp ${VK_GLSLC}
    COMMENT "vk-glslc(${GLSLC_MODE}) ${_s}.comp")
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/${_s}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} ${_s}
    DEPENDS ${_spv})
  add_custom_target(${_s}.spv_h DEPENDS ${_inc})
endforeach()
# Task 2.9: the IQ3_XXS (type 18) variant, same pattern (mmvq_iq3_xxs.comp -> its own embedded
# .spv.h; the iq3xxs grid table rides the same arena-upload route as iq2xxs).
set(_iq3xxs_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq3_xxs.spv)
add_custom_command(OUTPUT ${_iq3xxs_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq3_xxs.comp -o ${_iq3xxs_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq3_xxs.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_iq3_xxs.comp")
set(_iq3xxs_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq3_xxs.spv.h)
add_custom_command(OUTPUT ${_iq3xxs_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_iq3xxs_spv} ${_iq3xxs_inc} mmvq_iq3_xxs
  DEPENDS ${_iq3xxs_spv})
add_custom_target(mmvq_iq3_xxs.spv_h DEPENDS ${_iq3xxs_inc})
# IQ2_XS (type 17) variant for Qwen4 - uses iq2xs_grid lookup table.
set(_iq2xs_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq2_xs.spv)
add_custom_command(OUTPUT ${_iq2xs_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq2_xs.comp -o ${_iq2xs_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq2_xs.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_iq2_xs.comp")
set(_iq2xs_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq2_xs.spv.h)
add_custom_command(OUTPUT ${_iq2xs_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_iq2xs_spv} ${_iq2xs_inc} mmvq_iq2_xs
  DEPENDS ${_iq2xs_spv})
add_custom_target(mmvq_iq2_xs.spv_h DEPENDS ${_iq2xs_inc})
# IQ3_S (type 21) variant for Qwen4 - uses iq3s_grid lookup table.
set(_iq3s_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq3_s.spv)
add_custom_command(OUTPUT ${_iq3s_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq3_s.comp -o ${_iq3s_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq3_s.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_iq3_s.comp")
set(_iq3s_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq3_s.spv.h)
add_custom_command(OUTPUT ${_iq3s_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_iq3s_spv} ${_iq3s_inc} mmvq_iq3_s
  DEPENDS ${_iq3s_spv})
add_custom_target(mmvq_iq3_s.spv_h DEPENDS ${_iq3s_inc})
# Task 2.12: the IQ4_XS (type 23) variant, same pattern (mmvq_iq4_xs.comp -> its own embedded
# .spv.h; no grid table - IQ4_XS decodes nibbles through the inlined 16-entry kvalues_iq4nl).
set(_iq4xs_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq4_xs.spv)
add_custom_command(OUTPUT ${_iq4xs_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq4_xs.comp -o ${_iq4xs_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq4_xs.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_iq4_xs.comp")
set(_iq4xs_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq4_xs.spv.h)
add_custom_command(OUTPUT ${_iq4xs_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_iq4xs_spv} ${_iq4xs_inc} mmvq_iq4_xs
  DEPENDS ${_iq4xs_spv})
add_custom_target(mmvq_iq4_xs.spv_h DEPENDS ${_iq4xs_inc})
# IQ1_M (type 29) variant - requires embedding the 2048-entry iq1s_grid_gpu lookup table.
# This is a complex format with grid-based decoding and mixed integer/float operations.
set(_iq1m_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq1_m.spv)
add_custom_command(OUTPUT ${_iq1m_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq1_m.comp -o ${_iq1m_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq1_m.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_iq1_m.comp")
set(_iq1m_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq1_m.spv.h)
add_custom_command(OUTPUT ${_iq1m_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_iq1m_spv} ${_iq1m_inc} mmvq_iq1_m
  DEPENDS ${_iq1m_spv})
add_custom_target(mmvq_iq1_m.spv_h DEPENDS ${_iq1m_inc})
# Task 2.13: the Q8_0 (type 8) variant, same pattern (mmvq_q8_0.comp -> its own embedded .spv.h;
# 34-byte blocks, no grid table - pure dp4a over int8 qs with fp16 scales).
set(_q80_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q8_0.spv)
add_custom_command(OUTPUT ${_q80_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q8_0.comp -o ${_q80_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q8_0.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_q8_0.comp")
set(_q80_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q8_0.spv.h)
add_custom_command(OUTPUT ${_q80_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_q80_spv} ${_q80_inc} mmvq_q8_0
  DEPENDS ${_q80_spv})
add_custom_target(mmvq_q8_0.spv_h DEPENDS ${_q80_inc})
# Task 2.14: the IQ2_S (type 22) variant, same pattern (mmvq_iq2_s.comp -> its own embedded
# .spv.h; the 1024-entry uint64 iq2s grid table rides the same arena-upload route as iq2xxs).
set(_iq2s_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq2_s.spv)
add_custom_command(OUTPUT ${_iq2s_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq2_s.comp -o ${_iq2s_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_iq2_s.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_iq2_s.comp")
set(_iq2s_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_iq2_s.spv.h)
add_custom_command(OUTPUT ${_iq2s_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_iq2s_spv} ${_iq2s_inc} mmvq_iq2_s
  DEPENDS ${_iq2s_spv})
add_custom_target(mmvq_iq2_s.spv_h DEPENDS ${_iq2s_inc})
# Task 2.15: the Q4_K (type 12) variant, same pattern (mmvq_q4_k.comp -> its own embedded .spv.h).
set(_q4k_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q4_k.spv)
add_custom_command(OUTPUT ${_q4k_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q4_k.comp -o ${_q4k_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q4_k.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_q4_k.comp")
set(_q4k_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q4_k.spv.h)
add_custom_command(OUTPUT ${_q4k_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_q4k_spv} ${_q4k_inc} mmvq_q4_k
  DEPENDS ${_q4k_spv})
add_custom_target(mmvq_q4_k.spv_h DEPENDS ${_q4k_inc})
# Task 2.17: the Q2_K (type 10) variant, same pattern (mmvq_q2_k.comp -> its own embedded .spv.h).
set(_q2k_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q2_k.spv)
add_custom_command(OUTPUT ${_q2k_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q2_k.comp -o ${_q2k_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q2_k.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_q2_k.comp")
set(_q2k_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q2_k.spv.h)
add_custom_command(OUTPUT ${_q2k_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_q2k_spv} ${_q2k_inc} mmvq_q2_k
  DEPENDS ${_q2k_spv} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py)
add_custom_target(mmvq_q2_k.spv_h DEPENDS ${_q2k_inc})
# Task 2.18: the Q3_K (type 11) variant, same pattern (mmvq_q3_k.comp -> its own embedded .spv.h).
set(_q3k_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q3_k.spv)
add_custom_command(OUTPUT ${_q3k_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q3_k.comp -o ${_q3k_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q3_k.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_q3_k.comp")
set(_q3k_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q3_k.spv.h)
add_custom_command(OUTPUT ${_q3k_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_q3k_spv} ${_q3k_inc} mmvq_q3_k
  DEPENDS ${_q3k_spv} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py)
add_custom_target(mmvq_q3_k.spv_h DEPENDS ${_q3k_inc})
# Hybrid bring-up: the Q2_0 (type 42) variant, same pattern (mmvq_q2_0.comp -> its own embedded
# .spv.h; 18-byte blocks, no grid table - the 2-bit codes unpack through the byte_perm chain).
set(_q20_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q2_0.spv)
add_custom_command(OUTPUT ${_q20_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q2_0.comp -o ${_q20_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_q2_0.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) mmvq_q2_0.comp")
set(_q20_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/mmvq_q2_0.spv.h)
add_custom_command(OUTPUT ${_q20_inc}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_q20_spv} ${_q20_inc} mmvq_q2_0
  DEPENDS ${_q20_spv} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py)
add_custom_target(mmvq_q2_0.spv_h DEPENDS ${_q20_inc})
add_dependencies(strata_vk_kernel_native_mmvq mmvq_q5_k.spv_h mmvq_q6_k.spv_h mmvq_iq3_xxs.spv_h mmvq_iq4_xs.spv_h mmvq_q8_0.spv_h mmvq_iq2_s.spv_h mmvq_q4_k.spv_h mmvq_q2_k.spv_h mmvq_q3_k.spv_h mmvq_q2_0.spv_h mmvq_iq1_m.spv_h mmvq_iq2_xs.spv_h mmvq_iq3_s.spv_h mmvq_slots_iq2_xxs.spv_h mmvq_slots_q5_k.spv_h mmvq_slots_q6_k.spv_h mmvq_slots_q2_0.spv_h)
strata_vk_kernel(copy2 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels LAUNCHER src/poly/kernels/copy2_vk.cpp)

# Task 2.5: poly gdn_step — five CUDA kernels, one launcher lib. gdn_norm/gdn_out compile per dim
# (32..256 in 32s: block_sum's part[] walk counts warps off blockDim.x, so the workgroup size IS
# the fp contract, like the gemv sizes); gdn_state as plain + reg<1,2,4,8> variants (the CUDA
# wrapper's switch (dim/WARP)), threads = columns*WARP = 1024 for every legal dim.
set(_gdn_spvs "")
macro(_gdn_variant comp out_name)   # ARGN = extra glslc -D flags
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/${out_name}.spv)
  add_custom_command(OUTPUT ${_spv}
    COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
            ${VK_GLSLC} --target-env=vulkan1.3 -O ${ARGN}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${comp} -o ${_spv}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/${comp} ${VK_GLSLC})
  set(_inc ${CMAKE_CURRENT_BINARY_DIR}/spv/${out_name}.spv.h)
  add_custom_command(OUTPUT ${_inc}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_spv} ${_inc} ${out_name}
    DEPENDS ${_spv})
  list(APPEND _gdn_spvs ${_inc})
endmacro()
foreach(_d 32 64 96 128 160 192 224 256)
  _gdn_variant(gdn_norm.comp gdn_norm_${_d} -DGDNDIM=${_d})
  _gdn_variant(gdn_out.comp gdn_out_${_d} -DGDNDIM=${_d})
endforeach()
_gdn_variant(gdn_gates.comp gdn_gates)
_gdn_variant(gdn_state.comp gdn_state_plain -DGDN_VARIANT=0 -DGDNS_THREADS=1024)
foreach(_p 1 2 4 8)
  _gdn_variant(gdn_state.comp gdn_state_reg_${_p} -DGDN_VARIANT=1 -DGDNS_REG_PER=${_p} -DGDNS_THREADS=1024)
endforeach()
add_library(strata_vk_kernel_gdn STATIC src/poly/kernels/gdn_vk.cpp ${_gdn_spvs})
target_include_directories(strata_vk_kernel_gdn PUBLIC ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(strata_vk_kernel_gdn PUBLIC strata_vk_runtime strata_vk_compat)

# ---- the trap roster (Task 1.2): every strata::kernels entry point the PORT-STATUS ledger still marks
# `todo` gets a definition that names itself and stops the run (missing.cpp; the definitions are
# generated from the headers' exact signatures by vulkan/tools/gen_stubs.py -> src/engine/stubs_gen.cpp).
# LINK ORDER MATTERS: the real launcher libs (strata_vk_kernel_*) must come BEFORE strata_vk_stubs on
# any link line — the stubs exist only so the link COMPLETES and the run names what is missing; a symbol
# defined in a kernel lib resolves from that lib, never from the trap. (Static libs: first definition
# wins; strata_vk_stubs is the tail.)
# Phase 7.1: qsa_prompt_attn_fallback.cpp defines qsa_prompt_attn_batch to LOG and return false, so
# prefill.cpp:3265's fallback (qsa_decode_attn_batch) runs instead of the process halting.  It sits BEFORE
# stubs_gen.cpp on the archive so its definition wins — and gen_stubs.py lists it HOST_DEFINED so no trap
# is generated for it.
add_library(strata_vk_stubs STATIC src/engine/missing.cpp src/engine/host_qsa.cpp
          src/pack/qsa_prompt_attn_fallback.cpp src/pack/qsa_select_fallback.cpp
          src/pack/native_ple_postops_vk.cpp src/pack/ple_block_vk.cpp
          src/engine/stubs_gen.cpp)
target_include_directories(strata_vk_stubs PUBLIC
  ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat
  ${STRATA_VK_GGML_DIR}/src)   # missing.cpp's byte tables include ggml-common.h (block_* structs)
# native_ple_postops_vk.cpp CALLS ple_op, which lives in strata_vk_kernel_ple_ops — a launcher that calls
# another ported kernel needs it on the link (the rule qsa_indexer_append learned).
# ple_block_vk.cpp CALLS ple_op and the two quantize/GEMV launchers, so both libraries must be on the link.
target_link_libraries(strata_vk_stubs PUBLIC strata_vk_runtime strata_vk_kernel_ple_ops
          strata_vk_kernel_s2_gemv_q8)

# ---- probe: asserts the device's Vulkan surface the port needs (dp4a executes, subgroups force to 32),
# and prints the device line the engine logs at start. Its two modules come from spirv-as: this distro's
# glslc frontend predates GL_EXT_shader_integer_dot_product, and hand-assembled SPIR-V is what ran on the
# BC-250 during the port's design (vk_probe: dp4a 10/10, forced-32 subgroup 321/321).
find_program(SPIRV_AS NAMES spirv-as)
if(NOT SPIRV_AS)
  message(FATAL_ERROR "spirv-as not found (spirv-tools package)")
endif()
find_program(SPIRV_VAL NAMES spirv-val)
set(_probe_dot_spv  ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_dot.spv)
set(_probe_sg_spv   ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_subgroup.spv)
add_custom_command(OUTPUT ${_probe_dot_spv}
  COMMAND ${SPIRV_AS} --target-env vulkan1.2 ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_dot.spvasm -o ${_probe_dot_spv}
  COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${_probe_dot_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_dot.spvasm)
add_custom_command(OUTPUT ${_probe_sg_spv}
  COMMAND ${SPIRV_AS} --target-env vulkan1.2 ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_subgroup.spvasm -o ${_probe_sg_spv}
  COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${_probe_sg_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_subgroup.spvasm)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_dot.spv.h
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_probe_dot_spv} ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_dot.spv.h probe_dot
  DEPENDS ${_probe_dot_spv})
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_subgroup.spv.h
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_probe_sg_spv} ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_subgroup.spv.h probe_subgroup
  DEPENDS ${_probe_sg_spv})
set(_probe_wg_spv   ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_wg64k.spv)
set(_probe_span_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_spans.spv)
add_custom_command(OUTPUT ${_probe_wg_spv}
  COMMAND ${SPIRV_AS} --target-env vulkan1.2 ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_wg64k.spvasm -o ${_probe_wg_spv}
  COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${_probe_wg_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_wg64k.spvasm)
add_custom_command(OUTPUT ${_probe_span_spv}
  COMMAND ${SPIRV_AS} --target-env vulkan1.2 ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_spans.spvasm -o ${_probe_span_spv}
  COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${_probe_span_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_spans.spvasm)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_wg64k.spv.h
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_probe_wg_spv} ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_wg64k.spv.h probe_wg64k
  DEPENDS ${_probe_wg_spv})
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_spans.spv.h
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_probe_span_spv} ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_spans.spv.h probe_spans
  DEPENDS ${_probe_span_spv})
add_executable(vk_device_probe src/probe/device_probe.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_dot.spv.h ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_subgroup.spv.h
  ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_wg64k.spv.h ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_spans.spv.h)
target_include_directories(vk_device_probe PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(vk_device_probe PRIVATE strata_vk_runtime)
enable_testing()
add_test(NAME vk_device_probe COMMAND vk_device_probe)

# ---- probe case E (Task 1.3 step 1, the doorbell): can a RUNNING RADV kernel see host stores to
# HOST_VISIBLE|HOST_COHERENT memory? The sycl/ port's Arc A750 landmine (sycl_queue.hpp:43) says some
# drivers never deliver them; the pinned twins' design is decided by THIS box's answer, measured before
# anything is built on it. Self-contained raw Vulkan (the runtime's submit-always-waits path would make
# "while it runs" unmeasurable), so the .comp goes through glslc + embed_spv like everything else.
set(_probe_db_spv ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_doorbell.spv)
add_custom_command(OUTPUT ${_probe_db_spv}
  COMMAND ${CMAKE_COMMAND} -E env VK_GLSLC_MODE=${GLSLC_MODE} VK_GLSLC_TOOL=${GLSLC_TOOL}
          ${VK_GLSLC} --target-env=vulkan1.0 -O ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_doorbell.comp -o ${_probe_db_spv}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/probe/kernels/probe_doorbell.comp ${VK_GLSLC}
  COMMENT "vk-glslc(${GLSLC_MODE}) probe_doorbell.comp")
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_doorbell.spv.h
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_spv.py ${_probe_db_spv} ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_doorbell.spv.h probe_doorbell
  DEPENDS ${_probe_db_spv})
add_executable(vk_doorbell_probe src/probe/doorbell_probe.cpp ${CMAKE_CURRENT_BINARY_DIR}/spv/probe_doorbell.spv.h)
target_include_directories(vk_doorbell_probe PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(vk_doorbell_probe PRIVATE Vulkan::Vulkan)
add_test(NAME vk_doorbell_probe COMMAND vk_doorbell_probe)

# ---- parity: the tree's own s2_gemv parity contract, on Vulkan. The reference transcription (validated
# against ggml upstream) stays in ../src; only the device call is this backend's.
add_executable(s2_gemv_vk_parity src/tests/s2_gemv_vk_parity.cpp)
target_include_directories(s2_gemv_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(s2_gemv_vk_parity PRIVATE strata_vk_kernel_s2_gemv strata_vk_runtime strata_vk_compat)
add_test(NAME s2_gemv_vk_parity COMMAND s2_gemv_vk_parity --selftest)

add_executable(dequant_s2_vk_parity src/tests/dequant_s2_vk_parity.cpp)
target_include_directories(dequant_s2_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dequant_s2_vk_parity PRIVATE strata_vk_kernel_dequant_s2 strata_vk_runtime strata_vk_compat)
add_test(NAME dequant_s2_vk_parity COMMAND dequant_s2_vk_parity --selftest)

# Task 2.2: bitwise parity for native_mmvq's IQ2_XXS path (host transcription of mmvq_kernel<16>).
add_executable(native_mmvq_vk_parity src/tests/native_mmvq_vk_parity.cpp)
target_include_directories(native_mmvq_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(native_mmvq_vk_parity PRIVATE strata_vk_kernel_native_mmvq strata_vk_kernel_native_quantize_q8_1 strata_vk_runtime strata_vk_compat strata_vk_stubs)   # stubs LAST: the launcher's missing() trap for unported types; the real native_mmvq resolves from its kernel lib first
add_test(NAME native_mmvq_vk_parity COMMAND native_mmvq_vk_parity --selftest)

# Task 2.1: unit parity for the model-demanded trio (poly's copy2/rms_norm + the q8_1 quantizer).
add_executable(poly_kernels_vk_parity src/tests/poly_kernels_vk_parity.cpp)
target_include_directories(poly_kernels_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(poly_kernels_vk_parity PRIVATE strata_vk_kernel_copy2 strata_vk_kernel_rms_norm strata_vk_kernel_native_quantize_q8_1 strata_vk_kernel_gemv strata_vk_kernel_gemv_bf16 strata_vk_kernel_conv4_silu strata_vk_kernel_elementwise strata_vk_kernel_head_norm_rope strata_vk_kernel_store_f16 strata_vk_kernel_store_q8 strata_vk_kernel_likeliest strata_vk_poly_kernels strata_vk_runtime strata_vk_compat strata_vk_stubs)   # stubs LAST: missing() for the poly trap lib; real launchers already resolved
# strata_vk_poly_kernels supplies the host-defined sum_threads() the rms_norm launcher asks for; its
# traps stay dormant here (the test calls only ported entry points).
add_test(NAME poly_kernels_vk_parity COMMAND poly_kernels_vk_parity)

# Task 2.5: gdn_step parity (host-reference transcription of the five-kernel chain, both arms).
add_executable(poly_gdn_vk_parity src/tests/poly_gdn_vk_parity.cpp)
target_include_directories(poly_gdn_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(poly_gdn_vk_parity PRIVATE strata_vk_kernel_gdn strata_vk_poly_kernels strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME poly_gdn_vk_parity COMMAND poly_gdn_vk_parity)

# Task 2.11: poly attend parity - the general fp16-KV chain (score reg<4,1> / softmax / value).
add_executable(poly_attend_vk_parity src/tests/poly_attend_vk_parity.cpp)
target_include_directories(poly_attend_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(poly_attend_vk_parity PRIVATE strata_vk_kernel_attend strata_vk_kernel_attend_batch strata_vk_kernel_store_q8 strata_vk_kernel_store_q8 strata_vk_blas strata_vk_poly_kernels strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME poly_attend_vk_parity COMMAND poly_attend_vk_parity)

# Phase 3 (attempt 2): the GPU tiled GEMM's micro-parity gate - GPU arm vs the ordered-fp32 CPU
# reference through the same public cublas surface (arm-switch via strata_vk_blas_use_gpu), all
# compiled trans/f16 variants + strided batch + alpha/beta {0,1}, rel 1e-5, plus the 2048^3 bench.
add_executable(vk_blas_gpu_parity src/tests/vk_blas_gpu_parity.cpp)
target_include_directories(vk_blas_gpu_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat)
target_link_libraries(vk_blas_gpu_parity PRIVATE strata_vk_blas strata_vk_runtime strata_vk_compat)
add_test(NAME vk_blas_gpu_parity COMMAND vk_blas_gpu_parity)

# Task 2.11: the arena's piece-align law - every region <= max allocation is single-piece by
# construction (arena_add bumps the cursor past a short tail); oversize regions still chain and
# keep the named full-span rejection. The bind check rides kernel_launch_sized's piece_of loop.
add_executable(vk_piece_align src/tests/vk_piece_align.cpp)
target_include_directories(vk_piece_align PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(vk_piece_align PRIVATE strata_vk_kernel_store_f16 strata_vk_runtime)
add_test(NAME vk_piece_align COMMAND vk_piece_align)

# scratch diagnostic (not in ctest): one known Q8_1 block, raw bytes.
add_executable(quant_dump src/tests/quant_dump.cpp)
target_include_directories(quant_dump PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(quant_dump PRIVATE strata_vk_kernel_native_quantize_q8_1 strata_vk_runtime strata_vk_compat)

# ---- Task 1.2's proof: the trap roster. Arm 1 (default): calling an unported entry point names it
# and stops the run (exit 86) — checked by a shell wrapper so ctest sees both the name and the code.
# Arm 2 (STRATA_VK_STUBS=log): one STUB line per entry, the call returns.
add_executable(vk_stubs_trap src/tests/vk_stubs_trap.cpp)
target_include_directories(vk_stubs_trap PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vk_stubs_trap PRIVATE strata_vk_stubs)
# PASS_REGULAR_EXPRESSION makes ctest ignore the exit code (the trap's _Exit(86) is what the message
# below witnesses; the exit code itself is asserted in the test program's own output on the log arm).
add_test(NAME vk_stubs_trap COMMAND vk_stubs_trap)
add_test(NAME vk_stubs_trap_log COMMAND vk_stubs_trap log)
set_tests_properties(vk_stubs_trap PROPERTIES PASS_REGULAR_EXPRESSION "strata::kernels::rope_neox_apply has no Vulkan implementation yet")
set_tests_properties(vk_stubs_trap_log PROPERTIES ENVIRONMENT "STRATA_VK_STUBS=log"
  PASS_REGULAR_EXPRESSION "strata-vk: STUB strata::kernels::rope_neox_apply")

# ---- the core twins (Task 1.3): device.hpp / pinned.hpp / vmm.hpp contracts on Vulkan.
# vk_device_impl.cpp implements include/strata/core/device.hpp over strata::vk (src/core/device.cu is
# NOT compiled by this backend); vk_pinned.cpp is pinned.cu's body carried unchanged against the compat
# layer with the PCIe probe routed to a named skip; vk_vmm.cpp gives the elastic-K/V interface a
# grow-never arena fallback. PinnedRing (pinned_ring.hpp) is header-inline over the compat calls.
add_library(strata_vk_core STATIC
  src/core/vk_device_impl.cpp
  src/core/vk_pinned.cpp
  src/core/vk_vmm.cpp)
target_include_directories(strata_vk_core PUBLIC
  ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_vk_core PUBLIC strata_vk_compat)

# Phase 4.2: the capture layer pinned alone (record/replay bits vs eager; destroy; flags)
add_executable(vk_graph_capture src/tests/vk_graph_capture.cpp)
target_include_directories(vk_graph_capture PRIVATE ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(vk_graph_capture PRIVATE strata_vk_kernel_store_f16 strata_vk_runtime strata_vk_compat)
add_test(NAME vk_graph_capture COMMAND vk_graph_capture)

# Task 4.2: events with real GPU timestamps, pinned by execution on BOTH arms (gpu-timestamp
# node vs the host-clock fallback) — elapsed() must be >0, plausible and never fake-negative.
add_executable(vk_event_timing src/tests/vk_event_timing.cpp)
target_include_directories(vk_event_timing PRIVATE ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR}/spv)
target_link_libraries(vk_event_timing PRIVATE strata_vk_kernel_store_f16 strata_vk_runtime strata_vk_compat)
add_test(NAME vk_event_timing COMMAND vk_event_timing)
add_test(NAME vk_event_timing_host_arm COMMAND vk_event_timing)
set_tests_properties(vk_event_timing_host_arm PROPERTIES ENVIRONMENT "STRATA_VK_NO_GPU_EVENTS=1")

add_executable(vk_core_smoke src/tests/vk_core_smoke.cpp ${STRATA_ROOT}/src/platform/memory.cpp)
target_include_directories(vk_core_smoke PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vk_core_smoke PRIVATE strata_vk_core)
add_test(NAME vk_core_smoke COMMAND vk_core_smoke)

# ---- Task 1.1's compile proof: TWO real engine host files (src/core/layout.cpp, src/core/weights.cpp -
# they call cudaMalloc/cudaMemcpy/cudaHostAlloc straight through <cuda_runtime.h>) compiled UNCHANGED
# against vulkan_compat, plus a smoke main that exercises the arena round-trip and the cublas CPU fallback.
# No CUDA toolkit is on this box: if this links, the compat surface is real.  device.cu/pinned.cu/graph.cpp
# are NOT in this target - their Vulkan twins arrive in Task 1.3.
add_executable(vk_compat_smoke
  src/tests/vk_compat_smoke.cpp
  ${STRATA_ROOT}/src/core/layout.cpp
  ${STRATA_ROOT}/src/core/weights.cpp
  ${STRATA_ROOT}/src/platform/memory.cpp)
target_include_directories(vk_compat_smoke PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vk_compat_smoke PRIVATE strata_vk_compat)
add_test(NAME vk_compat_smoke COMMAND vk_compat_smoke)

# ---- Task 1.4: anystrata-gguf-vk - the engine's strata-poly target (root CMakeLists.txt:2059) mirrored
# onto Vulkan with the host sources UNCHANGED.
#
# The .cu libraries of the CUDA target are NOT compiled here. src/poly/kernels.cu and kernels_dsv4.cu hold
# the host wrappers AND the __global__ kernels in one TU - with no nvcc, the sycl port's "migrated copy"
# rule lands here as the trap roster: include/strata/poly/kernels.hpp's whole contract is defined by name
# (src/poly/stubs_gen.cpp, generated by tools/gen_anystrata_stubs.py), plus host-only parts carried honestly:
# sum_threads/attend_split_floats are pure arithmetic and blas_create/blas_destroy is the compat cuBLAS
# handle's lifecycle (a real host library here - the CPU fallback GEMM). strata_poly_mmq (llama.cpp's
# ggml-cuda MMQ) is trapped by its twin src/poly/mmq_vk.cpp: fits() answers the honest false (no MMQ tile
# built for this backend yet; PORT-STATUS: mmq prompt kernels trapped, Phase 3 covers prefill), the
# constructor and kernel sites name themselves. strata_kernels' 49 CUDA .cu files are already replaced by
# strata_vk_stubs (Task 1.2); graph.cpp compiles with its cudaGraph calls landing on the compat graph
# traps, and --no-graphs keeps the engine from reaching them; the driver-API VMM sites in engine.cpp
# resolve to the compat cuda.h's "not supported" answers, which trip engine.cpp's own vmm_ off-switch to
# the arena path (vulkan/include/strata/vulkan_compat/cuda.h). device.cu/pinned.cu -> the Task-1.3 twins.
# ggml-base + ggml-cpu come from the same pinned llama.cpp checkout the CUDA build uses (the CPU experts).
find_package(Threads REQUIRED)
set(STRATA_VK_GGML_DIR ${STRATA_ROOT}/third_party/llama.cpp/ggml CACHE PATH "ggml checkout for anystrata-gguf-vk")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
add_subdirectory(${STRATA_VK_GGML_DIR} ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)

add_library(strata_vk_poly_kernels STATIC src/poly/stubs_gen.cpp src/poly/mmq_vk.cpp)
target_include_directories(strata_vk_poly_kernels PUBLIC
  ${STRATA_ROOT}/include ${STRATA_ROOT}/src/poly
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat)
target_link_libraries(strata_vk_poly_kernels PUBLIC strata_vk_runtime)

# The poly engine's source set and link order (real launchers FIRST, stubs last: the link-order
# rule above), shared by the two engines AND the Task-4.3 port of poly_draft_race_test (same
# sources, same libs, run by hand with a model file — the CUDA build's convention).
set(VK_POLY_ENGINE_SRC
  ${STRATA_ROOT}/src/poly/engine.cpp
  ${STRATA_ROOT}/src/poly/glm5next.cpp
  ${STRATA_ROOT}/src/poly/qwen35.cpp
  ${STRATA_ROOT}/src/poly/qwen4.cpp
  ${STRATA_ROOT}/src/poly/gemma4.cpp
  ${STRATA_ROOT}/src/poly/deepseek4.cpp
  ${STRATA_ROOT}/src/poly/lfm2moe.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/gr_read_qwen4_vk.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_norm_qwen4_vk.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_silu_qwen4_vk.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_write_qwen4_vk.cpp
  ${STRATA_ROOT}/src/poly/cpu_experts.cpp
  ${STRATA_ROOT}/src/core/conversation_memory.cpp
  ${STRATA_ROOT}/src/core/graph.cpp          # cudaGraph* -> compat graph traps (--no-graphs stays off them)
  ${STRATA_ROOT}/src/core/weights.cpp
  ${STRATA_ROOT}/src/core/layout.cpp
  ${STRATA_ROOT}/src/platform/memory.cpp
  ${STRATA_ROOT}/src/spec/suffix_drafter.cpp
  ${STRATA_ROOT}/src/spec/controller.cpp
  ${STRATA_ROOT}/src/spec/draft_policy.cpp
  ${STRATA_ROOT}/src/spec/draft_source.cpp)
set(VK_POLY_ENGINE_LIBS
  strata_vk_kernel_s2_gemv strata_vk_kernel_dequant_s2   # real launchers FIRST (link-order rule above)
  strata_vk_kernel_copy2 strata_vk_kernel_rms_norm strata_vk_kernel_native_quantize_q8_1
  strata_vk_kernel_native_mmvq
  strata_vk_kernel_gemv strata_vk_kernel_gemv_bf16 strata_vk_kernel_conv4_silu strata_vk_kernel_gdn strata_vk_kernel_elementwise
  strata_vk_kernel_head_norm_rope strata_vk_kernel_store_f16 strata_vk_kernel_store_q8 strata_vk_kernel_store_f16_at strata_vk_kernel_store_q8_at strata_vk_kernel_attend strata_vk_kernel_attend_batch strata_vk_kernel_likeliest
  strata_vk_kernel_bf16_to_f32 strata_vk_kernel_gemm_f32
  strata_vk_kernel_qwen4_gr
  strata_vk_poly_kernels strata_vk_core
  ggml-cpu ggml-base)

add_executable(anystrata-gguf-vk
  ${STRATA_ROOT}/src/poly/main.cpp
  ${VK_POLY_ENGINE_SRC})
target_include_directories(anystrata-gguf-vk PRIVATE ${STRATA_ROOT}/include ${STRATA_VK_GGML_DIR}/include)
target_link_libraries(anystrata-gguf-vk PRIVATE
  ${VK_POLY_ENGINE_LIBS}
  strata_vk_compat strata_vk_stubs                      # stubs last: they only let the link complete
  Threads::Threads)

# Task 4.3's other half: poly_draft_race_test ported (CUDA's own src/poly/draft_race_test.cpp,
# UNCHANGED, linked against the Vulkan engine set). "Does a read with the draft block repeat bit
# for bit?" — the graphs-default law this task asked for, run by hand with a model file like the
# CUDA build's: poly_draft_race_test VK-ENGINE-MODEL.gguf [RUNS]. Exit 0 every run matched the
# first; 3 SKIP when the read gave the draft block too few calls to show the race.
add_executable(poly_draft_race_test_vk
  ${STRATA_ROOT}/src/poly/draft_race_test.cpp
  ${VK_POLY_ENGINE_SRC})
target_include_directories(poly_draft_race_test_vk PRIVATE ${STRATA_ROOT}/include ${STRATA_VK_GGML_DIR}/include)
target_link_libraries(poly_draft_race_test_vk PRIVATE
  ${VK_POLY_ENGINE_LIBS}
  strata_vk_compat strata_vk_stubs
  Threads::Threads)

# ---- Phase 7.1 (first rung): anystrata-pack-vk — the pack engine's link shape on Vulkan ----
# The Task-1.4 recipe applied to the qwen4exp/pack engine (src/program/generate.cpp, UNCHANGED: it
# syntax-compiles against the compat layer clean). The CUDA target links strata_engine + strata_prefill
# + strata_spec + strata_qwen35; here the .cu libraries are replaced the same way as for poly:
#  - strata_kernels (49 CUDA .cu files): ALREADY replaced by strata_vk_stubs (Task 1.2), the whole
#    strata::kernels surface trapped by name;
#  - strata_prefill's kernels (prefill/gemm.cu, kernels.cu: 61 __global__ between them): trapped by the
#    generated roster vulkan/src/pack/stubs_gen.cpp (tools/gen_pack_stubs.py over prefill/kernels.hpp,
#    gemm.hpp, moe_mmq.hpp — 31 free launchers); prefill.cpp itself is pure host and compiles unchanged;
#  - strata_qwen35 (q36_engine.cu, 4k lines, kernels TU-internal): its whole public contract is one
#    function (strata::qwen35::run) — trapped at that seam (q36_run_trap.cpp): the family says so loudly;
#  - remote_expert_opt.cu (2 kernels, --remote-expert-opt only): method-level traps (remote_expert_opt_trap.cpp);
#  - strata_engine's other TUs are pure host: layer.cpp's one __global__ sits inside a CUDA guard.
# The link today is EXPECTED to halt at the first demanded pack kernel: the traps ARE the roster, and
# the halt point advancing is the bring-up bar (PORT-STATUS 'model-demanded order', Phase 0's method).
# Model files (docs/MODEL-FILES.md): GGUF shards on external media, the pack tree + mtp/ built by
# tools/iq_pack.py into ~/models (mtp from robertkarl/UnbiasedStrataPacks).
add_library(strata_vk_pack_stubs STATIC
  src/pack/stubs_gen.cpp src/pack/q36_run_trap.cpp src/pack/remote_expert_opt_trap.cpp)

# Phase 7.1 leg 9: the real Gemm on this backend (compat cublas = vk_blas's GPU tiles + ordered CPU
# fallback); the library sits BEFORE the pack stubs on the link so its symbols win; Gemm::native
# still lands on strata::kernels::dequant_f16's named trap (PORT-STATUS row 30) — the honest frontier.
add_library(strata_vk_pack_gemm STATIC src/pack/gemm_vk.cpp)
target_include_directories(strata_vk_pack_gemm PUBLIC
  ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat)
target_link_libraries(strata_vk_pack_gemm PUBLIC strata_vk_runtime strata_vk_blas)
target_include_directories(strata_vk_pack_stubs PUBLIC
  ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat)
target_link_libraries(strata_vk_pack_stubs PUBLIC strata_vk_runtime)

set(VK_PACK_ENGINE_SRC
  ${STRATA_ROOT}/src/core/layer.cpp
  ${STRATA_ROOT}/src/core/session.cpp
  ${STRATA_ROOT}/src/core/expert_source.cpp
  ${STRATA_ROOT}/src/core/remote_experts.cpp
  ${STRATA_ROOT}/src/core/expert_cache.cpp
  ${STRATA_ROOT}/src/core/native_head.cpp
  ${STRATA_ROOT}/src/core/native_dense.cpp
  ${STRATA_ROOT}/src/core/verify.cpp
  ${STRATA_ROOT}/src/core/mtp.cpp
  ${STRATA_ROOT}/src/core/conversation_snapshot.cpp
  ${STRATA_ROOT}/src/core/conversation_state.cpp
  ${STRATA_ROOT}/src/core/conversation_memory.cpp
  ${STRATA_ROOT}/src/core/peer_experts.cpp
  ${STRATA_ROOT}/src/core/arch_defaults.cpp
  ${STRATA_ROOT}/src/core/vmm.cpp
  ${STRATA_ROOT}/src/core/conversation_file.cpp
  ${STRATA_ROOT}/src/prefill/prefill.cpp
  ${STRATA_ROOT}/src/spec/suffix_drafter.cpp
  ${STRATA_ROOT}/src/spec/controller.cpp
  ${STRATA_ROOT}/src/spec/draft_policy.cpp
  ${STRATA_ROOT}/src/spec/draft_source.cpp
  ${STRATA_ROOT}/src/core/weights.cpp
  ${STRATA_ROOT}/src/core/layout.cpp
  ${STRATA_ROOT}/src/platform/memory.cpp
  ${STRATA_ROOT}/src/core/graph.cpp
  # ngram.cpp/PleTable: host-only by its own CMake note (it lives in strata_kernels only to share
  # geometry constants with ple.cu); compile unchanged, like prefill.cpp.
  ${STRATA_ROOT}/src/kernels/ngram.cpp
  ${STRATA_ROOT}/src/ngram/ple_reader.cpp    # PleReader: host-side mmap/SSSE3 (0 CUDA constructs); same rule as ngram.cpp
  ${STRATA_ROOT}/src/platform/direct_file.cpp)  # the O_DIRECT reader behind it: host, _WIN32 branches aside
# strata_kernels_cpu's four .cpp files, compiled here with the same per-file ISA flags the CUDA build
# uses (the pool probes at runtime; gfx1013's host has AVX-512 per PORT-NOTES) — not a CUDA target,
# so it does not exist in this subproject.
add_library(strata_vk_kernels_cpu STATIC
  ${STRATA_ROOT}/src/kernels/cpu/expert.cpp
  ${STRATA_ROOT}/src/kernels/cpu/pool.cpp
  ${STRATA_ROOT}/src/kernels/cpu/expert_layout.cpp
  ${STRATA_ROOT}/src/kernels/cpu/q2_avx2.cpp
  ${STRATA_ROOT}/src/kernels/cpu/native_expert.cpp
  ${STRATA_ROOT}/src/kernels/cpu/iq_avx512.cpp
  ${STRATA_ROOT}/src/kernels/cpu/iq_avx2.cpp
  ${STRATA_ROOT}/src/kernels/cpu/kq_avx2.cpp
  ${STRATA_ROOT}/src/kernels/cpu/kq_avx1.cpp
  ${STRATA_ROOT}/src/kernels/cpu/q2_avx1.cpp
  ${STRATA_ROOT}/src/kernels/cpu/iq_avx1.cpp
  ${STRATA_ROOT}/src/kernels/cpu/nvfp4_avx512.cpp
  ${STRATA_ROOT}/src/kernels/cpu/nvfp4_avx2.cpp
  ${STRATA_ROOT}/src/kernels/cpu/tq_cpu.cpp
  ${STRATA_ROOT}/src/kernels/cpu/tq_avx2.cpp
  ${STRATA_ROOT}/src/kernels/cpu/tq_avx512.cpp)
target_include_directories(strata_vk_kernels_cpu PUBLIC ${STRATA_ROOT}/include
  PRIVATE ${STRATA_VK_GGML_DIR}/src ${STRATA_ROOT}/third_party/ggml)   # ggml-common.h + the trellis tq header, like the root target
# the native-IQ expert tier: the same define the root build puts on strata_kernels_cpu's users
# (expert_layout.cpp guards its native path with it at COMPILE time, so the library needs it too)
target_compile_definitions(strata_vk_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)
# the same per-file ISA flags as the root build (strata_kernels_cpu): expert.cpp is the AVX-512 pool,
# the q2/iq/kq *_avx1.cpp files run behind cpu_avx1_ok() on a probe (one library: no static-link cycle)
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/expert.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/iq_avx512.cpp ${STRATA_ROOT}/src/kernels/cpu/nvfp4_avx512.cpp ${STRATA_ROOT}/src/kernels/cpu/tq_avx512.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma")
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/nvfp4_avx2.cpp ${STRATA_ROOT}/src/kernels/cpu/tq_avx2.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/q2_avx2.cpp ${STRATA_ROOT}/src/kernels/cpu/iq_avx2.cpp ${STRATA_ROOT}/src/kernels/cpu/kq_avx2.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/kq_avx1.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx")
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/iq_avx1.cpp
  PROPERTIES COMPILE_OPTIONS "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/q2_avx1.cpp
  PROPERTIES COMPILE_OPTIONS "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")

add_executable(anystrata-pack-vk
  ${STRATA_ROOT}/src/program/generate.cpp
  ${VK_PACK_ENGINE_SRC})
target_include_directories(anystrata-pack-vk PRIVATE
  ${STRATA_ROOT}/include ${STRATA_VK_GGML_DIR}/include ${STRATA_ROOT}/src/poly)
target_compile_definitions(anystrata-pack-vk PRIVATE STRATA_HAVE_QWEN35=1 STRATA_NATIVE_EXPERTS=1)
# Phase 7.1: the ported prefill kernels, each BEFORE strata_vk_pack_stubs so the real definition wins
# the link (gen_pack_stubs.py's own law: "the trap object sits at LINK TAIL").  Without these the engine
# keeps halting on the traps even though the launchers exist and pass parity — measured: nm on the binary
# showed rms_rows/to_f16/moe_combine resolving to libstrata_vk_pack_stubs.a, not to the ported launchers.
set(VK_PACK_PORTED_KERNELS
  strata_vk_kernel_rms_rows
  strata_vk_kernel_to_f16
  strata_vk_kernel_copy_i32
  strata_vk_kernel_round_f16
  strata_vk_kernel_to_bf16
  strata_vk_kernel_f16_to_f32_wide
  strata_vk_kernel_copy_f4          # copy_f32_wide's bulk arm; its launcher also calls copy_i32
  strata_vk_kernel_sums_to_f16
  strata_vk_kernel_gate_attn
  strata_vk_kernel_split_q
  strata_vk_kernel_swiglu_pair
  strata_vk_kernel_gather_rows16
  strata_vk_kernel_moe_combine
  strata_vk_kernel_rope
  strata_vk_kernel_prefill_gdn_gates
  strata_vk_kernel_gdn_conv
  strata_vk_kernel_gr_silu
  strata_vk_kernel_gr_norm
  strata_vk_kernel_gr_mix
  strata_vk_kernel_gr_broadcast
  strata_vk_kernel_gr_write
  strata_vk_kernel_gr_norm_rs
  strata_vk_kernel_route
  strata_vk_kernel_swiglu_interleaved
  strata_vk_kernel_kv_append
  strata_vk_kernel_gr_mix_r
  strata_vk_kernel_iq_dequant
  strata_vk_kernel_k_moe_combine
  strata_vk_kernel_qsa_indexer_append
  strata_vk_kernel_ple_history
  strata_vk_kernel_qsa_decode_attn
  strata_vk_kernel_qsa_block_scores
  strata_vk_kernel_qsa_block_topk
  strata_vk_kernel_ple_ops
  strata_vk_kernel_s2_gemv_q8
  strata_vk_kernel_embedding_gather
  strata_vk_kernel_add_streams_broadcast
  strata_vk_kernel_gr_write_norm_rs
  strata_vk_kernel_gdn_rec)
target_link_libraries(anystrata-pack-vk PRIVATE
  ${VK_PACK_PORTED_KERNELS}
  strata_vk_pack_gemm
  strata_vk_kernels_cpu
  ${VK_POLY_ENGINE_LIBS}
  strata_vk_pack_stubs                          # pack rosters before the global stubs
  strata_vk_compat strata_vk_stubs              # global stubs last: the link tail
  Threads::Threads)

# ---- Phase 7.4 (first rung): anystrata-gguf-ik2-vk — Inkling 2 Mini's link shape on Vulkan ----
# upstream merge 9f75192 brought Maya's standalone CUDA engine (src/ik2: 103 __global__ of its
# own, its own GGUF reader, pool/eviction, cublas users and graph captures — it links NO
# strata_kernels, so the poly/pack rosters cover none of it; CMake guards it CUDA-or-Metal-only).
# The Task-1.4 recipe again, one seam deeper: the .cu files are NOT compiled; the vk copies are
# GENERATED from them (vulkan/tools/migrate_ik2.py: host tree verbatim, the 14 TU-internal
# __global__ bodies -> named traps with exact signatures, <<<launches>>> -> trap calls), and the
# cross-TU contract (ik2_kernels.cuh + ik2_draft.hpp, 109 launchers) is trapped by name by
# vulkan/tools/gen_ik2_stubs.py. The pure-host decodes the load path queries before any kernel
# (block_values / block_bytes / decode_host) are transcribed verbatim (vulkan/src/ik2/host_decode.cpp)
# instead of trapped: trapping them would abort a load CUDA completes. ik2_cpu.cpp /
# ik2_cpu_deep.cpp compile with the root build's exact ISA flags (the IK2_HOST_AVX2 shape).
# The bar for this rung is the pack's: the binary LINKS and halts at the first DEMANDED kernel,
# named. The traps are the roster; the halt point advancing is the progress.
# The ported ik2 kernels (the strata_vk_kernel rule's shape; the launcher needs the engine's
# header dir, so its include is extended after the call). One lib per kernel, all BEFORE the
# stubs on the link: a real launcher wins, an unported name lands on its trap by name.
strata_vk_kernel(ik2_to_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP to_f16.comp
                 LAUNCHER src/ik2/kernels/to_f16_vk.cpp)
strata_vk_kernel(ik2_decode_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP decode_f16.comp
                 LAUNCHER src/ik2/kernels/decode_f16_vk.cpp)
strata_vk_kernel(ik2_rms SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP rms.comp
                 LAUNCHER src/ik2/kernels/rms_vk.cpp)
strata_vk_kernel(ik2_unpack_segments SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP unpack_segments.comp
                 LAUNCHER src/ik2/kernels/unpack_segments_vk.cpp)
strata_vk_kernel(ik2_conv4 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP conv4.comp
                 LAUNCHER src/ik2/kernels/conv4_vk.cpp)
strata_vk_kernel(ik2_prep_qkv_r_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP prep_qkv_r_f16.comp
                 LAUNCHER src/ik2/kernels/prep_qkv_r_vk.cpp)
strata_vk_kernel(ik2_attn_multi_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP attn_multi_f16.comp
                 LAUNCHER src/ik2/kernels/attn_multi_vk.cpp)
strata_vk_kernel(ik2_gate_mul SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP gate_mul.comp
                 LAUNCHER src/ik2/kernels/gate_mul_vk.cpp)
strata_vk_kernel(ik2_attn_res SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP attn_res.comp
                 LAUNCHER src/ik2/kernels/attn_res_vk.cpp)
strata_vk_kernel(ik2_route SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP route.comp
                 LAUNCHER src/ik2/kernels/route_vk.cpp)
strata_vk_kernel(ik2_experts_gate_up_swiglu_g SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP experts_gate_up_swiglu_g.comp
                 LAUNCHER src/ik2/kernels/experts_gate_up_swiglu_g_vk.cpp)
strata_vk_kernel(ik2_experts_down_g SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP experts_down_g.comp
                 LAUNCHER src/ik2/kernels/experts_down_g_vk.cpp)
strata_vk_kernel(ik2_moe_combine SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP moe_combine.comp
                 LAUNCHER src/ik2/kernels/moe_combine_vk.cpp)
strata_vk_kernel(ik2_argmax SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP argmax.comp
                 LAUNCHER src/ik2/kernels/argmax_vk.cpp)
strata_vk_kernel(ik2_experts_gate_up_swiglu SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP experts_gate_up_swiglu_g.comp
                 LAUNCHER src/ik2/kernels/experts_gate_up_swiglu_vk.cpp)
strata_vk_kernel(ik2_experts_down SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP experts_down_g.comp
                 LAUNCHER src/ik2/kernels/experts_down_vk.cpp)
strata_vk_kernel(ik2_attn_probs SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP attn_probs.comp
                 LAUNCHER src/ik2/kernels/attn_probs_vk.cpp)
strata_vk_kernel(ik2_row_moves SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP row_moves.comp
                 LAUNCHER src/ik2/kernels/row_moves_vk.cpp)
strata_vk_kernel(ik2_swiglu_cap SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP swiglu_cap.comp
                 LAUNCHER src/ik2/kernels/swiglu_cap_vk.cpp)
strata_vk_kernel(ik2_softcap SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP softcap.comp
                 LAUNCHER src/ik2/kernels/softcap_vk.cpp)
strata_vk_kernel(ik2_loop_dots SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP loop_dots.comp
                 LAUNCHER src/ik2/kernels/loop_gates_vk.cpp)
strata_vk_kernel(ik2_loop_apply SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP loop_apply.comp
                 LAUNCHER src/ik2/kernels/loop_gates_vk.cpp)
strata_vk_kernel(ik2_loop_mix_blend SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP loop_mix_blend.comp
                 LAUNCHER src/ik2/kernels/loop_gates_vk.cpp)
# the one launcher TU includes all three spv headers: every lib must see all three generated
add_dependencies(strata_vk_kernel_ik2_loop_dots ik2_loop_apply.spv_h ik2_loop_mix_blend.spv_h)
add_dependencies(strata_vk_kernel_ik2_loop_apply ik2_loop_dots.spv_h ik2_loop_mix_blend.spv_h)
add_dependencies(strata_vk_kernel_ik2_loop_mix_blend ik2_loop_dots.spv_h ik2_loop_apply.spv_h)
# batch 1 (RESUME-7.4): the five elementwise kernels share one .comp + one launcher TU
strata_vk_kernel(ik2_elem5 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP elem5.comp
                 LAUNCHER src/ik2/kernels/elem5_vk.cpp)
# rms_multi: its own launcher TU against the SAME rms.spv (the CUDA test's bit-exact-to-rms law)
strata_vk_kernel(ik2_rms_multi SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP rms.comp
                 LAUNCHER src/ik2/kernels/rms_multi_vk.cpp)
strata_vk_kernel(ik2_rope_neox SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP rope_neox.comp
                 LAUNCHER src/ik2/kernels/rope_neox_vk.cpp)
strata_vk_kernel(ik2_mix_rms SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP mix_rms.comp
                 LAUNCHER src/ik2/kernels/mix_rms_vk.cpp)
strata_vk_kernel(ik2_moe_combine16_cha SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP moe_combine16_cha.comp
                 LAUNCHER src/ik2/kernels/moe_combine16_cha_vk.cpp)
strata_vk_kernel(ik2_route2 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP route2.comp
                 LAUNCHER src/ik2/kernels/route2_vk.cpp)
strata_vk_kernel(ik2_cand_topk SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP cand_topk.comp
                 LAUNCHER src/ik2/kernels/cand_topk_vk.cpp)
strata_vk_kernel(ik2_rnn SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP rnn.comp
                 LAUNCHER src/ik2/kernels/rnn_vk.cpp)
strata_vk_kernel(ik2_moe_combine_conv SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP moe_combine_conv.comp
                 LAUNCHER src/ik2/kernels/moe_combine_conv_vk.cpp)
strata_vk_kernel(ik2_mv SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP mv.comp
                 LAUNCHER src/ik2/kernels/mv_vk.cpp)
strata_vk_kernel(ik2_unpack_kv_fp8 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP unpack_kv_fp8.comp
                 LAUNCHER src/ik2/kernels/unpack_kv_fp8_vk.cpp)
strata_vk_kernel(ik2_rms_f16 SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/ik2/kernels COMP rms.comp
                 LAUNCHER src/ik2/kernels/rms_f16_vk.cpp)
foreach(_k ik2_to_f16 ik2_decode_f16 ik2_rms ik2_rms_f16 ik2_conv4 ik2_prep_qkv_r_f16 ik2_attn_multi_f16 ik2_gate_mul ik2_attn_res ik2_route ik2_experts_gate_up_swiglu_g ik2_experts_down_g ik2_moe_combine ik2_argmax ik2_experts_gate_up_swiglu ik2_experts_down ik2_attn_probs ik2_row_moves ik2_swiglu_cap ik2_softcap ik2_loop_dots ik2_loop_apply ik2_loop_mix_blend ik2_elem5 ik2_rms_multi ik2_rope_neox ik2_mix_rms ik2_moe_combine16_cha ik2_route2 ik2_cand_topk ik2_rnn ik2_moe_combine_conv ik2_mv ik2_unpack_kv_fp8)
  target_include_directories(strata_vk_kernel_${_k} PUBLIC ${STRATA_ROOT}/src/ik2
    ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat)   # ik2_kernels.cuh includes <cuda_runtime.h>
endforeach()

add_library(strata_vk_ik2_stubs STATIC
  src/ik2/stubs_gen.cpp src/ik2/host_decode.cpp src/ik2/host_queries.cpp)
target_include_directories(strata_vk_ik2_stubs PUBLIC
  ${STRATA_ROOT}/include ${STRATA_ROOT}/src/ik2 ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/vulkan_compat)
target_link_libraries(strata_vk_ik2_stubs PUBLIC strata_vk_runtime)

# Phase 7.4: the ik2 decode parity suite (tests/ik2_kernels_test.cu's decode leg ported to the
# vk contract: bit-for-bit vs decode_host + the SSE2 RNE round — the same instruction CUDA's
# __float2half_rn emits on x86-64, so the bound is exactness, not tolerance).
add_executable(ik2_decode_f16_vk_parity src/tests/ik2_decode_f16_vk_parity.cpp)
target_include_directories(ik2_decode_f16_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_decode_f16_vk_parity PRIVATE -mf16c)
target_link_libraries(ik2_decode_f16_vk_parity PRIVATE strata_vk_kernel_ik2_decode_f16 strata_vk_runtime strata_vk_compat
  strata_vk_ik2_stubs)   # host_decode.o: the block tables + the decode_host reference (link tail: no trap object gets pulled)
add_test(NAME ik2_decode_f16_vk_parity COMMAND ik2_decode_f16_vk_parity --selftest)
add_executable(ik2_unpack_segments_vk_parity src/tests/ik2_unpack_segments_vk_parity.cpp)
target_include_directories(ik2_unpack_segments_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_unpack_segments_vk_parity PRIVATE strata_vk_kernel_ik2_unpack_segments strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_unpack_segments_vk_parity COMMAND ik2_unpack_segments_vk_parity)

# Phase 7.1: the pack path's first ported kernel, against a double reference (not another engine —
# there is no CUDA box for this family).  The padded case is the one that matters: a port that
# conflated cols with ld would pass a square test and corrupt the row tail here.
add_executable(pack_rms_rows_vk_parity src/tests/pack_rms_rows_vk_parity.cpp)
target_include_directories(pack_rms_rows_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_rms_rows_vk_parity PRIVATE strata_vk_kernel_rms_rows strata_vk_runtime strata_vk_compat)
add_test(NAME pack_rms_rows_vk_parity COMMAND pack_rms_rows_vk_parity)

# Phase 7.1: to_f16 is BIT-EXACT — f32->f16 rounding is a deterministic function of the input bits,
# with no accumulation order to match, so the test compares words against two independent host
# spellings (SSE2 cvtps_ph and a hand-written RNE) rather than a relative band.
add_executable(pack_to_f16_vk_parity src/tests/pack_to_f16_vk_parity.cpp)
target_include_directories(pack_to_f16_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(pack_to_f16_vk_parity PRIVATE -mf16c)   # the SSE2 RNE reference (the ik2_rms parity precedent)
target_link_libraries(pack_to_f16_vk_parity PRIVATE strata_vk_kernel_to_f16 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_to_f16_vk_parity COMMAND pack_to_f16_vk_parity)

# Phase 7.1: round_f16 and copy_i32 are both BIT-EXACT — neither has an accumulation order, so the
# tests compare words against independent host references rather than a relative band.
add_executable(pack_round_f16_vk_parity src/tests/pack_round_f16_vk_parity.cpp)
target_include_directories(pack_round_f16_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(pack_round_f16_vk_parity PRIVATE -mf16c)   # the SSE2 RNE reference
target_link_libraries(pack_round_f16_vk_parity PRIVATE strata_vk_kernel_round_f16 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_round_f16_vk_parity COMMAND pack_round_f16_vk_parity)

add_executable(pack_copy_i32_vk_parity src/tests/pack_copy_i32_vk_parity.cpp)
target_include_directories(pack_copy_i32_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_copy_i32_vk_parity PRIVATE strata_vk_kernel_copy_i32 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_copy_i32_vk_parity COMMAND pack_copy_i32_vk_parity)

# Phase 7.1: to_bf16 is BIT-EXACT — BF16 rounding has no accumulation order, so the test compares
# words against an independent host spelling and separately checks the hi+lo reconstruction property
# (~1e-5 of the FP32 value, the source's own claim at kernels.cu:40-41).
add_executable(pack_to_bf16_vk_parity src/tests/pack_to_bf16_vk_parity.cpp)
target_include_directories(pack_to_bf16_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_to_bf16_vk_parity PRIVATE strata_vk_kernel_to_bf16 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_to_bf16_vk_parity COMMAND pack_to_bf16_vk_parity)

# Phase 7.1: f16_to_f32_wide is BIT-EXACT — widening f16 to f32 is exact, so the test compares words
# and additionally pins the GROUP layout (a swapped half would widen correctly but land wrong) and the
# truncated tail (n/8 groups; a partial group must stay untouched, as CUDA's integer division does).
add_executable(pack_f16_to_f32_wide_vk_parity src/tests/pack_f16_to_f32_wide_vk_parity.cpp)
target_include_directories(pack_f16_to_f32_wide_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_f16_to_f32_wide_vk_parity PRIVATE strata_vk_kernel_f16_to_f32_wide strata_vk_runtime strata_vk_compat)
add_test(NAME pack_f16_to_f32_wide_vk_parity COMMAND pack_f16_to_f32_wide_vk_parity)

# Phase 7.1: copy_f32_wide — exact word compare, and every ragged residue (tail=1,2,3) plus n<4 where
# ONLY the copy_i32 tail path runs.  Skipping that half would leave up to three floats uncopied: a
# silent wrong answer invisible to any test whose n is a multiple of four.
add_executable(pack_copy_f32_wide_vk_parity src/tests/pack_copy_f32_wide_vk_parity.cpp)
target_include_directories(pack_copy_f32_wide_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
# copy_f32_wide's launcher CALLS copy_i32 for the trailing partial group, so that kernel's
# library is a link dependency too — not just copy_f4's.
target_link_libraries(pack_copy_f32_wide_vk_parity PRIVATE strata_vk_kernel_copy_f4 strata_vk_kernel_copy_i32 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_copy_f32_wide_vk_parity COMMAND pack_copy_f32_wide_vk_parity)

# Phase 7.1: sums_to_f16 is BIT-EXACT, and the two properties that separate it from to_f16 are checked
# explicitly: values past +-65504 SATURATE rather than overflowing to infinity, and NaN survives as NaN
# (GLSL clamp() would destroy it).  A test over finite values only would notice neither.
add_executable(pack_sums_to_f16_vk_parity src/tests/pack_sums_to_f16_vk_parity.cpp)
target_include_directories(pack_sums_to_f16_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_sums_to_f16_vk_parity PRIVATE strata_vk_kernel_sums_to_f16 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_sums_to_f16_vk_parity COMMAND pack_sums_to_f16_vk_parity)

# Phase 7.1: gate_attn — the case that matters reads the query's SECOND half with the halves differing
# by a KNOWN factor, so a port reading the first half fails measurably rather than by noise.  A padded
# ld16 catches ignoring the output stride (every token but the first would move).
add_executable(pack_gate_attn_vk_parity src/tests/pack_gate_attn_vk_parity.cpp)
target_include_directories(pack_gate_attn_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gate_attn_vk_parity PRIVATE strata_vk_kernel_gate_attn strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gate_attn_vk_parity COMMAND pack_gate_attn_vk_parity)

# Phase 7.1: split_q is BIT-EXACT — a pure gather with no arithmetic.  The distinct-halves case makes
# the second half differ by a known factor, so reading the wrong half (+256+d, gate_attn's) fails
# measurably instead of by noise; uniform random data would not distinguish them reliably.
add_executable(pack_split_q_vk_parity src/tests/pack_split_q_vk_parity.cpp)
target_include_directories(pack_split_q_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_split_q_vk_parity PRIVATE strata_vk_kernel_split_q strata_vk_runtime strata_vk_compat)
add_test(NAME pack_split_q_vk_parity COMMAND pack_split_q_vk_parity)

# Phase 7.1: swiglu_pair — f16 output, so the decode applies the SIGN BIT (gate_attn's third bug) and
# the band reflects f16's half-ulp plus CUDA's __expf vs GLSL exp().  Saturation and NaN preservation
# are checked explicitly: hf_sat clamps to +-65504 but keeps NaN, unlike to_f16's plain hf().
add_executable(pack_swiglu_pair_vk_parity src/tests/pack_swiglu_pair_vk_parity.cpp)
target_include_directories(pack_swiglu_pair_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_swiglu_pair_vk_parity PRIVATE strata_vk_kernel_swiglu_pair strata_vk_runtime strata_vk_compat)
add_test(NAME pack_swiglu_pair_vk_parity COMMAND pack_swiglu_pair_vk_parity)

# Phase 7.1: gather_rows16 is exact — a row gather with no arithmetic.  The indirection IS the test:
# identity would pass even if src[] were ignored, so reversed / shuffled / REPEATED-source cases follow.
# Repeated entries matter because two destination rows may draw from the same source row.
add_executable(pack_gather_rows16_vk_parity src/tests/pack_gather_rows16_vk_parity.cpp)
target_include_directories(pack_gather_rows16_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gather_rows16_vk_parity PRIVATE strata_vk_kernel_gather_rows16 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gather_rows16_vk_parity COMMAND pack_gather_rows16_vk_parity)

# Phase 7.1: moe_combine — the FMA chain in k order and __expf vs GLSL exp() both land in the last bits,
# so the band is the in-tree f32 one (2e-5) rather than exact.  Both row_sd arms are tested: ignoring the
# optional per-row scale would produce plausible numbers from real data.
add_executable(pack_moe_combine_vk_parity src/tests/pack_moe_combine_vk_parity.cpp)
target_include_directories(pack_moe_combine_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_moe_combine_vk_parity PRIVATE strata_vk_kernel_moe_combine strata_vk_runtime strata_vk_compat)
add_test(NAME pack_moe_combine_vk_parity COMMAND pack_moe_combine_vk_parity)

# Phase 7.1: rope — the grid is T*heads (one warp per row), NOT an element count, and the rotation is
# IN PLACE.  Both scaling branches are covered: `none`/linear leave ext_factor at 0, yarn turns on the
# ramp and mscale's log term, which must not apply otherwise.
add_executable(pack_rope_vk_parity src/tests/pack_rope_vk_parity.cpp)
target_include_directories(pack_rope_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
# rope's launcher CALLS rope_table_for() and mrope_table(), which live in native_rope.cu on CUDA
# and are defined by the host-side registry in missing.cpp here.  Without strata_vk_stubs the link
# fails with undefined references; the registry answers {} unless STRATA_ROPE_TABLE=1, matching
# CUDA's opt-in rule, so the analytic path runs in these cases.
target_link_libraries(pack_rope_vk_parity PRIVATE strata_vk_kernel_rope strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME pack_rope_vk_parity COMMAND pack_rope_vk_parity)

# Phase 7.1: gdn_gates — the softplus LINEAR branch above v=20 is checked explicitly (dropping it
# overflows rather than losing precision), and the log1p tail at very negative v, which a naive
# log(1+exp(v)) port FAILS.  Both halves of `ab` differing by a known factor catches reading one twice.
add_executable(pack_gdn_gates_vk_parity src/tests/pack_gdn_gates_vk_parity.cpp)
target_include_directories(pack_gdn_gates_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gdn_gates_vk_parity PRIVATE strata_vk_kernel_prefill_gdn_gates strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gdn_gates_vk_parity COMMAND pack_gdn_gates_vk_parity)

# Phase 7.1: gdn_conv — the STATE case is the point: two calls on the same history buffer, since a port
# that ignored the write-back passes a single-call test and fails here.  Absolute bands (the conv's
# outputs are O(1) and the norm rescales to unit RMS, so a relative band on a near-zero element dominates).
add_executable(pack_gdn_conv_vk_parity src/tests/pack_gdn_conv_vk_parity.cpp)
target_include_directories(pack_gdn_conv_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gdn_conv_vk_parity PRIVATE strata_vk_kernel_gdn_conv strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gdn_conv_vk_parity COMMAND pack_gdn_conv_vk_parity)

# Phase 7.1: gr_silu — BIT-EXACT on the image, and the hi+lo RECONSTRUCTION is checked as a property
# (~1e-5 of the FP32 value, the source's own claim at kernels.cu:40-41).  The /HC division is part of
# the contract: dropping it scales every value by 4 and still looks like a plausible activation.
add_executable(pack_gr_silu_vk_parity src/tests/pack_gr_silu_vk_parity.cpp)
target_include_directories(pack_gr_silu_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_silu_vk_parity PRIVATE strata_vk_kernel_gr_silu strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_silu_vk_parity COMMAND pack_gr_silu_vk_parity)

# Phase 7.1: gr_norm — the per-stream weights (w[c*N+d]) differ by a KNOWN factor so a shared-row port
# fails loudly; both image formats are covered, and the residual is checked against the UNCONVERTED image
# in both modes (CUDA's asymmetry at :122).  Errors scale by each ROW's magnitude, not a fixed floor.
add_executable(pack_gr_norm_vk_parity src/tests/pack_gr_norm_vk_parity.cpp)
target_include_directories(pack_gr_norm_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_norm_vk_parity PRIVATE strata_vk_kernel_gr_norm strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_norm_vk_parity COMMAND pack_gr_norm_vk_parity)

# Phase 7.1: gr_mix — the gates differ STRONGLY per stream so a port reading g[t*N+d] instead of g[j]
# fails loudly; all four combinations of the three optional outputs are covered, since a port writing one
# unconditionally would corrupt a buffer the caller never allocated.  mixed16 (BF16) and mixed_h (FP16 via
# hf()) use DIFFERENT encoders and are checked against their own reference.
add_executable(pack_gr_mix_vk_parity src/tests/pack_gr_mix_vk_parity.cpp)
target_include_directories(pack_gr_mix_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_mix_vk_parity PRIVATE strata_vk_kernel_gr_mix strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_mix_vk_parity COMMAND pack_gr_mix_vk_parity)

# Phase 7.1: gr_broadcast is EXACT — a pure copy with no arithmetic.  The mixed divisors are the point:
# t = i/D (destination stride) but d = i%N (source width), so d wraps and every stream repeats the row.
# The source is filled so each token's row is DISTINCT, which makes a per-stream copy visibly wrong.
add_executable(pack_gr_broadcast_vk_parity src/tests/pack_gr_broadcast_vk_parity.cpp)
target_include_directories(pack_gr_broadcast_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_broadcast_vk_parity PRIVATE strata_vk_kernel_gr_broadcast strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_broadcast_vk_parity COMMAND pack_gr_broadcast_vk_parity)

# Phase 7.1: gr_write — R starts NON-ZERO because the update is an FMA onto the EXISTING value; a zeroed
# buffer would hide whether the port accumulates or assigns.  inj_ld is exercised at 1, HC and 8 to prove
# the launcher passes the stride through rather than assuming it.  Absolute band (the moe_combine lesson).
add_executable(pack_gr_write_vk_parity src/tests/pack_gr_write_vk_parity.cpp)
target_include_directories(pack_gr_write_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_write_vk_parity PRIVATE strata_vk_kernel_gr_write strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_write_vk_parity COMMAND pack_gr_write_vk_parity)

# Phase 7.1: gr_norm_rs — the image's row uses a DIFFERENT stride than R's (token row/HC at runtime `ldx`,
# not N), so both ldx=0->D and an explicit ldx=D are covered.  The test also confirms R comes back UNCHANGED:
# this variant writes no FP32 output, which is the whole point of it.
add_executable(pack_gr_norm_rs_vk_parity src/tests/pack_gr_norm_rs_vk_parity.cpp)
target_include_directories(pack_gr_norm_rs_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_norm_rs_vk_parity PRIVATE strata_vk_kernel_gr_norm_rs strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_norm_rs_vk_parity COMMAND pack_gr_norm_rs_vk_parity)

# Phase 7.1: route — a SELECTION kernel, so ids must match EXACTLY (a different expert is wrong, there is
# no "close") and weights get the band.  The tie case has many exactly-equal logits, which is where an
# arbitrary tie-break shows up; the all--inf row exercises the NaN guard, whose failure would be silent
# because NaN comparisons are false.
add_executable(pack_route_vk_parity src/tests/pack_route_vk_parity.cpp)
target_include_directories(pack_route_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
# route's launcher CALLS vk_engine::missing() for an n_expert it cannot serve, which lives in
# missing.cpp here (native_rope.cu on CUDA) — without strata_vk_stubs the link fails with an
# undefined reference.  Same class as rope needing it for rope_table_for().
target_link_libraries(pack_route_vk_parity PRIVATE strata_vk_kernel_route strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME pack_route_vk_parity COMMAND pack_route_vk_parity)

# Phase 7.1: swiglu_interleaved — the two halves differ by a KNOWN factor so a half-split read (first half
# gate, second half up) fails loudly rather than plausibly.  Images allow one ulp: they are quantised from a
# product that already differs by a last bit (__expf versus exp()).
add_executable(pack_swiglu_interleaved_vk_parity src/tests/pack_swiglu_interleaved_vk_parity.cpp)
target_include_directories(pack_swiglu_interleaved_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_swiglu_interleaved_vk_parity PRIVATE strata_vk_kernel_swiglu_interleaved strata_vk_runtime strata_vk_compat)
add_test(NAME pack_swiglu_interleaved_vk_parity COMMAND pack_swiglu_interleaved_vk_parity)

# Phase 7.1: kv_append — the page table is NON-IDENTITY so a port conflating the paged device row with the
# contiguous host row writes to the wrong place visibly rather than coincidentally.  Both output paths are
# covered (fp16 hf() vs int8 per-group scales), plus the all-zero group where sf = 0 and CUDA's guard keeps
# the codes at 0 instead of NaN.
add_executable(pack_kv_append_vk_parity src/tests/pack_kv_append_vk_parity.cpp)
target_include_directories(pack_kv_append_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_kv_append_vk_parity PRIVATE strata_vk_kernel_kv_append strata_vk_runtime strata_vk_compat)
add_test(NAME pack_kv_append_vk_parity COMMAND pack_kv_append_vk_parity)

# Phase 7.1: gr_mix_r — the MULTIPLICATION ORDER (R, then rs, then w) is the contract per :156, and rs is
# indexed per (token, stream) not per column; both differ by a known factor so a wrong order or index fails
# loudly.  All four combinations of the three optional outputs are covered, each buffer poisoned first.
add_executable(pack_gr_mix_r_vk_parity src/tests/pack_gr_mix_r_vk_parity.cpp)
target_include_directories(pack_gr_mix_r_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_mix_r_vk_parity PRIVATE strata_vk_kernel_gr_mix_r strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_mix_r_vk_parity COMMAND pack_gr_mix_r_vk_parity)

# Phase 7.1: iq_dequant_f16 — the reference spells CUDA's own get_scale_min_k4 line for line, because the
# 6-bit-scale/4-bit-min packing straddles two bytes at indices 4..7 and a one-byte read would decode the
# second half of every super-block wrongly.  Exact comparison: dequantisation has no arithmetic slack.
add_executable(pack_iq_dequant_vk_parity src/tests/pack_iq_dequant_vk_parity.cpp)
target_include_directories(pack_iq_dequant_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The launcher CALLS vk_engine::missing() for a type or size it cannot serve, which lives in
# missing.cpp here — without strata_vk_stubs the link fails with an undefined reference.
target_link_libraries(pack_iq_dequant_vk_parity PRIVATE strata_vk_kernel_iq_dequant strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME pack_iq_dequant_vk_parity COMMAND pack_iq_dequant_vk_parity)

# Phase 7.1: strata::kernels::moe_combine — compared BIT-EXACTLY, because the same double arithmetic narrowed
# once should agree bit for bit.  The shared value is large relative to the routed sum so a weighting shows up.
add_executable(pack_k_moe_combine_vk_parity src/tests/pack_k_moe_combine_vk_parity.cpp)
target_include_directories(pack_k_moe_combine_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_k_moe_combine_vk_parity PRIVATE strata_vk_kernel_k_moe_combine strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME pack_k_moe_combine_vk_parity COMMAND pack_k_moe_combine_vk_parity)

# Phase 7.1: native_qsa_indexer_append (the per-token form).  The multi-step cases matter most: the spare
# carries forward across blocks, so a port that dropped it is only wrong from the second block on.
add_executable(pack_qsa_indexer_append_vk_parity src/tests/pack_qsa_indexer_append_vk_parity.cpp)
target_include_directories(pack_qsa_indexer_append_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_qsa_indexer_append_vk_parity PRIVATE strata_vk_kernel_qsa_indexer_append strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME pack_qsa_indexer_append_vk_parity COMMAND pack_qsa_indexer_append_vk_parity)

# Phase 7.1: ple_history_advance — EXACT, a pure shift with no arithmetic.  The two-call case is what proves the
# DIRECTION: a port writing the first slot instead of the last passes one call and fails two.
add_executable(pack_ple_history_vk_parity src/tests/pack_ple_history_vk_parity.cpp)
target_include_directories(pack_ple_history_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_ple_history_vk_parity PRIVATE strata_vk_kernel_ple_history strata_vk_runtime strata_vk_compat)
add_test(NAME pack_ple_history_vk_parity COMMAND pack_ple_history_vk_parity)

# Phase 7.1: qsa_decode_attn_batch (KV mode 0).  Both G values are tested — 12 for Flash-Next's 24 heads and 8
# for Qwen4's 16 — since a hardcoded G passes one and fails the other.  The unresident case exercises the mask:
# a page of -1 must be masked, not read from before the pool.
add_executable(pack_qsa_decode_attn_vk_parity src/tests/pack_qsa_decode_attn_vk_parity.cpp)
target_include_directories(pack_qsa_decode_attn_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_qsa_decode_attn_vk_parity PRIVATE strata_vk_kernel_qsa_decode_attn strata_vk_runtime strata_vk_compat strata_vk_stubs)
add_test(NAME pack_qsa_decode_attn_vk_parity COMMAND pack_qsa_decode_attn_vk_parity)

# Phase 7.1: qsa_block_scores — the indexer's warp kernel, EXACT (a sum of products with no transcendental).
# The partial-block case exercises the +1e9 boost an incomplete final block gets.
add_executable(pack_qsa_block_scores_vk_parity src/tests/pack_qsa_block_scores_vk_parity.cpp)
target_include_directories(pack_qsa_block_scores_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_qsa_block_scores_vk_parity PRIVATE strata_vk_kernel_qsa_block_scores strata_vk_runtime strata_vk_compat)
add_test(NAME pack_qsa_block_scores_vk_parity COMMAND pack_qsa_block_scores_vk_parity)

# Phase 7.1: qsa_block_topk — EXACT. The reference expresses the radix select as "sort by order_key descending,
# ties by index ascending, take width", which is what the kernel computes. The identity and negative-score cases
# exercise the two paths a port most easily gets wrong.
add_executable(pack_qsa_block_topk_vk_parity src/tests/pack_qsa_block_topk_vk_parity.cpp)
target_include_directories(pack_qsa_block_topk_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_qsa_block_topk_vk_parity PRIVATE strata_vk_kernel_qsa_block_topk strata_vk_runtime strata_vk_compat)
add_test(NAME pack_qsa_block_topk_vk_parity COMMAND pack_qsa_block_topk_vk_parity)

# Phase 7.1: the seven PLE ops. conv pins the ROW-FASTEST layout and the silu; add3 pins that all THREE inputs
# are read (a two-input port silently drops one).
add_executable(pack_ple_ops_vk_parity src/tests/pack_ple_ops_vk_parity.cpp)
target_include_directories(pack_ple_ops_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_ple_ops_vk_parity PRIVATE strata_vk_kernel_ple_ops strata_vk_runtime strata_vk_compat)
add_test(NAME pack_ple_ops_vk_parity COMMAND pack_ple_ops_vk_parity)

# Phase 7.1: s2_gemv_q8 and quantize_q8_0. quantize is BYTE-exact; the GEMV pins the signed two-bit weights and
# the (a0+a1)+(a2+a3) fold order.
add_executable(pack_s2_gemv_q8_vk_parity src/tests/pack_s2_gemv_q8_vk_parity.cpp)
target_include_directories(pack_s2_gemv_q8_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_s2_gemv_q8_vk_parity PRIVATE strata_vk_kernel_s2_gemv_q8 strata_vk_runtime strata_vk_compat)
add_test(NAME pack_s2_gemv_q8_vk_parity COMMAND pack_s2_gemv_q8_vk_parity)

# Phase 7.1: embedding_gather_dev — BIT-EXACT. Both cases matter: without offsets a port ignoring has_offsets would
# add the SCALES as offsets, since the launcher binds the scales in the offsets' place.
add_executable(pack_embedding_gather_vk_parity src/tests/pack_embedding_gather_vk_parity.cpp)
target_include_directories(pack_embedding_gather_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_embedding_gather_vk_parity PRIVATE strata_vk_kernel_embedding_gather strata_vk_runtime strata_vk_compat)
add_test(NAME pack_embedding_gather_vk_parity COMMAND pack_embedding_gather_vk_parity)

# Phase 7.1: add_streams_broadcast — EXACT. hc=4 exercises the broadcast on three quarters of the reads; hc=1
# degenerates it to a plain add that must still be exact.
add_executable(pack_add_streams_broadcast_vk_parity src/tests/pack_add_streams_broadcast_vk_parity.cpp)
target_include_directories(pack_add_streams_broadcast_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_add_streams_broadcast_vk_parity PRIVATE strata_vk_kernel_add_streams_broadcast strata_vk_runtime strata_vk_compat)
add_test(NAME pack_add_streams_broadcast_vk_parity COMMAND pack_add_streams_broadcast_vk_parity)

# Phase 7.1: gr_write_norm_rs — R starts NON-ZERO because the update is an FMA onto the EXISTING value; a
# zeroed buffer would hide whether the port accumulates or assigns.  Both runtime strides (inj_ld, ldx) are
# exercised away from their obvious values, and R's final contents are checked to catch a missing write-back.
add_executable(pack_gr_write_norm_rs_vk_parity src/tests/pack_gr_write_norm_rs_vk_parity.cpp)
target_include_directories(pack_gr_write_norm_rs_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gr_write_norm_rs_vk_parity PRIVATE strata_vk_kernel_gr_write_norm_rs strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gr_write_norm_rs_vk_parity COMMAND pack_gr_write_norm_rs_vk_parity)

# Phase 7.1: gdn_recurrence — the STATE case is the point: two calls on the same state buffer, since a port
# that ignored the write-back passes a single-call test and fails here.  The state starts NON-ZERO for the same
# reason as gr_write's.  Images allow two ulps of FP16 (a tie plus a last-bit shift from __expf vs exp()).
add_executable(pack_gdn_rec_vk_parity src/tests/pack_gdn_rec_vk_parity.cpp)
target_include_directories(pack_gdn_rec_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pack_gdn_rec_vk_parity PRIVATE strata_vk_kernel_gdn_rec strata_vk_runtime strata_vk_compat)
add_test(NAME pack_gdn_rec_vk_parity COMMAND pack_gdn_rec_vk_parity)

add_executable(ik2_conv4_vk_parity src/tests/ik2_conv4_vk_parity.cpp)
target_include_directories(ik2_conv4_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_conv4_vk_parity PRIVATE strata_vk_kernel_ik2_conv4 strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_conv4_vk_parity COMMAND ik2_conv4_vk_parity)

add_executable(ik2_prep_qkv_r_f16_vk_parity src/tests/ik2_prep_qkv_r_f16_vk_parity.cpp)
target_include_directories(ik2_prep_qkv_r_f16_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_prep_qkv_r_f16_vk_parity PRIVATE -mf16c)
target_link_libraries(ik2_prep_qkv_r_f16_vk_parity PRIVATE strata_vk_kernel_ik2_prep_qkv_r_f16 strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_prep_qkv_r_f16_vk_parity COMMAND ik2_prep_qkv_r_f16_vk_parity)

add_executable(ik2_attn_multi_f16_vk_parity src/tests/ik2_attn_multi_f16_vk_parity.cpp)
target_include_directories(ik2_attn_multi_f16_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_attn_multi_f16_vk_parity PRIVATE -mf16c)
target_link_libraries(ik2_attn_multi_f16_vk_parity PRIVATE strata_vk_kernel_ik2_attn_multi_f16 strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_attn_multi_f16_vk_parity COMMAND ik2_attn_multi_f16_vk_parity)

add_executable(ik2_gate_mul_vk_parity src/tests/ik2_gate_mul_vk_parity.cpp)
target_include_directories(ik2_gate_mul_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_gate_mul_vk_parity PRIVATE strata_vk_kernel_ik2_gate_mul strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_gate_mul_vk_parity COMMAND ik2_gate_mul_vk_parity)

add_executable(ik2_attn_res_vk_parity src/tests/ik2_attn_res_vk_parity.cpp)
target_include_directories(ik2_attn_res_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_attn_res_vk_parity PRIVATE -mf16c)
target_link_libraries(ik2_attn_res_vk_parity PRIVATE strata_vk_kernel_ik2_attn_res strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_attn_res_vk_parity COMMAND ik2_attn_res_vk_parity)

add_executable(ik2_route_vk_parity src/tests/ik2_route_vk_parity.cpp)
target_include_directories(ik2_route_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_route_vk_parity PRIVATE strata_vk_kernel_ik2_route strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_route_vk_parity COMMAND ik2_route_vk_parity)

add_executable(ik2_attn_probs_vk_parity src/tests/ik2_attn_probs_vk_parity.cpp)
target_include_directories(ik2_attn_probs_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_attn_probs_vk_parity PRIVATE -mf16c)
target_link_libraries(ik2_attn_probs_vk_parity PRIVATE strata_vk_kernel_ik2_attn_probs strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_attn_probs_vk_parity COMMAND ik2_attn_probs_vk_parity)

add_executable(ik2_swiglu_cap_vk_parity src/tests/ik2_swiglu_cap_vk_parity.cpp)
target_include_directories(ik2_swiglu_cap_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_swiglu_cap_vk_parity PRIVATE -mf16c)
target_link_libraries(ik2_swiglu_cap_vk_parity PRIVATE strata_vk_kernel_ik2_swiglu_cap strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_swiglu_cap_vk_parity COMMAND ik2_swiglu_cap_vk_parity)

add_executable(ik2_experts_g_vk_parity src/tests/ik2_experts_g_vk_parity.cpp)
target_include_directories(ik2_experts_g_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_experts_g_vk_parity PRIVATE -mf16c)
target_link_libraries(ik2_experts_g_vk_parity PRIVATE strata_vk_kernel_ik2_experts_gate_up_swiglu_g strata_vk_runtime strata_vk_compat
  strata_vk_ik2_stubs)   # host_decode.o: the block tables (the decode parity precedent)
add_test(NAME ik2_experts_g_vk_parity COMMAND ik2_experts_g_vk_parity)

add_executable(ik2_loop_gates_vk_parity src/tests/ik2_loop_gates_vk_parity.cpp)
target_include_directories(ik2_loop_gates_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_loop_gates_vk_parity PRIVATE strata_vk_kernel_ik2_loop_dots strata_vk_kernel_ik2_loop_apply strata_vk_kernel_ik2_loop_mix_blend strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_loop_gates_vk_parity COMMAND ik2_loop_gates_vk_parity)

add_executable(ik2_softcap_vk_parity src/tests/ik2_softcap_vk_parity.cpp)
target_include_directories(ik2_softcap_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_softcap_vk_parity PRIVATE strata_vk_kernel_ik2_softcap strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_softcap_vk_parity COMMAND ik2_softcap_vk_parity)

add_executable(ik2_rms_vk_parity src/tests/ik2_rms_vk_parity.cpp)
target_include_directories(ik2_rms_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_rms_vk_parity PRIVATE -mf16c)   # the SSE2 RNE reference (the decode parity precedent)
target_link_libraries(ik2_rms_vk_parity PRIVATE strata_vk_kernel_ik2_rms strata_vk_kernel_ik2_rms_f16 strata_vk_runtime strata_vk_compat
  strata_vk_ik2_stubs)   # host_decode.o: the block tables (the decode parity precedent)
add_test(NAME ik2_rms_vk_parity COMMAND ik2_rms_vk_parity)

# batch 1 (RESUME-7.4): the elem5 family + rope/rms_multi/mix_rms
add_executable(ik2_elem5_vk_parity src/tests/ik2_elem5_vk_parity.cpp)
target_include_directories(ik2_elem5_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_elem5_vk_parity PRIVATE -mf16c)   # the SSE2 RNE reference (the rms parity precedent)
target_link_libraries(ik2_elem5_vk_parity PRIVATE strata_vk_kernel_ik2_elem5 strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_elem5_vk_parity COMMAND ik2_elem5_vk_parity)

add_executable(ik2_moe16_cha_vk_parity src/tests/ik2_moe16_cha_vk_parity.cpp)
target_include_directories(ik2_moe16_cha_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_moe16_cha_vk_parity PRIVATE strata_vk_kernel_ik2_moe_combine16_cha strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_moe16_cha_vk_parity COMMAND ik2_moe16_cha_vk_parity)

add_executable(ik2_route2_vk_parity src/tests/ik2_route2_vk_parity.cpp)
target_include_directories(ik2_route2_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_route2_vk_parity PRIVATE strata_vk_kernel_ik2_route2 strata_vk_kernel_ik2_route strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_route2_vk_parity COMMAND ik2_route2_vk_parity)

add_executable(ik2_argmax_rows_vk_parity src/tests/ik2_argmax_rows_vk_parity.cpp)
target_include_directories(ik2_argmax_rows_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_argmax_rows_vk_parity PRIVATE strata_vk_kernel_ik2_argmax strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_argmax_rows_vk_parity COMMAND ik2_argmax_rows_vk_parity)

add_executable(ik2_cand_topk_vk_parity src/tests/ik2_cand_topk_vk_parity.cpp)
target_include_directories(ik2_cand_topk_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_cand_topk_vk_parity PRIVATE strata_vk_kernel_ik2_cand_topk strata_vk_ik2_stubs strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_cand_topk_vk_parity COMMAND ik2_cand_topk_vk_parity)

add_executable(ik2_rnn_vk_parity src/tests/ik2_rnn_vk_parity.cpp)
target_include_directories(ik2_rnn_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_rnn_vk_parity PRIVATE strata_vk_kernel_ik2_rnn strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_rnn_vk_parity COMMAND ik2_rnn_vk_parity)

add_executable(ik2_mcc_vk_parity src/tests/ik2_mcc_vk_parity.cpp)
target_include_directories(ik2_mcc_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_mcc_vk_parity PRIVATE strata_vk_kernel_ik2_moe_combine_conv strata_vk_kernel_ik2_moe_combine strata_vk_kernel_ik2_conv4 strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_mcc_vk_parity COMMAND ik2_mcc_vk_parity)

add_executable(ik2_mv_vk_parity src/tests/ik2_mv_vk_parity.cpp)
target_include_directories(ik2_mv_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_mv_vk_parity PRIVATE -mf16c)   # the SSE2 RNE reference (the rms parity precedent)
target_link_libraries(ik2_mv_vk_parity PRIVATE strata_vk_kernel_ik2_mv strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_mv_vk_parity COMMAND ik2_mv_vk_parity)

add_executable(ik2_unpack_fp8_vk_parity src/tests/ik2_unpack_fp8_vk_parity.cpp)
target_include_directories(ik2_unpack_fp8_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(ik2_unpack_fp8_vk_parity PRIVATE -mf16c)   # the SSE2 RNE reference
target_link_libraries(ik2_unpack_fp8_vk_parity PRIVATE strata_vk_kernel_ik2_unpack_kv_fp8 strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_unpack_fp8_vk_parity COMMAND ik2_unpack_fp8_vk_parity)

add_executable(ik2_rope_rmsmix_vk_parity src/tests/ik2_rope_rmsmix_vk_parity.cpp)
target_include_directories(ik2_rope_rmsmix_vk_parity PRIVATE ${STRATA_ROOT}/src/ik2 ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ik2_rope_rmsmix_vk_parity PRIVATE strata_vk_kernel_ik2_rope_neox strata_vk_kernel_ik2_rms_multi strata_vk_kernel_ik2_mix_rms strata_vk_kernel_ik2_rms strata_vk_runtime strata_vk_compat)
add_test(NAME ik2_rope_rmsmix_vk_parity COMMAND ik2_rope_rmsmix_vk_parity)

# Q4Lite MoE kernel tests
add_executable(q4_moe_gu_vk_parity src/tests/q4_moe_gu_vk_parity.cpp)
target_include_directories(q4_moe_gu_vk_parity PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(q4_moe_gu_vk_parity PRIVATE strata_vk_kernel_q4_moe strata_vk_runtime strata_vk_compat)
add_test(NAME q4_moe_gu_vk_parity COMMAND q4_moe_gu_vk_parity)

# Q4Lite MoE parity test (Vulkan vs CPU reference)
add_executable(q4_moe_gu_parity_test src/tests/q4_moe_gu_parity_test.cpp)
target_include_directories(q4_moe_gu_parity_test PRIVATE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(q4_moe_gu_parity_test PRIVATE strata_vk_kernel_q4_moe strata_vk_runtime strata_vk_compat)
add_test(NAME q4_moe_gu_parity_test COMMAND q4_moe_gu_parity_test)

add_executable(anystrata-gguf-ik2-vk
  src/ik2/main_vk.cpp
  src/ik2/draft_vk.cpp
  ${STRATA_ROOT}/src/ik2/ik2_cpu.cpp)
target_include_directories(anystrata-gguf-ik2-vk PRIVATE
  ${STRATA_ROOT}/include ${STRATA_ROOT}/src/ik2 ${STRATA_VK_GGML_DIR}/include)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_sources(anystrata-gguf-ik2-vk PRIVATE ${STRATA_ROOT}/src/ik2/ik2_cpu_deep.cpp)
  set_source_files_properties(${STRATA_ROOT}/src/ik2/ik2_cpu_deep.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  target_compile_definitions(anystrata-gguf-ik2-vk PRIVATE IK2_HOST_AVX2=1)
  target_link_libraries(anystrata-gguf-ik2-vk PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_libraries(anystrata-gguf-ik2-vk PRIVATE
  strata_vk_blas                              # the cublas seam: ik2's GemmEx/Sgemm/Sgemv sites
  strata_vk_kernel_ik2_rms strata_vk_kernel_ik2_rms_f16 strata_vk_kernel_ik2_unpack_segments strata_vk_kernel_ik2_conv4 strata_vk_kernel_ik2_prep_qkv_r_f16 strata_vk_kernel_ik2_attn_multi_f16 strata_vk_kernel_ik2_gate_mul strata_vk_kernel_ik2_attn_res strata_vk_kernel_ik2_route strata_vk_kernel_ik2_experts_gate_up_swiglu_g strata_vk_kernel_ik2_loop_dots strata_vk_kernel_ik2_loop_apply strata_vk_kernel_ik2_loop_mix_blend strata_vk_kernel_ik2_experts_down_g strata_vk_kernel_ik2_moe_combine strata_vk_kernel_ik2_argmax strata_vk_kernel_ik2_experts_gate_up_swiglu strata_vk_kernel_ik2_experts_down strata_vk_kernel_ik2_attn_probs strata_vk_kernel_ik2_row_moves strata_vk_kernel_ik2_swiglu_cap strata_vk_kernel_ik2_softcap strata_vk_kernel_ik2_decode_f16 strata_vk_kernel_ik2_to_f16 strata_vk_kernel_ik2_elem5 strata_vk_kernel_ik2_rms_multi strata_vk_kernel_ik2_rope_neox strata_vk_kernel_ik2_mix_rms strata_vk_kernel_ik2_moe_combine16_cha strata_vk_kernel_ik2_route2 strata_vk_kernel_ik2_cand_topk strata_vk_kernel_ik2_rnn strata_vk_kernel_ik2_moe_combine_conv strata_vk_kernel_ik2_mv strata_vk_kernel_ik2_unpack_kv_fp8   # ported kernels: before the stubs, the launcher wins
  strata_vk_ik2_stubs                         # the ik2 contract roster (traps by name)
  ${VK_POLY_ENGINE_LIBS}                      # the runtime + core libs the engine reuses
  strata_vk_compat strata_vk_stubs            # global stubs last: the link tail
  Threads::Threads)
