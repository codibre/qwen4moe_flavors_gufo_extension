# qwen4moe flavors: AtomicChat imatrix-ladder GGUFs of Qwen4-35B-A3B whose
# routed experts use codebook quantizations the in-tree runtime does not
# bind (IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS served in v1; IQ2_XXS / IQ2_XS
# wait for kernels and an as-stored Q4_0 embedding route) and whose PLE
# table is Q4_0/Q4_1. Everything the runtime already understands —
# container, config, tokenizer, attention, shared experts, sampler,
# speculative engine, disk cache — is imported from the qwen4_35b_a3b
# host extension; this module adds only the flavor binding, the weight
# source, the MoE stage override and the routed IQ kernels that read the
# stored superblocks.
#
# Build context: the SDK stand-in for gufo::qwen4_35b_a3b records no
# include directories and the model publishes no ext surface headers, so
# the module builds against a gufo checkout where the in-tree export
# carries ${PROJECT_SOURCE_DIR} for dependents (acknowledged TODO in
# src/models/qwen4_35b_a3b/extension.cmake). Point GUFO_CHECKOUT at the
# gufo source tree (env var, or -DGUFO_CHECKOUT=).

if(NOT GUFO_CHECKOUT)
  set(GUFO_CHECKOUT "$ENV{GUFO_CHECKOUT}")
endif()
if(NOT GUFO_CHECKOUT OR NOT EXISTS "${GUFO_CHECKOUT}/CMakeLists.txt")
  message(FATAL_ERROR
    "qwen4moe_flavors: GUFO_CHECKOUT must point at the gufo source checkout "
    "(the SDK stand-in for the host export carries no include dirs)")
endif()

# Era gate (issue #1): 0.2.0 targets the shared-engine era of gufo
# (refactor #1628, v0.41.0+). A pre-refactor checkout (v0.40.0 and earlier)
# has no src/families/qwen/qwen4exp_* tree; refuse at configure time instead
# of compiling for minutes into missing-header failures. The registry
# schema cannot declare an upper api_version bound (gufo-org/gufo-extension
# #56), so this configure-time probe is the fast, explicit refusal.
if(NOT EXISTS "${GUFO_CHECKOUT}/src/families/qwen/qwen4exp_engine/stages.hpp")
  message(FATAL_ERROR
    "qwen4moe_flavors 0.2.0 targets the shared-engine era of gufo "
    "(refactor #1628, v0.41.0 or later): GUFO_CHECKOUT '${GUFO_CHECKOUT}' "
    "has no src/families/qwen/qwen4exp_engine/stages.hpp. Point it at the "
    "gufo checkout the gufo binary was built from. For pre-refactor gufo "
    "(v0.40.0 and earlier, Extension API 0.3.67) install qwen4moe_flavors "
    "0.1.0 instead. See README \"Era pinning\".")
endif()

# Host code: the flavor claim + binding to the qwen4exp weight descriptors.
gufo_extension_target(
  NAME gufo_qwen4moe_flavors
  SOURCES
    extension.cpp
    qwen4moe/probe.cpp
    qwen4moe/binder.cpp
    qwen4moe/identity.cpp
  LINK_LIBRARIES
    gufo::qwen4_35b_a3b
    gufo_ext_core
    gufo_ext_runtime
)

if(TARGET gufo_qwen4moe_flavors)
  target_include_directories(gufo_qwen4moe_flavors PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}/include>"
  )
endif()

# The providers: the stages, the weight source and the routed IQ kernels
# the qwen4exp runner takes, built with the runtime's HIP options.
gufo_extension_target(
  NAME gufo_qwen4moe_flavors_hip
  SOURCES
    qwen4moe/provider.cpp
    qwen4moe/stages.cpp
    qwen4moe/weight_source.cpp
  LINK_LIBRARIES
    gufo_qwen4moe_flavors
    gufo::qwen4_35b_a3b_hip
    gufo_ext_runtime
    hip::host
)

if(TARGET gufo_qwen4moe_flavors_hip)
  target_include_directories(gufo_qwen4moe_flavors_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}/include>"
  )
  gufo_extension_hip_sources(gufo_qwen4moe_flavors_hip
    SOURCES
      qwen4moe/kernels/routed_wmma.hip.cpp
      qwen4moe/kernels/rows.hip.cpp
      qwen4moe/kernels/nan_probe.hip.cpp
  )
  target_compile_definitions(gufo_qwen4moe_flavors_hip PRIVATE
    ENGINE_ENABLE_HIP=1
  )
  target_compile_options(gufo_qwen4moe_flavors_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-ffast-math>
    $<$<COMPILE_LANGUAGE:HIP>:-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>
  )
endif()

install(FILES
    "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
    "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE.md"
  DESTINATION share/licenses/gufo/extensions/qwen4moe_flavors)
