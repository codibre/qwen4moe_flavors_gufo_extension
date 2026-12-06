# q435b flavors: AtomicChat imatrix-ladder GGUFs of Qwen4-35B-A3B whose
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
    "q435b_flavors: GUFO_CHECKOUT must point at the gufo source checkout "
    "(the SDK stand-in for the host export carries no include dirs)")
endif()

# Host code: the flavor claim + binding to the qwen4exp weight descriptors.
gufo_extension_target(
  NAME gufo_q435b_flavors
  SOURCES
    extension.cpp
    q435b/probe.cpp
    q435b/binder.cpp
    q435b/identity.cpp
  LINK_LIBRARIES
    gufo::qwen4_35b_a3b
    gufo_ext_core
    gufo_ext_runtime
)

if(TARGET gufo_q435b_flavors)
  target_include_directories(gufo_q435b_flavors PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}/include>"
  )
endif()

# The providers: the stages, the weight source and the routed IQ kernels
# the qwen4exp runner takes, built with the runtime's HIP options.
gufo_extension_target(
  NAME gufo_q435b_flavors_hip
  SOURCES
    q435b/provider.cpp
    q435b/stages.cpp
    q435b/weight_source.cpp
  LINK_LIBRARIES
    gufo_q435b_flavors
    gufo::qwen4_35b_a3b_hip
    gufo_ext_runtime
    hip::host
)

if(TARGET gufo_q435b_flavors_hip)
  target_include_directories(gufo_q435b_flavors_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}>"
    "$<BUILD_INTERFACE:${GUFO_CHECKOUT}/include>"
  )
  gufo_extension_hip_sources(gufo_q435b_flavors_hip
    SOURCES
      q435b/kernels/routed_wmma.hip.cpp
      q435b/kernels/rows.hip.cpp
      q435b/kernels/nan_probe.hip.cpp
  )
  target_compile_definitions(gufo_q435b_flavors_hip PRIVATE
    ENGINE_ENABLE_HIP=1
  )
  target_compile_options(gufo_q435b_flavors_hip PRIVATE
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
  DESTINATION share/licenses/gufo/extensions/q435b_flavors)
