#!/usr/bin/env bash
# Build and install qwen4moe_flavors as a gufo extension MODULE.
#
# gufo 0.3+ builds extensions against the SDK that ships with the gufo
# binary you already run: gufo itself is NOT rebuilt, so one binary serves
# every model slot. The module is stamped with the host build identity and
# refuses to load into a different gufo build, which is why this script
# takes the binary rather than a source pin.
#
#   GUFO=/path/to/gufo GUFO_SDK_DIR=/path/to/sdk ./scripts/build.sh
#
# Environment:
#   GUFO              gufo binary to build against (default: gufo on PATH)
#   GUFO_SDK_DIR      SDK tree of that binary; set it when the SDK is not
#                     where the binary looks (build/release/sdk in a
#                     checkout). REQUIRED for this module: the SDK stand-in
#                     for the host export carries no include dirs, so the
#                     build must see the checkout (see extension.cmake).
#   CMAKE_BUILD_PARALLEL_LEVEL
#                     compile jobs — HARD-CAPPED at 4 by owner rule; keep
#                     1-2 while any llama-swap slot is resident
#   GUFO_BUILD_GUARD  1 (default): wait for MemAvailable >= GUFO_MIN_AVAIL_MB
#                     before compiling (owner rule: HIP builds OOM-kill
#                     under resident slots; 2026-11-25 incident)
#   GUFO_MIN_AVAIL_MB default 9216
#   GUFO_NICE         default 19
set -euo pipefail

EXT_DIR=$(cd "$(dirname "$0")/.." && pwd)
GUFO=${GUFO:-gufo}
export GUFO_SDK_DIR
# The module builds against the gufo checkout: the SDK stand-in for the
# host export carries no include dirs (see extension.cmake). The checkout
# MUST be the era the GUFO binary was built from — 0.2.0 targets the
# shared-engine era (refactor #1628; gufo v0.41.0 or later). The default
# checkout (main) carries it.
GUFO_CHECKOUT=${GUFO_CHECKOUT:-$HOME/projects/personal/gufo}
export GUFO_CHECKOUT

if ! command -v "$GUFO" >/dev/null 2>&1 && [[ ! -x "$GUFO" ]]; then
  echo "error: '$GUFO' is not runnable; set GUFO to your gufo binary" >&2
  exit 1
fi

# Preflight: the implementation must be complete before any compile.
MISSING=()
for f in extension.cpp qwen4moe/probe.cpp qwen4moe/binder.cpp qwen4moe/identity.cpp \
         qwen4moe/provider.cpp qwen4moe/stages.cpp qwen4moe/weight_source.cpp \
         qwen4moe/kernels/routed_wmma.hip.cpp qwen4moe/kernels/rows.hip.cpp \
         qwen4moe/kernels/nan_probe.hip.cpp; do
  [[ -f "$EXT_DIR/$f" ]] || MISSING+=("$f")
done
if ((${#MISSING[@]})); then
  echo "error: implementation incomplete (scaffold); missing:" >&2
  printf '  %s\n' "${MISSING[@]}" >&2
  echo "see TODO.md for the file-by-file plan" >&2
  exit 1
fi

# Owner rule: never compile while a llama-swap slot holds memory unless the
# guard says the box can take it.
if [[ "${GUFO_BUILD_GUARD:-1}" == "1" ]]; then
  MIN_MB=${GUFO_MIN_AVAIL_MB:-9216}
  while :; do
    AVAIL_MB=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
    if ((AVAIL_MB >= MIN_MB)); then
      echo "guard: MemAvailable=${AVAIL_MB}MB >= ${MIN_MB}MB; proceeding"
      break
    fi
    echo "guard: waiting for MemAvailable>=${MIN_MB}MB (now ${AVAIL_MB}MB)..."
    sleep 30
  done
fi

PARALLEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
if ((PARALLEL > 4)); then
  echo "capping CMAKE_BUILD_PARALLEL_LEVEL ${PARALLEL} -> 4 (owner rule)"
  PARALLEL=4
fi
export CMAKE_BUILD_PARALLEL_LEVEL=$PARALLEL

# Building an extension loads no model: no GPU allocation, no weights.
nice -n "${GUFO_NICE:-19}" "$GUFO" extension install "$EXT_DIR" --yes
echo
"$GUFO" extension list

echo
echo "Serve ONLY through llama-swap (owner rule), e.g. a control slot:"
echo "  cmd: \${bin_gufo} serve --model <AD-IQ4_XS.gguf> ... --cache-ram-bytes off"
echo "  then: curl http://127.0.0.1:8642/v1/chat/completions ..."
