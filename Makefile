CC ?= cc
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
NATIVE_CPU_FLAG ?= -mcpu=native
else
NATIVE_CPU_FLAG ?= -march=native
endif
SAMPLING_TEST := tests/test_sampling

DEBUG_FLAGS ?= -g
CFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -std=c99
OBJCFLAGS ?= -O3 -ffast-math $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -fobjc-arc
QUALITY_CFLAGS ?= -O3 $(DEBUG_FLAGS) $(NATIVE_CPU_FLAG) -Wall -Wextra -std=c11

LDLIBS ?= -lm -pthread
METAL_SRCS := $(wildcard metal/*.metal)
ROCM_SRCS := $(wildcard rocm/*.cuh)
DS4_TEST_MODEL ?= ds4flash.gguf
DS4_TEST_MTP ?= gguf/DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf
DS4_DSPARK_MODEL ?= $(DS4_TEST_MODEL)
DS4_DSPARK_SUPPORT ?= gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf

ifeq ($(UNAME_S),Darwin)
METAL_LDLIBS := $(LDLIBS) -framework Foundation -framework Metal
CORE_OBJS = ds4.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_metal.o ds4_layer_pack.o
CPU_CORE_OBJS = ds4_cpu.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
else
CFLAGS += -D_GNU_SOURCE -fno-finite-math-only
CUDA_HOME ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then \
	printf '%s' /usr/local/cuda; \
	elif command -v nvcc >/dev/null 2>&1; then \
	dirname "$$(dirname "$$(command -v nvcc)")"; \
	else \
	printf '%s' /usr/local/cuda; \
	fi)
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?=
ifneq ($(strip $(CUDA_ARCH)),)
ifneq ($(filter sm_120 sm_120a,$(strip $(CUDA_ARCH))),)
NVCC_ARCH_FLAGS := -gencode arch=compute_120a,code=sm_120a -DDS4_CUDA_HAVE_MXF4=1
else ifneq ($(filter sm_121 sm_121a,$(strip $(CUDA_ARCH))),)
NVCC_ARCH_FLAGS := -gencode arch=compute_121a,code=sm_121a -DDS4_CUDA_HAVE_MXF4=1
else
NVCC_ARCH_FLAGS := -arch=$(CUDA_ARCH)
endif
endif
NVCCFLAGS ?= -O3 -g -lineinfo --use_fast_math $(NVCC_ARCH_FLAGS) -Xcompiler $(NATIVE_CPU_FLAG) -Xcompiler -pthread
# Vendored llama.cpp mmq prefill tier (cuda/mmq/, see cuda/mmq/VENDOR.md).
MMQ_INCLUDES := -Icuda/mmq
MMQ_OBJS := cuda/mmq/ds4_ggml_stubs.o cuda/mmq/ds4_mmq.o cuda/mmq/ds4_mmq_d2r.o cuda/mmq/quantize.o cuda/mmq/mmid.o cuda/mmq/mmvq.o cuda/mmq/ds4_repack.o
CORE_OBJS = ds4.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o $(MMQ_OBJS)
CPU_CORE_OBJS = ds4_cpu.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
CUDA_LDLIBS ?= -lm -Xcompiler -pthread -L$(CUDA_HOME)/targets/sbsa-linux/lib -L$(CUDA_HOME)/lib64 -lcudart -lcublas
HIPCC ?= $(shell command -v hipcc 2>/dev/null || echo /opt/rocm/bin/hipcc)
ROCM_PATH ?= $(shell command -v hipconfig >/dev/null 2>&1 && hipconfig --path || echo /opt/rocm)
ROCM_ARCH ?= gfx1030
ROCM_RDNA2_ARCHS := gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
# This backend uses the gfx11 WMMA fragment ABI. gfx12 has a distinct WMMA
# builtin/layout and must not be enabled until it has a dedicated kernel path.
ROCM_WMMA_ARCHS := gfx1100 gfx1101 gfx1102 gfx1150 gfx1151
ROCM_SUPPORTED_ARCHS := $(ROCM_RDNA2_ARCHS) $(ROCM_WMMA_ARCHS)
ROCM_ARCH_BASE := $(strip $(ROCM_ARCH))
ROCM_IS_RDNA2 := $(if $(filter $(ROCM_ARCH_BASE),$(ROCM_RDNA2_ARCHS)),1,0)
ROCM_IS_GFX1030 := $(if $(filter gfx1030,$(ROCM_ARCH_BASE)),1,0)
ROCM_HAVE_WMMA := $(if $(filter $(ROCM_ARCH_BASE),$(ROCM_WMMA_ARCHS)),1,0)
ROCM_HAVE_HIPBLASLT := $(ROCM_HAVE_WMMA)
ROCM_ARCH_DEFINES := -DDS4_ROCM_RDNA2=$(ROCM_IS_RDNA2) -DDS4_ROCM_GFX1030=$(ROCM_IS_GFX1030) -DDS4_ROCM_HAVE_WMMA=$(ROCM_HAVE_WMMA) -DDS4_ROCM_HAVE_HIPBLASLT=$(ROCM_HAVE_HIPBLASLT) -DDS4_ROCM_ARCH_NAME=\"$(ROCM_ARCH_BASE)\"
ROCM_ARCH_TUNE_FLAGS := $(if $(filter $(ROCM_ARCH_BASE),$(ROCM_RDNA2_ARCHS)),-mno-wavefrontsize64,)
ROCM_TARGET_FLAGS := $(ROCM_ARCH_DEFINES) $(ROCM_ARCH_TUNE_FLAGS) --offload-arch=$(ROCM_ARCH)
ROCM_HOST_CFLAGS ?= -fPIC
ROCM_CFLAGS ?= -O3 -ffast-math -g -fno-finite-math-only -pthread -D__HIP_PLATFORM_AMD__ -Wno-unused-command-line-argument
ROCM_INCLUDE_FLAGS ?= -I$(ROCM_PATH)/include
ROCM_COMPILE_FLAGS := $(ROCM_CFLAGS) $(ROCM_INCLUDE_FLAGS) $(ROCM_TARGET_FLAGS)
ROCM_LDLIBS ?= -L$(ROCM_PATH)/lib -lm -pthread -lhipblas $(if $(filter 1,$(ROCM_HAVE_HIPBLASLT)),-lhipblaslt,)
ROCM_CONFIG_STAMP ?= .rocm-config
ROCM_BUILD_LOCK ?= .rocm-build.lock
ROCM_CONFIG_INVALIDATE ?= \
	ds4_rocm.o ds4_rocm_compat.o ds4_rocm_unavailable.o \
	tests/test_mxfp4_rocm.o tests/bench_mxfp4_rocm.o \
	tests/test_rocm_device_selection.o tests/test_rocm_xdev.o \
	tests/test_rocm_tp_kernels.o tests/test_rocm_cpu_moe_offload.o \
	tests/test_mxfp4_rocm tests/bench_mxfp4_rocm \
	tests/test_rocm_device_selection tests/test_rocm_xdev \
	tests/test_rocm_tp_kernels tests/test_rocm_cpu_moe_offload \
	ds4 ds4-server ds4-bench ds4-eval ds4-agent ds4_test ds4_agent_test \
	gguf-tools/quality-testing/score_official
DS4_LINK ?= $(NVCC) $(NVCCFLAGS)
DS4_LINK_LIBS ?= $(CUDA_LDLIBS)
METAL_LDLIBS := $(LDLIBS)
endif

.PHONY: all help clean test check-rocm-arch test-rocm test-rdna2 test-rocm-build-race test-rocm-device-selection test-rocm-xdev test-rocm-tp-kernels test-rocm-cpu-moe-offload test-metal-session-batch test-mxfp4-cuda test-mxfp4-rocm test-cuda-session-batch test-cuda-mixed-batch dspark-acceptance dspark-verify-depth mtp-verify-depth cpu cuda cuda-spark cuda-generic cuda-regression rdna2 strix-halo rocm

ifeq ($(UNAME_S),Darwin)
.PHONY: metal-decode-schedule-bench metal-prefill-variant-bench check-mxfp4-half-lut

all: ds4 ds4-server ds4-bench ds4-eval ds4-agent

help:
	@echo "DS4 build targets:"
	@echo "  make              Build Metal ./ds4, ./ds4-server, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make cpu          Build CPU-only ./ds4, ./ds4-server, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make test         Build and run tests"
	@echo "  make metal-decode-schedule-bench  Build the balanced Metal decode schedule benchmark"
	@echo "  make metal-prefill-variant-bench  Build the balanced Metal prefill variant benchmark"
	@echo "  make check-mxfp4-half-lut  Verify the checked-in MXFP4 half LUT matches the generator"
	@echo "  make test-mxfp4-metal  Check the MXFP4 half LUT, then run Metal MXFP4 exactness tests"
	@echo "  make dspark-verify-depth  Run DSpark speculative verification smoke if support GGUF is present"
	@echo "  make mtp-verify-depth  Run legacy MTP speculative verification smoke if MTP GGUF is present"
	@echo "  make clean        Remove build outputs"

ds4: ds4_cli.o ds4_help.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_cli.o ds4_help.o linenoise.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-server: ds4_server.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_server.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-bench: ds4_bench.o ds4_help.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_bench.o ds4_help.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-eval: ds4_eval.o ds4_help.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_eval.o ds4_help.o $(CORE_OBJS) $(METAL_LDLIBS)

ds4-agent: ds4_agent.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ ds4_agent.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args.o $(CORE_OBJS) $(METAL_LDLIBS)

gguf-tools/quality-testing/score_official: gguf-tools/quality-testing/score_official.c ds4.h $(CORE_OBJS) rax.o ds4_gpu_args.o
	$(CC) $(QUALITY_CFLAGS) -I. -o $@ gguf-tools/quality-testing/score_official.c $(CORE_OBJS) rax.o ds4_gpu_args.o $(METAL_LDLIBS)

tests/test_metal_session_batch.o: tests/test_metal_session_batch.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/test_metal_session_batch.c

tests/test_metal_session_batch: tests/test_metal_session_batch.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

test-metal-session-batch: tests/test_metal_session_batch
	DS4_TEST_MODEL="$(DS4_TEST_MODEL)" ./tests/test_metal_session_batch

speed-bench/metal_decode_schedule_bench.o: speed-bench/metal_decode_schedule_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/metal_decode_schedule_bench: speed-bench/metal_decode_schedule_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-decode-schedule-bench: speed-bench/metal_decode_schedule_bench

speed-bench/metal_prefill_variant_bench.o: speed-bench/metal_prefill_variant_bench.c ds4.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

speed-bench/metal_prefill_variant_bench: speed-bench/metal_prefill_variant_bench.o $(CORE_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

metal-prefill-variant-bench: speed-bench/metal_prefill_variant_bench

tests/test_mxfp4_metal.o: tests/test_mxfp4_metal.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_mxfp4_metal: tests/test_mxfp4_metal.o ds4_metal.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)

check-mxfp4-half-lut:
	python3 metal/generate_mxfp4_half_lut.py --check

test-mxfp4-metal: check-mxfp4-half-lut tests/test_mxfp4_metal
	./tests/test_mxfp4_metal

cpu: ds4_cli_cpu.o ds4_server_cpu.o ds4_bench_cpu.o ds4_eval_cpu.o ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS)
	$(CC) $(CFLAGS) -o ds4 ds4_cli_cpu.o ds4_help.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-server ds4_server_cpu.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-bench ds4_bench_cpu.o ds4_help.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-eval ds4_eval_cpu.o ds4_help.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-agent ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression:
	@echo "cuda-regression requires a CUDA build"
else
all: help

help:
	@echo "DS4 build targets:"
	@echo "  make cuda-spark          Build CUDA for DGX Spark / GB10"
	@echo "  make cuda-generic        Build CUDA for a generic local CUDA GPU"
	@echo "  make cuda CUDA_ARCH=sm_N Build CUDA with an explicit nvcc -arch value"
	@echo "  make rdna2               Build ROCm for RDNA2 / gfx1030"
	@echo "  make strix-halo          Build ROCm for Strix Halo / gfx1151"
	@echo "  make rocm                Build ROCm for ROCM_ARCH (default: $(ROCM_ARCH))"
	@echo "  make test-mxfp4-rocm     Build and run the synthetic ROCm MXFP4 MoE test"
	@echo "  make test-rocm-device-selection  Verify explicit ROCm device selection"
	@echo "  make test-rocm-xdev      Verify two-device ROCm transport and caches"
	@echo "  make test-rocm-cpu-moe-offload  Verify dual-device RAM/SSD expert caching"
	@echo "  make test-rocm           Core regression suite on ROCm-only hosts"
	@echo "  make test-rdna2          Exact two-card gfx1030 suite (requires HIP_VISIBLE_DEVICES=0,1)"
	@echo "  make test-rocm-build-race  Verify cross-architecture ROCm build serialization"
	@echo "  make cpu                 Build CPU-only ./ds4, ./ds4-server, ./ds4-bench, ./ds4-eval, and ./ds4-agent"
	@echo "  make test                Build and run tests"
	@echo "  make dspark-verify-depth Run DSpark speculative verification smoke if support GGUF is present"
	@echo "  make mtp-verify-depth    Run legacy MTP speculative verification smoke if MTP GGUF is present"
	@echo "  make clean               Remove build outputs"

cuda-spark:
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent CUDA_ARCH=sm_121

cuda-generic:
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent CUDA_ARCH=native

cuda:
	@if [ -z "$(strip $(CUDA_ARCH))" ]; then \
		echo "error: specify CUDA_ARCH, for example: make cuda CUDA_ARCH=sm_120"; \
		echo "       or use make cuda-spark / make cuda-generic"; \
		exit 2; \
	fi
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent CUDA_ARCH="$(CUDA_ARCH)"

check-rocm-arch:
	@if [ -n "$(findstring :,$(strip $(ROCM_ARCH)))" ]; then \
		echo "error: ROCM_ARCH feature suffixes are not supported; use a bare target such as gfx1030" >&2; \
		exit 2; \
	fi
	@if [ -z "$(filter $(strip $(ROCM_ARCH)),$(ROCM_SUPPORTED_ARCHS))" ]; then \
		echo "error: unsupported ROCM_ARCH '$(ROCM_ARCH)'" >&2; \
		echo "       supported wave32 targets: $(ROCM_SUPPORTED_ARCHS)" >&2; \
		exit 2; \
	fi

ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
rocm: check-rocm-arch
	$(MAKE) -B ds4 ds4-server ds4-bench ds4-eval ds4-agent \
		CORE_OBJS="ds4.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_rocm.o ds4_rocm_compat.o ds4_rocm_unavailable.o ds4_layer_pack.o" \
		CFLAGS="$(CFLAGS) $(ROCM_HOST_CFLAGS) -DDS4_ROCM_BUILD" \
		DS4_LINK="$(HIPCC) $(ROCM_COMPILE_FLAGS)" \
		DS4_LINK_LIBS="$(ROCM_LDLIBS)"

rdna2:
	$(MAKE) rocm ROCM_ARCH=gfx1030

strix-halo:
	$(MAKE) rocm ROCM_ARCH=gfx1151

# Model-independent regression suite for ROCm-only hosts.  The generic
# ds4_test default opens the release model on one GPU, which is neither a
# valid fit test for the 80+ GiB model nor a substitute for the two-card
# model-backed acceptance commands documented in RDNA2.md.
test-rocm: check-rocm-arch
	$(MAKE) -B ds4_test ds4_agent_test ds4-eval q4k-dot-test mxfp4-dot-test \
		tests/test_layer_pack tests/test_engine_mgpu_placement tests/test_gpu_args \
		tests/test_sampling \
		ds4 ds4-server ds4-bench ds4-agent \
		CORE_OBJS="ds4.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_rocm.o ds4_rocm_compat.o ds4_rocm_unavailable.o ds4_layer_pack.o" \
		CFLAGS="$(CFLAGS) $(ROCM_HOST_CFLAGS) -DDS4_ROCM_BUILD" \
		DS4_LINK="$(HIPCC) $(ROCM_COMPILE_FLAGS)" \
		DS4_LINK_LIBS="$(ROCM_LDLIBS)"
	./ds4-eval --self-test-extractors
	./ds4_agent_test
	./ds4_test --think-tool-recovery --server
	./tests/test_layer_pack
	./tests/test_engine_mgpu_placement
	./tests/test_gpu_args
	./tests/test_gpu_args_cli.sh
	./tests/test_sampling

test-rdna2:
	@if [ -n "$${ROCR_VISIBLE_DEVICES:-}" ] || \
	   [ -n "$${CUDA_VISIBLE_DEVICES:-}" ] || \
	   [ -n "$${GPU_DEVICE_ORDINAL:-}" ]; then \
		echo "error: test-rdna2 rejects conflicting ROCm/CUDA device selectors" >&2; \
		echo "       run: env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES=0,1 make test-rdna2 ROCM_ARCH=gfx1030" >&2; \
		exit 2; \
	fi
	@if [ "$${HIP_VISIBLE_DEVICES:-}" != "0,1" ]; then \
		echo "error: test-rdna2 is the exact two-card release suite" >&2; \
		echo "       run: env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES=0,1 make test-rdna2 ROCM_ARCH=gfx1030" >&2; \
		exit 2; \
	fi
	@echo "test-rdna2: requiring exactly HIP-visible gfx1030 devices 0 and 1"
	$(MAKE) test-mxfp4-rocm ROCM_ARCH=gfx1030
	DS4_TEST_ROCM_DEVICE=0 $(MAKE) test-rocm-device-selection ROCM_ARCH=gfx1030
	DS4_TEST_ROCM_DEVICE=1 $(MAKE) test-rocm-device-selection ROCM_ARCH=gfx1030
	DS4_TEST_REQUIRE_EXACT_TWO=1 $(MAKE) test-rocm-xdev ROCM_ARCH=gfx1030
	DS4_TEST_REQUIRE_EXACT_TWO=1 $(MAKE) test-rocm-tp-kernels ROCM_ARCH=gfx1030
	DS4_TEST_REQUIRE_EXACT_TWO=1 $(MAKE) test-rocm-cpu-moe-offload ROCM_ARCH=gfx1030
	$(MAKE) test-rocm ROCM_ARCH=gfx1030
else
rocm rdna2 strix-halo test-rocm test-rdna2:
	+@set -eu; \
		exec 9>"$(ROCM_BUILD_LOCK)"; \
		flock 9; \
		$(MAKE) --no-print-directory DS4_ROCM_BUILD_LOCKED=1 "$@"
endif

ds4: ds4_cli.o ds4_help.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" $^ $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
endif

ds4-server: ds4_server.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args.o $(CORE_OBJS)
ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" $^ $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
endif

ds4-bench: ds4_bench.o ds4_help.o ds4_gpu_args.o $(CORE_OBJS)
ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" $^ $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
endif

ds4-eval: ds4_eval.o ds4_help.o $(CORE_OBJS)
ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" $^ $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
endif

ds4-agent: ds4_agent.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args.o $(CORE_OBJS)
ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" $^ $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
endif

gguf-tools/quality-testing/score_official.o: gguf-tools/quality-testing/score_official.c ds4.h
	$(CC) $(filter-out -ffast-math,$(QUALITY_CFLAGS)) $(ROCM_HOST_CFLAGS) -I. -c -o $@ $<

gguf-tools/quality-testing/score_official: gguf-tools/quality-testing/score_official.o $(CORE_OBJS) rax.o ds4_gpu_args.o
ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" $^ $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
endif

cpu: ds4_cli_cpu.o ds4_server_cpu.o ds4_bench_cpu.o ds4_eval_cpu.o ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS)
	$(CC) $(CFLAGS) -o ds4 ds4_cli_cpu.o ds4_help.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-server ds4_server_cpu.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-bench ds4_bench_cpu.o ds4_help.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-eval ds4_eval_cpu.o ds4_help.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CFLAGS) -o ds4-agent ds4_agent_cpu.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o ds4_gpu_args_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)

cuda-regression: tests/cuda_long_context_smoke
	./tests/cuda_long_context_smoke

tests/test_mxfp4_cuda: tests/test_mxfp4_cuda.cu $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -o $@ $^ $(CUDA_LDLIBS)

test-mxfp4-cuda: tests/test_mxfp4_cuda
	./tests/test_mxfp4_cuda
endif

ds4.o: ds4.c ds4.h ds4_ssd.h ds4_distributed.h ds4_tp.h \
	ds4_layer_pack.h ds4_gpu.h ds4_gpu_mgpu.h \
	ds4_streaming_hotlist.inc ds4_streaming_hotlist_glm52.inc
	$(CC) $(CFLAGS) -c -o $@ ds4.c

ds4_ssd.o: ds4_ssd.c ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_ssd.c

ds4_cli.o: ds4_cli.c ds4.h ds4_ssd.h ds4_distributed.h ds4_tp.h \
	ds4_gpu_args.h ds4_help.h linenoise.h
	$(CC) $(CFLAGS) -c -o $@ ds4_cli.c

ds4_distributed.o: ds4_distributed.c ds4_distributed.h ds4.h ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_distributed.c

ds4_tp.o: ds4_tp.c ds4_tp.h ds4.h ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_tp.c

ds4_help.o: ds4_help.c ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_help.c

ds4_gpu_args.o: ds4_gpu_args.c ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -c -o $@ ds4_gpu_args.c

ds4_server.o: ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu_args.h \
	ds4_help.h ds4_kvstore.h rax.h
	$(CC) $(CFLAGS) -c -o $@ ds4_server.c

ds4_bench.o: ds4_bench.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu_args.h ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_bench.c

ds4_eval.o: ds4_eval.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -c -o $@ ds4_eval.c

ds4_agent.o: ds4_agent.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu_args.h \
	ds4_help.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -c -o $@ ds4_agent.c

ds4_web.o: ds4_web.c ds4_web.h
	$(CC) $(CFLAGS) -c -o $@ ds4_web.c

ds4_kvstore.o: ds4_kvstore.c ds4_kvstore.h ds4.h ds4_ssd.h
	$(CC) $(CFLAGS) -c -o $@ ds4_kvstore.c

ds4_test.o: tests/ds4_test.c ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h \
	ds4_gpu.h ds4_gpu_args.h ds4_help.h ds4_kvstore.h rax.h
	$(CC) $(CFLAGS) -Wno-unused-function -c -o $@ tests/ds4_test.c

ds4_agent_test.o: tests/ds4_agent_test.c ds4_agent.c ds4.h ds4_ssd.h \
	ds4_distributed.h ds4_gpu_args.h ds4_help.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -Wno-unused-function -c -o $@ tests/ds4_agent_test.c

tests/cuda_long_context_smoke.o: tests/cuda_long_context_smoke.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -c -o $@ tests/cuda_long_context_smoke.c

rax.o: rax.c rax.h rax_malloc.h
	$(CC) $(CFLAGS) -c -o $@ rax.c

linenoise.o: linenoise.c linenoise.h
	$(CC) $(CFLAGS) -c -o $@ linenoise.c

ds4_cpu.o: ds4.c ds4.h ds4_ssd.h ds4_distributed.h ds4_tp.h \
	ds4_layer_pack.h ds4_gpu.h ds4_gpu_mgpu.h \
	ds4_streaming_hotlist.inc ds4_streaming_hotlist_glm52.inc
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_NO_GPU -c -o $@ ds4.c

ds4_cli_cpu.o: ds4_cli.c ds4.h ds4_ssd.h ds4_distributed.h ds4_tp.h \
	ds4_gpu_args.h ds4_help.h linenoise.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_cli.c

ds4_gpu_args_cpu.o: ds4_gpu_args.c ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_gpu_args.c

ds4_server_cpu.o: ds4_server.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu_args.h \
	ds4_help.h ds4_kvstore.h rax.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_server.c

ds4_bench_cpu.o: ds4_bench.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu_args.h ds4_help.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_bench.c

ds4_eval_cpu.o: ds4_eval.c ds4.h ds4_ssd.h ds4_distributed.h ds4_help.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_eval.c

ds4_agent_cpu.o: ds4_agent.c ds4.h ds4_ssd.h ds4_distributed.h ds4_gpu_args.h \
	ds4_help.h ds4_kvstore.h ds4_web.h linenoise.h
	$(CC) $(CFLAGS) -DDS4_NO_GPU -c -o $@ ds4_agent.c

ds4_metal.o: ds4_metal.m ds4_gpu.h $(METAL_SRCS)
	$(CC) $(OBJCFLAGS) -c -o $@ ds4_metal.m

ds4_cuda.o: ds4_cuda.cu ds4_gpu.h ds4_gpu_mgpu.h ds4_iq2_tables_cuda.inc cuda/mmq/ds4_mmq.h
	$(NVCC) $(NVCCFLAGS) -c -o $@ ds4_cuda.cu

# Vendored mmq pieces (see cuda/mmq/VENDOR.md).  ds4_mmq.cu transitively
# pulls in mmq.cuh which has heavy template instantiation -- each piece
# compiles in its own TU and links in.
cuda/mmq/ds4_ggml_stubs.o: cuda/mmq/ds4_ggml_stubs.cu cuda/mmq/ds4_ggml_stubs.h cuda/mmq/common.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/ds4_mmq.o: cuda/mmq/ds4_mmq.cu cuda/mmq/ds4_mmq.h cuda/mmq/ds4_mmq_d2r.cuh cuda/mmq/mmq.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/quantize.cuh cuda/mmq/mmid.cuh cuda/mmq/vecdotq.cuh cuda/mmq/mma.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/ds4_mmq_d2r.o: cuda/mmq/ds4_mmq_d2r.cu cuda/mmq/ds4_mmq_d2r.cuh cuda/mmq/mmq.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/vecdotq.cuh cuda/mmq/mma.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/quantize.o: cuda/mmq/quantize.cu cuda/mmq/quantize.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/mmq.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/mmid.o: cuda/mmq/mmid.cu cuda/mmq/mmid.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/mmvq.o: cuda/mmq/mmvq.cu cuda/mmq/mmvq.cuh cuda/mmq/common.cuh cuda/mmq/ds4_ggml_stubs.h cuda/mmq/quantize.cuh cuda/mmq/vecdotq.cuh cuda/mmq/unary.cuh
	$(NVCC) $(NVCCFLAGS) -std=c++17 $(MMQ_INCLUDES) -c -o $@ $<

cuda/mmq/ds4_repack.o: cuda/mmq/ds4_repack.cu cuda/mmq/ds4_repack.h
	$(NVCC) $(NVCCFLAGS) -std=c++17 -c -o $@ $<

ifneq ($(UNAME_S),Darwin)
ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
.PHONY: FORCE_ROCM_CONFIG _rocm-build-lock-probe
FORCE_ROCM_CONFIG:

# The manifest is the configuration identity.  It is always compared by
# content, even when both it and the outputs have misleading/future mtimes.
# The outer submake holds ROCM_BUILD_LOCK throughout this validation and every
# dependent compile/link, so invalidation cannot race another architecture.
$(ROCM_CONFIG_STAMP): FORCE_ROCM_CONFIG | check-rocm-arch
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		printf '%s\n' \
			'HIPCC=$(HIPCC)' \
			'ROCM_ARCH=$(ROCM_ARCH)' \
			'ROCM_IS_RDNA2=$(ROCM_IS_RDNA2)' \
			'ROCM_IS_GFX1030=$(ROCM_IS_GFX1030)' \
			'ROCM_HAVE_WMMA=$(ROCM_HAVE_WMMA)' \
			'ROCM_HAVE_HIPBLASLT=$(ROCM_HAVE_HIPBLASLT)' \
			'ROCM_CFLAGS=$(ROCM_CFLAGS)' \
			'ROCM_TARGET_FLAGS=$(ROCM_TARGET_FLAGS)' \
			'ROCM_COMPILE_FLAGS=$(ROCM_COMPILE_FLAGS)' \
			'ROCM_LDLIBS=$(ROCM_LDLIBS)' > "$$tmp"; \
		if [ -r '$@' ] && cmp -s "$$tmp" '$@'; then \
			rm -f -- "$$tmp"; \
		else \
			for output in $(ROCM_CONFIG_INVALIDATE); do \
				rm -f -- "$$output"; \
			done; \
			mv -f -- "$$tmp" '$@'; \
		fi; \
		tmp=

ds4_rocm.o: ds4_rocm.cu ds4_rocm.h ds4_gpu.h ds4_gpu_mgpu.h \
	ds4_iq2_tables_cuda.inc $(ROCM_SRCS) $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		echo "  HIPCC    $@ ($(ROCM_ARCH_BASE))"; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -c -o "$$tmp" ds4_rocm.cu; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/test_mxfp4_rocm.o: tests/test_mxfp4_rocm.c ds4_gpu.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(CC) $(filter-out -ffast-math,$(CFLAGS)) $(ROCM_HOST_CFLAGS) -DDS4_ROCM_BUILD -I. -c -o "$$tmp" $<; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/test_mxfp4_rocm: tests/test_mxfp4_rocm.o ds4_rocm.o ds4_rocm_compat.o
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -o "$$tmp" $^ $(ROCM_LDLIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/bench_mxfp4_rocm.o: tests/bench_mxfp4_rocm.c ds4_gpu.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(CC) $(filter-out -ffast-math,$(CFLAGS)) $(ROCM_HOST_CFLAGS) -DDS4_ROCM_BUILD -I. -c -o "$$tmp" $<; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/bench_mxfp4_rocm: tests/bench_mxfp4_rocm.o ds4_rocm.o ds4_rocm_compat.o
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -o "$$tmp" $^ $(ROCM_LDLIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=

test-mxfp4-rocm: tests/test_mxfp4_rocm
	./tests/test_mxfp4_rocm

tests/test_rocm_device_selection.o: tests/test_rocm_device_selection.c ds4_gpu.h ds4_gpu_mgpu.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -DDS4_ROCM_BUILD -x c -std=c99 -I. -c -o "$$tmp" $<; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/test_rocm_device_selection: tests/test_rocm_device_selection.o ds4_rocm.o ds4_rocm_compat.o
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -o "$$tmp" $^ $(ROCM_LDLIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=

test-rocm-device-selection: tests/test_rocm_device_selection
	./tests/test_rocm_device_selection $${DS4_TEST_ROCM_DEVICE:-0}

tests/test_rocm_xdev.o: tests/test_rocm_xdev.c ds4_gpu.h ds4_gpu_mgpu.h ds4_gpu_args.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -DDS4_ROCM_BUILD -x c -std=c99 -I. -c -o "$$tmp" $<; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/test_rocm_xdev: tests/test_rocm_xdev.o ds4_rocm.o ds4_rocm_compat.o
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -o "$$tmp" $^ $(ROCM_LDLIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=

test-rocm-xdev: tests/test_rocm_xdev
	./tests/test_rocm_xdev

tests/test_rocm_tp_kernels.o: tests/test_rocm_tp_kernels.c ds4_gpu.h ds4_gpu_mgpu.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -DDS4_ROCM_BUILD -x c -std=c99 -I. -c -o "$$tmp" $<; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/test_rocm_tp_kernels: tests/test_rocm_tp_kernels.o ds4_rocm.o ds4_rocm_compat.o
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -o "$$tmp" $^ $(ROCM_LDLIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=

test-rocm-tp-kernels: tests/test_rocm_tp_kernels
	./tests/test_rocm_tp_kernels

tests/test_rocm_cpu_moe_offload.o: tests/test_rocm_cpu_moe_offload.c ds4_gpu.h ds4_gpu_mgpu.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -DDS4_ROCM_BUILD -x c -std=c99 -I. -c -o "$$tmp" $<; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

tests/test_rocm_cpu_moe_offload: tests/test_rocm_cpu_moe_offload.o ds4_rocm.o ds4_rocm_compat.o
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -o "$$tmp" $^ $(ROCM_LDLIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=

test-rocm-cpu-moe-offload: tests/test_rocm_cpu_moe_offload
	./tests/test_rocm_cpu_moe_offload

ds4_rocm_compat.o: ds4_rocm_compat.cu ds4_rocm.h ds4_gpu.h ds4_gpu_mgpu.h ds4_gpu_args.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -c -o "$$tmp" ds4_rocm_compat.cu; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

ds4_rocm_unavailable.o: ds4_rocm_unavailable.cu ds4_rocm.h $(ROCM_CONFIG_STAMP)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(HIPCC) $(ROCM_COMPILE_FLAGS) -c -o "$$tmp" ds4_rocm_unavailable.cu; \
		mv -f -- "$$tmp" '$@'; \
		tmp=

_rocm-build-lock-probe: $(ROCM_CONFIG_STAMP)
	@set -eu; \
		test -n "$(ROCM_LOCK_PROBE_LOG)"; \
		printf 'BEGIN %s\n' '$(ROCM_ARCH_BASE)' >> "$(ROCM_LOCK_PROBE_LOG)"; \
		sleep 0.15; \
		grep -Fqx 'ROCM_ARCH=$(ROCM_ARCH)' '$(ROCM_CONFIG_STAMP)'; \
		printf 'END %s\n' '$(ROCM_ARCH_BASE)' >> "$(ROCM_LOCK_PROBE_LOG)"
else
ROCM_LOCKED_DIRECT_TARGETS := \
	$(ROCM_CONFIG_STAMP) ds4_rocm.o ds4_rocm_compat.o \
	ds4_rocm_unavailable.o tests/test_mxfp4_rocm.o \
	tests/bench_mxfp4_rocm.o tests/test_rocm_device_selection.o \
	tests/test_rocm_xdev.o tests/test_rocm_tp_kernels.o \
	tests/test_rocm_cpu_moe_offload.o tests/test_mxfp4_rocm \
	tests/bench_mxfp4_rocm tests/test_rocm_device_selection \
	tests/test_rocm_xdev tests/test_rocm_tp_kernels \
	tests/test_rocm_cpu_moe_offload test-mxfp4-rocm \
	test-rocm-device-selection test-rocm-xdev test-rocm-tp-kernels \
	test-rocm-cpu-moe-offload _rocm-build-lock-probe
.PHONY: $(ROCM_LOCKED_DIRECT_TARGETS)
$(ROCM_LOCKED_DIRECT_TARGETS):
	+@set -eu; \
		exec 9>"$(ROCM_BUILD_LOCK)"; \
		flock 9; \
		$(MAKE) --no-print-directory DS4_ROCM_BUILD_LOCKED=1 "$@"
endif
endif

ifneq ($(UNAME_S),Darwin)
# Cheap/no-model proof of both guarantees behind the ROCm wrapper: different
# architectures cannot overlap inside the critical section, and manifest
# mismatch invalidates an output even when mtimes incorrectly say it is newer.
test-rocm-build-race:
	@set -eu; \
		tmp=$$(mktemp -d '.rocm-race-test.XXXXXX'); \
		trap 'rm -rf -- "$$tmp"' EXIT HUP INT TERM; \
		log="$$tmp/order.log"; \
		stamp="$$tmp/config"; \
		stale="$$tmp/future-stale"; \
		printf '%s\n' 'ROCM_ARCH=deliberately-wrong' > "$$stamp"; \
		: > "$$stale"; \
		touch -d '@2147483640' "$$stale"; \
		$(MAKE) --no-print-directory _rocm-build-lock-probe \
			ROCM_ARCH=gfx1030 \
			ROCM_BUILD_LOCK="$$tmp/build.lock" \
			ROCM_CONFIG_STAMP="$$stamp" \
			ROCM_CONFIG_INVALIDATE="$$stale" \
			ROCM_LOCK_PROBE_LOG="$$log" & p0=$$!; \
		$(MAKE) --no-print-directory _rocm-build-lock-probe \
			ROCM_ARCH=gfx1151 \
			ROCM_BUILD_LOCK="$$tmp/build.lock" \
			ROCM_CONFIG_STAMP="$$stamp" \
			ROCM_CONFIG_INVALIDATE="$$stale" \
			ROCM_LOCK_PROBE_LOG="$$log" & p1=$$!; \
		wait "$$p0"; \
		wait "$$p1"; \
		set -- $$(cat "$$log"); \
		test "$$#" -eq 8; \
		test "$$1" = BEGIN && test "$$3" = END && \
			test "$$2" = "$$4"; \
		test "$$5" = BEGIN && test "$$7" = END && \
			test "$$6" = "$$8" && test "$$2" != "$$6"; \
		test ! -e "$$stale"; \
		grep -Fqx "ROCM_ARCH=$$6" "$$stamp"; \
		cat "$$log"; \
		printf 'manifest identity: ROCM_ARCH=%s\n' "$$6"; \
		echo 'ROCm build race regression: PASS'
endif

tests/cuda_long_context_smoke: tests/cuda_long_context_smoke.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_layer_pack.o: tests/test_layer_pack.c ds4_layer_pack.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_layer_pack: tests/test_layer_pack.o ds4_layer_pack.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_gpu_args.o: tests/test_gpu_args.c ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -DDS4_NO_GPU -c -o $@ $<

tests/test_gpu_args: tests/test_gpu_args.o ds4_gpu_args_cpu.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

ds4_cpu_test_hooks.o: ds4.c ds4.h ds4_ssd.h ds4_distributed.h ds4_tp.h \
	ds4_gpu.h ds4_gpu_mgpu.h ds4_layer_pack.h \
	ds4_streaming_hotlist.inc ds4_streaming_hotlist_glm52.inc
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_NO_GPU -DDS4_TEST_HOOKS -c -o $@ ds4.c

tests/test_engine_mgpu_placement.o: tests/test_engine_mgpu_placement.c ds4.h ds4_gpu_mgpu.h ds4_layer_pack.h
	$(CC) $(CFLAGS) -I. -c -o $@ $<

tests/test_engine_mgpu_placement: tests/test_engine_mgpu_placement.o ds4_cpu_test_hooks.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_sampling.o: tests/test_sampling.c ds4.h
	$(CC) $(CFLAGS) -fno-finite-math-only -DDS4_TEST_HOOKS -I. -c -o $@ $<

tests/test_sampling: tests/test_sampling.o ds4_cpu_test_hooks.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

ifneq ($(UNAME_S),Darwin)
tests/test_gpu_xdev.o: tests/test_gpu_xdev.c ds4_gpu.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_gpu_xdev: tests/test_gpu_xdev.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_gpu_model_cache.o: tests/test_gpu_model_cache.c ds4_gpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_gpu_model_cache: tests/test_gpu_model_cache.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_gpu_lookup_cache_strict.o: tests/test_gpu_lookup_cache_strict.c ds4_gpu.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_gpu_lookup_cache_strict: tests/test_gpu_lookup_cache_strict.o ds4_cuda.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

ds4_cuda_test_hooks.o: ds4.c ds4.h ds4_ssd.h ds4_distributed.h ds4_tp.h \
	ds4_gpu.h ds4_gpu_mgpu.h ds4_layer_pack.h \
	ds4_streaming_hotlist.inc ds4_streaming_hotlist_glm52.inc
	$(CC) $(CFLAGS) -Wno-unused-function -DDS4_TEST_HOOKS -I$(CUDA_HOME)/include -c -o $@ ds4.c

tests/test_engine_mgpu_refusal.o: tests/test_engine_mgpu_refusal.c ds4.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_engine_mgpu_refusal: tests/test_engine_mgpu_refusal.o ds4_gpu_args.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_engine_mgpu_runtime.o: tests/test_engine_mgpu_runtime.c ds4.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -DDS4_TEST_HOOKS -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_engine_mgpu_runtime: tests/test_engine_mgpu_runtime.o ds4_cuda_test_hooks.o ds4_gpu_args.o ds4_kvstore.o rax.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_engine_correctness.o: tests/test_engine_correctness.c ds4.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_engine_correctness: tests/test_engine_correctness.o ds4_gpu_args.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

tests/test_cuda_session_batch.o: tests/test_cuda_session_batch.c ds4.h ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_cuda_session_batch: tests/test_cuda_session_batch.o ds4_gpu_args.o ds4_kvstore.o rax.o $(CORE_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-cuda-session-batch: tests/test_cuda_session_batch
	DS4_TEST_MODEL="$(DS4_TEST_MODEL)" ./tests/test_cuda_session_batch

tests/test_cuda_mixed_batch.o: tests/test_cuda_mixed_batch.c ds4.h ds4_gpu_args.h ds4_gpu_mgpu.h
	$(CC) $(CFLAGS) -DDS4_TEST_HOOKS -I. -I$(CUDA_HOME)/include -c -o $@ $<

tests/test_cuda_mixed_batch: tests/test_cuda_mixed_batch.o ds4_cuda_test_hooks.o ds4_gpu_args.o ds4_kvstore.o rax.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o $(MMQ_OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(CUDA_LDLIBS)

test-cuda-mixed-batch: tests/test_cuda_mixed_batch
	DS4_TEST_MODEL="$(DS4_TEST_MODEL)" ./tests/test_cuda_mixed_batch
endif

ds4_test: ds4_test.o ds4_help.o ds4_kvstore.o rax.o $(CORE_OBJS)
ifeq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS) -o $@ ds4_test.o ds4_help.o ds4_kvstore.o rax.o $(CORE_OBJS) $(METAL_LDLIBS)
else ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" ds4_test.o ds4_help.o ds4_kvstore.o rax.o $(CORE_OBJS) $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ ds4_test.o ds4_help.o ds4_kvstore.o rax.o $(CORE_OBJS) $(DS4_LINK_LIBS)
endif

ds4_agent_test: ds4_agent_test.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o $(CORE_OBJS)
ifeq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS) -o $@ ds4_agent_test.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o $(CORE_OBJS) $(METAL_LDLIBS)
else ifeq ($(DS4_ROCM_BUILD_LOCKED),1)
	@set -eu; \
		tmp=$$(mktemp '$@.tmp.XXXXXX'); \
		trap '[ -z "$$tmp" ] || rm -f -- "$$tmp"' EXIT HUP INT TERM; \
		$(DS4_LINK) -o "$$tmp" ds4_agent_test.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o $(CORE_OBJS) $(DS4_LINK_LIBS); \
		mv -f -- "$$tmp" '$@'; \
		tmp=
else
	$(DS4_LINK) -o $@ ds4_agent_test.o ds4_help.o ds4_web.o ds4_kvstore.o linenoise.o $(CORE_OBJS) $(DS4_LINK_LIBS)
endif

test: ds4_test ds4_agent_test ds4-eval q4k-dot-test mxfp4-dot-test \
	tests/test_layer_pack tests/test_engine_mgpu_placement tests/test_gpu_args \
	$(SAMPLING_TEST) ds4 ds4-server ds4-bench ds4-agent
	./ds4-eval --self-test-extractors
	./ds4_agent_test
	./ds4_test
	./tests/test_layer_pack
	./tests/test_engine_mgpu_placement
	./tests/test_gpu_args
	./tests/test_gpu_args_cli.sh
	./tests/test_sampling

dspark-acceptance: ds4
	DS4_DSPARK_MODEL="$(DS4_DSPARK_MODEL)" \
	DS4_DSPARK_SUPPORT="$(DS4_DSPARK_SUPPORT)" \
	sh tests/dspark_acceptance_fixture.sh

dspark-verify-depth: ds4_test
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "dspark-verify-depth: skipped, missing model $(DS4_TEST_MODEL)"; \
	elif [ ! -f "$(DS4_DSPARK_SUPPORT)" ]; then \
		echo "dspark-verify-depth: skipped, missing DSpark support $(DS4_DSPARK_SUPPORT)"; \
		echo "dspark-verify-depth: run ./download_model.sh ds4f-dspark or set DS4_DSPARK_SUPPORT=FILE"; \
	else \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_DSPARK="$(DS4_DSPARK_SUPPORT)" ./ds4_test --dspark-verify-depth; \
	fi

mtp-verify-depth: ds4_test
	@if [ ! -f "$(DS4_TEST_MODEL)" ]; then \
		echo "mtp-verify-depth: skipped, missing model $(DS4_TEST_MODEL)"; \
	elif [ ! -f "$(DS4_TEST_MTP)" ]; then \
		echo "mtp-verify-depth: skipped, missing MTP support $(DS4_TEST_MTP)"; \
		echo "mtp-verify-depth: set DS4_TEST_MTP=FILE to a legacy support GGUF"; \
	else \
		DS4_TEST_MODEL="$(DS4_TEST_MODEL)" DS4_TEST_MTP="$(DS4_TEST_MTP)" ./ds4_test --mtp-verify-depth; \
	fi

q4k-dot-test: tests/test_q4k_dot.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o tests/test_q4k_dot tests/test_q4k_dot.c -lm -pthread
	./tests/test_q4k_dot

mxfp4-dot-test: tests/test_mxfp4_dot.c
	$(CC) -O2 -Wall -Wextra -std=c99 -o tests/test_mxfp4_dot tests/test_mxfp4_dot.c -lm
	./tests/test_mxfp4_dot

clean:
	rm -f ds4 ds4-server ds4-bench ds4-eval ds4-agent ds4_cpu ds4_native ds4_server_test ds4_test ds4_agent_test gguf-tools/quality-testing/score_official gguf-tools/quality-testing/score_official.o speed-bench/metal_decode_schedule_bench speed-bench/metal_prefill_variant_bench speed-bench/*.o tests/test_q4k_dot tests/test_mxfp4_dot tests/test_mxfp4_metal tests/test_mxfp4_rocm tests/bench_mxfp4_rocm tests/test_rocm_device_selection tests/test_rocm_xdev tests/test_rocm_tp_kernels tests/test_rocm_cpu_moe_offload tests/test_mxfp4_cuda tests/test_metal_session_batch tests/test_gpu_xdev tests/test_gpu_model_cache tests/test_gpu_lookup_cache_strict tests/test_engine_mgpu_refusal tests/test_engine_mgpu_runtime tests/test_engine_correctness tests/test_sampling tests/test_cuda_session_batch tests/test_cuda_mixed_batch tests/*.o *.o tests/cuda_long_context_smoke tests/cuda_long_context_smoke.o .rocm-config .rocm-config.tmp .rocm-config.tmp.* ds4*.tmp.* tests/*.tmp.* gguf-tools/quality-testing/score_official.tmp.* *.hipv4-* *.hipfb-* *.host-*
	rm -rf .rocm-race-test.*
