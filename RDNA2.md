# DS4 on RDNA2

This is the ROCm setup for discrete RDNA2 cards using the `gfx1030` target,
including Radeon Pro V620 and Radeon Pro W6800.

## Requirements

Install a ROCm release that supports the card and provides `hipcc`, hipBLAS,
and hipCUB. The RDNA2 path does **not** use rocWMMA or hipBLASLt: gfx10 has no
WMMA instructions, and DS4 instead uses wave32 kernels plus native packed-int8
dot products.

The user running DS4 must be able to open `/dev/kfd` and the matching
`/dev/dri/renderD*` node. On common Linux installations this means membership
in the `render` and `video` groups. Verify the target before building:

```sh
rocminfo | grep -A4 'Name:.*gfx1030'
```

## Build

Build all binaries for RDNA2:

```sh
make rdna2 -j"$(nproc)"
```

This is equivalent to:

```sh
make rocm ROCM_ARCH=gfx1030 -j"$(nproc)"
```

The build forces wave32 and disables the gfx11-only rocWMMA kernels. Their
existing shared-memory and wave-parallel fallbacks remain active. A binary also
checks its compiled gfx target at startup, so accidentally running a gfx1151
binary on gfx1030 fails with a rebuild instruction instead of a late kernel
launch error.

For resident MXFP4 prefill, gfx1030 automatically uses the lower-LDS tile4
kernel from 256 tokens onward. On the V620 used to develop this path, the
synthetic 256-token case improved from about 44.2 ms to 42.7 ms, and the
512-token case from about 86.3 ms to 80.0 ms. Set
`DS4_ROCM_ENABLE_MXFP4_TILE4=0` for a diagnostic rollback.

## Select one or more cards

For ordinary single-GPU execution, select one card:

```sh
./ds4 --gpu-devices 0 -m /path/to/model.gguf -p "Hello"
./ds4 --gpu-devices 1 -m /path/to/model.gguf -p "Hello"
```

You can instead restrict HIP visibility. The visible card is then device 0 in
that process:

```sh
HIP_VISIBLE_DEVICES=1 ./ds4 -m /path/to/model.gguf -p "Hello"
```

The startup log identifies HIP's visible logical device index and its PCI bus
address, plus the gfx target, RDNA2 packed-dot profile, compute-unit count, and
VRAM. With `HIP_VISIBLE_DEVICES=1`, the selected card is therefore logged as
logical device 0; use the PCI address to distinguish identical cards.
For DeepSeek Flash, `--gpu-tensor-parallel` enables the paired local
tensor/expert-parallel path for an even device list. Device order defines the
pairs: the first half contains the
pipeline homes and the second half their partners. A two-card machine therefore
uses `0,1`. Keep `--gpu-tensor-parallel` explicit so the intended topology is
unambiguous.

Every ROCm local-TP launch must also select exactly one explicit dynamic routed
expert source:

- `--cpu-moe-offload` copies the dynamic routed-expert source into locked CPU
  RAM and caches selected weights in VRAM.
- `--ssd-streaming` keeps the dynamic source file-backed and services cache
  misses from the GGUF while caching selected weights in VRAM.

The two flags are mutually exclusive. Passing both, or omitting both, is an
invalid ROCm local-TP configuration. SSD streaming is therefore supported; it
is an alternative source, not something local TP forbids.

### Two 32 GiB V620s with CPU-RAM experts

Select the RAM source and use remaining VRAM as a selected-expert cache. The
dynamic routed-expert arena is required to be locked: configure an unlimited
Linux memlock limit and verify it before launching. On this host, the direct
same-shell setup is:

```sh
# Run this in the same shell that will exec DS4. It changes this shell's soft
# and hard limits without running DS4 as root.
sudo prlimit --pid $$ --memlock=unlimited:unlimited
grep 'Max locked memory' /proc/$$/limits
/usr/bin/bash -c 'ulimit -l'
```

The last command should print `unlimited`. Some shells cache the value displayed
by their own `ulimit` builtin after an external `prlimit`, so `/proc` and the
child-shell check are authoritative. For a PAM login, an administrator can set
the launching user's soft and hard `memlock` limits to `unlimited` in
`/etc/security/limits.d/ds4.conf`. A systemd service should use
`LimitMEMLOCK=infinity`; containers need the equivalent unlimited memlock
setting. DS4 refuses startup when the limit cannot lock the complete
routed-expert arena; it also requires the arena plus 6 GiB to remain available
in system RAM.

Then launch:

```sh
MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf

env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  HIP_VISIBLE_DEVICES=0,1 ./ds4 --rocm \
  --gpu-devices 0,1 --gpu-vram auto \
  --gpu-tensor-parallel --cpu-moe-offload \
  -m "$MODEL" --ctx 32768 --temp 0 --tokens 32 -p "Hello"
```

This is not CPU inference: the RAM arena is a weight source and the routed MoE
matrix kernels run on the GPUs. The lock applies to that routed source, not to
every model allocation. The host still needs room for non-routed model state
and runtime overhead. This mode does not promise that the model mapping or its
file descriptor is closed; their lifecycle is independent of the routed source.
Do not combine this flag with `--ssd-streaming`; select the SSD source below
instead.

`DS4_CPU_MOE_ALLOW_UNLOCKED=1` bypasses the lock only for unsafe diagnostics;
it permits paging and must not be treated as equivalent to a locked-RAM run.

### Two 32 GiB V620s with SSD-backed misses

Select the file-backed source when the routed-expert RAM arena is not desired.
This is a supported ROCm local-TP configuration:

```sh
MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf

env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  HIP_VISIBLE_DEVICES=0,1 ./ds4 --rocm \
  --gpu-devices 0,1 --gpu-vram auto \
  --gpu-tensor-parallel --ssd-streaming \
  -m "$MODEL" --ctx 32768 --temp 0 --tokens 32 -p "Hello"
```

Here dynamic routed-expert cache misses remain file-backed. Keep the GGUF
available for the life of the process and record the selected cache budget and
miss behavior when benchmarking. Do not add `--cpu-moe-offload`; the two source
flags are mutually exclusive.

Cache sizing is per GPU in this mode. A plain
`--ssd-streaming-cache-experts N` requests exactly `N` persistent slots on each
V620; the backend's 2 GiB transient workspace is added outside that count, and
startup fails rather than silently shrinking `N`. An `NGB` value instead caps
each V620's total dynamic-MoE cache/workspace after graph, future-KV, and
allocator safety reserves. Lower-half home tiers may retain a disjoint
Q8-to-F16 acceleration cache (up to 4 GiB). Upper-half local-TP partner tiers
use the native packed-Q8 TP kernels, so automatic sizing gives that otherwise
unused allowance to persistent expert slots instead. Exact expert counts and
explicit byte caps remain caps rather than being silently enlarged. Set
`DS4_ROCM_TP_PARTNER_Q8_F16_CACHE=1` to restore the old symmetric Q8 allowance
for a diagnostic A/B. Expert and Q8 caches never claim the same free VRAM, and
the post-reserve free VRAM may produce a lower allocation on either card.

### Measured two-V620 results

The following measurements were taken on 2026-08-25 with two 32 GiB Radeon Pro
V620s, the 0731 IQ2XXS/w2Q2K Flash GGUF, a 32768-token context, a 64-token
prefill chunk, deterministic sampling, and no competing GPU process. Each
process received the same request twice: emit decimal integers 1 through 64 and
nothing else. Both turns produced the exact requested sequence. The SSD A/B
was alternated rollback/default/rollback/default under otherwise identical
commands:

```sh
MODEL=gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf
PROMPT='Respond with the decimal integers 1 through 64 separated by single spaces and nothing else.'

printf '/nothink\n%s\n%s\n/quit\n' "$PROMPT" "$PROMPT" |
  env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
    HIP_VISIBLE_DEVICES=0,1 ./ds4 --rocm \
    --gpu-devices 0,1 --gpu-vram 32,32 --gpu-tensor-parallel \
    --ssd-streaming --ssd-streaming-cache-experts 32GB \
    -m "$MODEL" --ctx 32768 --prefill-chunk 64 \
    --temp 0 --seed 1 --tokens 128
```

| Dynamic source / assignment | Cold prefill | Cold decode | Warm prefill | Warm decode | Tier 0 misses | Tier 1 misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SSD, rollback run 1 | 8.00 | 11.89 | 14.85 | 13.22 | 3,592 | 6,371 |
| SSD, cache-aware run 1 | 7.99 | 13.88 | 17.67 | **16.48** | 2,915 | 4,214 |
| SSD, rollback run 2 | 8.00 | 11.97 | 14.96 | 13.25 | 3,592 | 6,371 |
| SSD, cache-aware run 2 | 8.00 | 13.90 | 17.64 | **16.48** | 2,915 | 4,214 |
| locked RAM, rollback | 4.74 | 11.80 | 13.16 | 12.90 | 4,765 | 6,305 |
| locked RAM, cache-aware | 5.08 | 13.92 | 17.95 | **16.43** | 2,951 | 4,190 |

Rates are tokens/second. The two reproducible SSD A/B pairs reduce total misses
from 9,963 to 7,129 and the critical per-tier maximum from 6,371 to 4,214.
`DS4_ROCM_CPU_MOE_CACHE_AWARE_ASSIGNMENT=0` is the diagnostic rollback. A later
post-fix SSD smoke on the same command completed both exact turns at 12.55 cold
and 15.71 warm decode, so the observed default warm range is 15.71--16.48
tokens/s rather than a promise of one fixed clock-dependent number. The final
post-hardening binary completed the same exact SSD turns at 13.84 cold and 16.45
warm decode; its locked-RAM run completed them at 13.89 cold and 16.42 warm.

At startup the SSD run placed 7.93 GiB of selective weights plus 22.31 GiB of
dynamic expert workspace/cache on tier 0, and 6.95 GiB plus 23.75 GiB on tier
1. The corresponding useful totals are about 30.24 and 30.70 GiB. Locked RAM
uses a 72.56 GiB anonymous, prefaulted, locked routed-expert arena; the GPUs run
the expert kernels and use the same per-tier cache policy. SSD remains a fully
supported alternative: its misses use the duplicated GGUF descriptor and
per-tier pinned staging rather than being silently redirected to RAM.

An older 6.93 tokens/s SSD number came from a different two-process layer-split
topology and must not be reported as a local-TP result.

## Validate

First run the exact two-card suite. It rejects any visibility other than the
two-card pair and exercises explicit selection, cross-device transport, TP
kernels, and CPU-RAM expert caching:

```sh
env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  HIP_VISIBLE_DEVICES=0,1 make test-rdna2 ROCM_ARCH=gfx1030
```

The per-card commands remain useful for isolating a failure:

```sh
HIP_VISIBLE_DEVICES=0 make test-mxfp4-rocm ROCM_ARCH=gfx1030
HIP_VISIBLE_DEVICES=1 make test-mxfp4-rocm ROCM_ARCH=gfx1030

# With both cards visible, verify each explicit HIP device index.
DS4_TEST_ROCM_DEVICE=0 make test-rocm-device-selection ROCM_ARCH=gfx1030
DS4_TEST_ROCM_DEVICE=1 make test-rocm-device-selection ROCM_ARCH=gfx1030
```

Then run the model-independent core ROCm suite and a model-backed greedy
comparison against a known-good backend.  `test-rocm` deliberately does not
try to open the 80+ GiB release model on one card; the two explicit local-TP
commands below are the model-backed gate. Run both dynamic-source
configurations; success of one does not validate the other:

```sh
make test-rocm ROCM_ARCH=gfx1030
./ds4 --gpu-devices 0 --quality --temp 0 \
  -m /path/to/model.gguf -p "Write a short C function."

# Locked-RAM source.
env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  HIP_VISIBLE_DEVICES=0,1 ./ds4 --rocm \
  --gpu-devices 0,1 --gpu-vram auto \
  --gpu-tensor-parallel --cpu-moe-offload --quality --temp 0 \
  -m ./ds4flash.gguf -p "Write a short C function."

# File-backed source.
env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  HIP_VISIBLE_DEVICES=0,1 ./ds4 --rocm \
  --gpu-devices 0,1 --gpu-vram auto \
  --gpu-tensor-parallel --ssd-streaming --quality --temp 0 \
  -m ./ds4flash.gguf -p "Write a short C function."
```

The 262144-capacity allocator/runtime path has a model-backed SSD smoke. With
`--ctx 262144 --prefill-chunk 64`, startup reserved 3.38 GiB of KV storage
(`raw=0.02`, `compressed=3.36`), reported 65,538 compressed rows, and completed
two exact greedy 1-through-64 turns. The final binary's 64-token warm decode was
15.86 tokens/s. This proves
that the advertised context allocation and short-decode path start and run; it
does **not** prove arithmetic at a filled 262144-token frontier.

The filled-frontier acceptance run is therefore still pending. Prepare a
prompt that tokenizes to at least 262144 tokens, then measure the exact frontier
with both sources. Do not mark the filled frontier validated until both commands
complete and their CSVs, startup memory, cache behavior, and generated text are
reviewed:

```sh
# PENDING: locked-RAM source.
env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  HIP_VISIBLE_DEVICES=0,1 ./ds4-bench --rocm \
  --gpu-devices 0,1 --gpu-vram auto \
  --gpu-tensor-parallel --cpu-moe-offload \
  -m ./ds4flash.gguf --prompt-file /path/to/at-least-262144-token.txt \
  --ctx-start 262144 --ctx-max 262144 --gen-tokens 32 \
  --csv /tmp/v620-ram-262144.csv

# PENDING: file-backed source.
env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  HIP_VISIBLE_DEVICES=0,1 ./ds4-bench --rocm \
  --gpu-devices 0,1 --gpu-vram auto \
  --gpu-tensor-parallel --ssd-streaming \
  -m ./ds4flash.gguf --prompt-file /path/to/at-least-262144-token.txt \
  --ctx-start 262144 --ctx-max 262144 --gen-tokens 32 \
  --csv /tmp/v620-ssd-262144.csv
```

For performance measurements, benchmark decode (`n_tokens=1`) and prefill
sizes such as 32 and 256 tokens separately. Do not reuse Strix Halo throughput
expectations: V620 is a discrete GPU with a different memory system, and the
Strix-specific GTT setup in [STRIXHALO.md](STRIXHALO.md) does not apply.

The synthetic routed-MoE benchmark accepts an optional occupancy variant:

```sh
make tests/bench_mxfp4_rocm ROCM_ARCH=gfx1030
tests/bench_mxfp4_rocm 256 5
tests/bench_mxfp4_rocm 256 5 tile8
tests/bench_mxfp4_rocm 256 5 tile4
tests/bench_mxfp4_rocm 256 5 row64
tests/bench_mxfp4_rocm 256 5 rgroup4
```
