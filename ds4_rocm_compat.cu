#include <hip/hip_runtime.h>

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_gpu_mgpu.h"
#include "ds4_gpu.h"
#include "ds4_gpu_args.h"

/* Core ROCm owns the per-tier BLAS/kernel context.  This file owns device
 * transport resources and selective weight slabs. */
extern "C" int ds4_rocm_init_device_context(int tier, int physical_device,
                                              size_t budget_bytes);
extern "C" int ds4_rocm_activate_device_context(int tier);
extern "C" int ds4_rocm_defer_tensor_owner(void *ptr, uint64_t bytes,
                                             int logical_tier,
                                             int physical_device);

static void *g_xdev_bounce[DS4_MAX_GPUS][DS4_MAX_GPUS];
static size_t g_xdev_bounce_bytes[DS4_MAX_GPUS][DS4_MAX_GPUS];
static hipStream_t g_xdev_stream[DS4_MAX_GPUS];
static hipEvent_t g_xdev_done[DS4_MAX_GPUS];
static hipEvent_t g_default_ready[DS4_MAX_GPUS];
static int g_current_tier = -1;
static int g_force_host_bounce;
static int g_sync_xdev;

struct rocm_cache_range {
    uint64_t source_offset;
    uint64_t bytes;
    uint64_t slab_id;           /* Stable association across partial release. */
    int device_id;              /* Physical device expected by the resolver. */
    void *device_ptr;
};

struct rocm_cache_slab {
    uint64_t slab_id;
    int physical_device;        /* Physical owner of the HIP allocation. */
    void *base;
    uint64_t bytes;
};

static rocm_cache_range *g_cache_ranges;
static size_t g_cache_range_count;
static size_t g_cache_range_capacity;
static rocm_cache_slab *g_cache_slabs;
static size_t g_cache_slab_count;
static size_t g_cache_slab_capacity;
static uint64_t g_cache_next_slab_id = 1;
static const void *g_cache_model_map;
static uint64_t g_cache_model_size;
static const void *g_support_model_map;
static uint64_t g_support_model_size;
static uint64_t g_support_offset_bias;

static int rocm_tier_valid(int tier) {
    return tier >= 0 && tier < g_n_gpus;
}

static int rocm_physical_to_tier(int physical_device) {
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (g_gpu[tier].device_id == physical_device) return tier;
    }
    return -1;
}

static int rocm_tensor_tier(const ds4_gpu_tensor *t) {
    if (!t || t->device_id < 0) return 0;
    return t->device_id;
}

static int rocm_hip_ok(hipError_t err, const char *what) {
    if (err == hipSuccess) return 1;
    fprintf(stderr, "ds4: ROCm %s failed: %s\n", what,
            hipGetErrorString(err));
    return 0;
}

static int rocm_set_physical(int physical_device) {
    return rocm_hip_ok(hipSetDevice(physical_device), "set device");
}

struct rocm_physical_device_guard {
    int previous;
};

static int rocm_physical_device_guard_begin(
        rocm_physical_device_guard *guard, const char *what) {
    guard->previous = -1;
    return rocm_hip_ok(hipGetDevice(&guard->previous), what);
}

static int rocm_physical_device_guard_restore(
        rocm_physical_device_guard *guard, const char *what) {
    const int previous = guard->previous;
    guard->previous = -1;
    return previous >= 0 && rocm_hip_ok(hipSetDevice(previous), what);
}

static int rocm_physical_device_guard_finish(
        rocm_physical_device_guard *guard, int operation_ok,
        const char *what) {
    const int restore_ok = rocm_physical_device_guard_restore(guard, what);
    return operation_ok && restore_ok;
}

static int rocm_arch_matches(const char *runtime_arch) {
    const char *compiled = DS4_ROCM_ARCH_NAME;
    if (!runtime_arch || strncmp(compiled, "gfx", 3) != 0) return 0;
    const size_t n = strlen(compiled);
    return strncmp(runtime_arch, compiled, n) == 0 &&
           (runtime_arch[n] == '\0' || runtime_arch[n] == ':');
}

static int rocm_cache_range_in_slab(const rocm_cache_range *range,
                                    const rocm_cache_slab *slab) {
    if (!range || !range->device_ptr || !slab || !slab->base ||
        range->slab_id == 0 || range->slab_id != slab->slab_id ||
        slab->bytes == 0) {
        return 0;
    }
    const uintptr_t ptr = (uintptr_t)range->device_ptr;
    const uintptr_t base = (uintptr_t)slab->base;
    if (ptr < base) return 0;
    const uint64_t offset = (uint64_t)(ptr - base);
    return offset < slab->bytes && range->bytes <= slab->bytes - offset;
}

static int rocm_cache_release(void) {
    int previous = -1;
    (void)hipGetDevice(&previous);

    size_t release_bytes[DS4_MAX_GPUS] = {};

    /* Refuse a partial teardown when an allocation owner cannot even be
     * identified or its aggregate accounting does not reconcile. */
    for (size_t i = 0; i < g_cache_slab_count; i++) {
        const rocm_cache_slab *slab = &g_cache_slabs[i];
        if (!slab->base) continue;
        const int tier = rocm_physical_to_tier(slab->physical_device);
        int duplicate_id = slab->slab_id == 0;
        for (size_t prior = 0; prior < i && !duplicate_id; prior++) {
            duplicate_id = g_cache_slabs[prior].base &&
                g_cache_slabs[prior].slab_id == slab->slab_id;
        }
        if (duplicate_id || tier < 0 ||
            g_gpu[tier].device_id != slab->physical_device ||
            slab->bytes > (uint64_t)SIZE_MAX ||
            (size_t)slab->bytes > SIZE_MAX - release_bytes[tier]) {
            fprintf(stderr,
                    "ds4: ROCm selective cache owner/accounting preflight "
                    "failed on physical device %d\n",
                    slab->physical_device);
            if (previous >= 0) {
                (void)rocm_hip_ok(hipSetDevice(previous),
                                  "restore device after cache preflight");
            }
            return 0;
        }
        release_bytes[tier] += (size_t)slab->bytes;
    }
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (release_bytes[tier] > g_gpu[tier].used_bytes) {
            fprintf(stderr,
                    "ds4: ROCm selective cache aggregate accounting "
                    "underflow on tier %d\n",
                    tier);
            if (previous >= 0) {
                (void)rocm_hip_ok(hipSetDevice(previous),
                                  "restore device after cache preflight");
            }
            return 0;
        }
    }

    /* Every resolver entry must be backed by an owned slab.  Silently
     * deleting an orphan would hide an existing ownership/accounting bug. */
    for (size_t r = 0; r < g_cache_range_count; r++) {
        int found = 0;
        for (size_t s = 0; s < g_cache_slab_count; s++) {
            if (rocm_cache_range_in_slab(&g_cache_ranges[r],
                                         &g_cache_slabs[s])) {
                found = 1;
                break;
            }
        }
        if (!found) {
            fprintf(stderr,
                    "ds4: FATAL: ROCm cache range has no owning slab\n");
            abort();
        }
    }

    /* A range can still be consumed by the eager/default stream when model
     * teardown starts.  Synchronize every physical owner before freeing any
     * slab, so a later sync failure cannot leave an already-freed peer range
     * in flight. */
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (release_bytes[tier] == 0) continue;
        if (!rocm_set_physical(g_gpu[tier].device_id) ||
            !rocm_hip_ok(hipDeviceSynchronize(),
                         "synchronize selective cache owner")) {
            if (previous >= 0) {
                (void)rocm_hip_ok(hipSetDevice(previous),
                                  "restore device after cache sync");
            }
            return 0;
        }
    }

    int ok = 1;
    for (size_t i = 0; i < g_cache_slab_count; i++) {
        rocm_cache_slab *slab = &g_cache_slabs[i];
        if (!slab->base) continue;
        const int tier = rocm_physical_to_tier(slab->physical_device);
        if (!rocm_set_physical(slab->physical_device) ||
            !rocm_hip_ok(hipFree(slab->base), "free selective cache slab")) {
            /* Retain the exact pointer and physical owner for a retry. */
            ok = 0;
            continue;
        }
        if (tier < 0 || slab->bytes > (uint64_t)SIZE_MAX ||
            g_gpu[tier].used_bytes < (size_t)slab->bytes) {
            fprintf(stderr,
                    "ds4: FATAL: ROCm selective cache accounting "
                    "underflow on device %d\n",
                    slab->physical_device);
            abort();
        }
        g_gpu[tier].used_bytes -= (size_t)slab->bytes;
        slab->base = NULL;
        slab->bytes = 0;
    }

    /* Keep only resolver entries whose slab could not be freed. */
    size_t range_out = 0;
    for (size_t r = 0; r < g_cache_range_count; r++) {
        int retained = 0;
        for (size_t s = 0; s < g_cache_slab_count; s++) {
            if (rocm_cache_range_in_slab(&g_cache_ranges[r],
                                         &g_cache_slabs[s])) {
                retained = 1;
                break;
            }
        }
        if (retained) g_cache_ranges[range_out++] = g_cache_ranges[r];
    }
    g_cache_range_count = range_out;

    size_t slab_out = 0;
    for (size_t s = 0; s < g_cache_slab_count; s++) {
        if (g_cache_slabs[s].base) {
            g_cache_slabs[slab_out++] = g_cache_slabs[s];
        }
    }
    g_cache_slab_count = slab_out;

    if (g_cache_slab_count == 0) {
        free(g_cache_slabs);
        g_cache_slabs = NULL;
        g_cache_slab_capacity = 0;
    }
    if (g_cache_range_count == 0) {
        free(g_cache_ranges);
        g_cache_ranges = NULL;
        g_cache_range_capacity = 0;
    }
    if (previous >= 0 &&
        !rocm_hip_ok(hipSetDevice(previous),
                     "restore device after cache release")) {
        ok = 0;
    }
    return ok && g_cache_slab_count == 0 && g_cache_range_count == 0;
}

static int rocm_transport_release(void) {
    int previous = -1;
    (void)hipGetDevice(&previous);

    for (int i = 0; i < g_n_gpus; i++) {
        if ((g_xdev_done[i] || g_default_ready[i] || g_xdev_stream[i]) &&
            !rocm_set_physical(g_gpu[i].device_id)) {
            if (previous >= 0) {
                (void)rocm_hip_ok(hipSetDevice(previous),
                                  "restore device after transport preflight");
            }
            return 0;
        }
    }

    int ok = 1;
    for (int i = 0; i < DS4_MAX_GPUS; i++) {
        const int physical = (i < g_n_gpus) ? g_gpu[i].device_id : -1;
        const int has_device_owner = g_xdev_done[i] || g_default_ready[i] ||
                                     g_xdev_stream[i];
        const int active = !has_device_owner ||
            (physical >= 0 && rocm_set_physical(physical));
        if (has_device_owner && !active) ok = 0;
        if (g_xdev_done[i]) {
            if (active && rocm_hip_ok(hipEventDestroy(g_xdev_done[i]),
                                      "destroy xdev completion event")) {
                g_xdev_done[i] = NULL;
            } else {
                ok = 0;
            }
        }
        if (g_default_ready[i]) {
            if (active && rocm_hip_ok(hipEventDestroy(g_default_ready[i]),
                                      "destroy xdev readiness event")) {
                g_default_ready[i] = NULL;
            } else {
                ok = 0;
            }
        }
        if (g_xdev_stream[i]) {
            if (active && rocm_hip_ok(hipStreamDestroy(g_xdev_stream[i]),
                                      "destroy xdev stream")) {
                g_xdev_stream[i] = NULL;
            } else {
                ok = 0;
            }
        }
        for (int j = 0; j < DS4_MAX_GPUS; j++) {
            if (g_xdev_bounce[i][j]) {
                if (rocm_hip_ok(hipHostFree(g_xdev_bounce[i][j]),
                                "free xdev host bounce")) {
                    g_xdev_bounce[i][j] = NULL;
                    g_xdev_bounce_bytes[i][j] = 0;
                } else {
                    ok = 0;
                }
            }
        }
    }
    if (previous >= 0 &&
        !rocm_hip_ok(hipSetDevice(previous),
                     "restore device after transport release")) {
        ok = 0;
    }
    if (ok) {
        memset(g_gpu_peer_ok, 0, sizeof(g_gpu_peer_ok));
        g_current_tier = -1;
    }
    return ok;
}

/* Called by the core ds4_gpu_cleanup path before it destroys the per-tier
 * BLAS contexts.  It is intentionally idempotent for partial-init unwind. */
extern "C" int ds4_rocm_cleanup_mgpu_backend(void) {
    /* Cache ranges may have uploads or peer readers ordered through the
     * transport streams/events.  If even one slab owner remains, preserve
     * the complete transport rather than partially dismantling its fences. */
    if (!rocm_cache_release()) return 0;
    if (rocm_transport_release()) {
        g_cache_model_map = NULL;
        g_cache_model_size = 0;
        g_support_model_map = NULL;
        g_support_model_size = 0;
        g_support_offset_bias = 0;
        return 1;
    }
    return 0;
}

static int rocm_transport_ensure_tier(int tier) {
    if (!rocm_tier_valid(tier) ||
        !rocm_set_physical(g_gpu[tier].device_id)) return 0;
    if (!g_xdev_stream[tier] &&
        !rocm_hip_ok(hipStreamCreate(&g_xdev_stream[tier]),
                     "create xdev stream")) {
        return 0;
    }
    if (!g_xdev_done[tier] &&
        !rocm_hip_ok(hipEventCreateWithFlags(&g_xdev_done[tier],
                                              hipEventDisableTiming),
                     "create xdev completion event")) {
        return 0;
    }
    if (!g_default_ready[tier] &&
        !rocm_hip_ok(hipEventCreateWithFlags(&g_default_ready[tier],
                                              hipEventDisableTiming),
                     "create xdev readiness event")) {
        return 0;
    }
    g_gpu_peer_ok[tier][tier] = 1;
    return 1;
}

__global__ static void rocm_peer_read_probe_kernel(unsigned char *dst,
                                                    const unsigned char *src,
                                                    size_t bytes) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < bytes) dst[i] = src[i];
}

static int rocm_validate_peer_direction(int src_tier, int dst_tier) {
    static const size_t sizes[] = {
        4u * 1024u,
        256u * 1024u,
        1u * 1024u * 1024u,
        16u * 1024u * 1024u,
    };
    const size_t max_bytes = sizes[sizeof(sizes) / sizeof(sizes[0]) - 1u];
    unsigned char *host_src = NULL;
    unsigned char *host_dst = NULL;
    void *src = NULL;
    void *dst = NULL;
    int valid = 0;

    host_src = (unsigned char *)malloc(max_bytes);
    host_dst = (unsigned char *)malloc(max_bytes);
    if (!host_src || !host_dst) goto done;
    if (!rocm_set_physical(g_gpu[src_tier].device_id) ||
        hipMalloc(&src, max_bytes) != hipSuccess) {
        (void)hipGetLastError();
        goto done;
    }
    if (!rocm_set_physical(g_gpu[dst_tier].device_id) ||
        hipMalloc(&dst, max_bytes) != hipSuccess) {
        (void)hipGetLastError();
        goto done;
    }

    valid = 1;
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]) && valid; s++) {
        const size_t bytes = sizes[s];
        for (int iter = 0; iter < 3 && valid; iter++) {
            for (size_t i = 0; i < bytes; i++) {
                host_src[i] = (unsigned char)
                    ((i * 31u + s * 53u + (size_t)iter * 17u + 11u) & 0xffu);
            }
            if (!rocm_set_physical(g_gpu[src_tier].device_id) ||
                hipMemcpy(src, host_src, bytes, hipMemcpyHostToDevice) !=
                    hipSuccess ||
                hipMemcpyPeer(dst, g_gpu[dst_tier].device_id,
                              src, g_gpu[src_tier].device_id, bytes) !=
                    hipSuccess ||
                !rocm_set_physical(g_gpu[dst_tier].device_id) ||
                hipMemcpy(host_dst, dst, bytes, hipMemcpyDeviceToHost) !=
                    hipSuccess ||
                memcmp(host_src, host_dst, bytes) != 0) {
                (void)hipGetLastError();
                valid = 0;
            }
        }
    }
    if (valid) {
        const size_t bytes = 1u * 1024u * 1024u;
        for (size_t i = 0; i < bytes; i++) {
            host_src[i] = (unsigned char)((i * 43u + 23u) & 0xffu);
        }
        if (!rocm_set_physical(g_gpu[dst_tier].device_id) ||
            hipMemcpy(dst, host_src, bytes, hipMemcpyHostToDevice) !=
                hipSuccess ||
            !rocm_set_physical(g_gpu[src_tier].device_id)) {
            valid = 0;
        } else {
            hipLaunchKernelGGL(rocm_peer_read_probe_kernel,
                               dim3((unsigned)((bytes + 255u) / 256u)),
                               dim3(256), 0, 0,
                               (unsigned char *)src,
                               (const unsigned char *)dst, bytes);
            if (hipGetLastError() != hipSuccess ||
                hipDeviceSynchronize() != hipSuccess ||
                hipMemcpy(host_dst, src, bytes, hipMemcpyDeviceToHost) !=
                    hipSuccess ||
                memcmp(host_src, host_dst, bytes) != 0) {
                (void)hipGetLastError();
                valid = 0;
            }
        }
    }

done:
    if (dst) {
        (void)hipSetDevice(g_gpu[dst_tier].device_id);
        (void)hipFree(dst);
    }
    if (src) {
        (void)hipSetDevice(g_gpu[src_tier].device_id);
        (void)hipFree(src);
    }
    free(host_src);
    free(host_dst);
    return valid;
}

/* Decode-island graph capture is CUDA-only for now; ROCm decodes eagerly. */
extern "C" int ds4_gpu_decode_graphs_supported(void) { return 0; }
extern "C" int ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key) { (void)key; return -1; }
extern "C" int ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key) { (void)key; return -1; }
extern "C" void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key) { (void)key; }
extern "C" void ds4_gpu_decode_graphs_invalidate(void) {}

extern "C" int ds4_gpu_init_multi(const ds4_gpu_config *cfg) {
    if (!cfg || cfg->n_gpus < 1 || cfg->n_gpus > DS4_MAX_GPUS) return 0;

    int visible = 0;
    if (!rocm_hip_ok(hipGetDeviceCount(&visible), "get device count") ||
        visible <= 0) {
        return 0;
    }
    for (int i = 0; i < cfg->n_gpus; i++) {
        const int physical = cfg->device_indices[i];
        if (physical < 0 || physical >= visible) {
            fprintf(stderr, "ds4: ROCm device %d is outside visible range 0..%d\n",
                    physical, visible - 1);
            return 0;
        }
        for (int j = 0; j < i; j++) {
            if (cfg->device_indices[j] == physical) {
                fprintf(stderr, "ds4: ROCm device %d was selected twice\n",
                        physical);
                return 0;
            }
        }
        hipDeviceProp_t prop;
        memset(&prop, 0, sizeof(prop));
        if (!rocm_hip_ok(hipGetDeviceProperties(&prop, physical),
                         "get device properties") ||
            !rocm_arch_matches(prop.gcnArchName) || prop.warpSize != 32) {
            fprintf(stderr,
                    "ds4: ROCm device %d (%s) is not compatible with this %s "
                    "wave32 binary\n",
                    physical,
                    prop.gcnArchName[0] ? prop.gcnArchName : "unknown",
                    DS4_ROCM_ARCH_NAME);
            return 0;
        }
    }

    /* Reinitialization is a supported lifecycle operation in the ownership
     * regressions.  The core contexts own streams, events, hipBLAS handles,
     * scratch, and per-device caches; dropping only the compatibility-layer
     * transport would make ds4_rocm_init_device_context() memset live owners
     * and leak every one of those allocations. */
    if (g_n_gpus > 0) {
        ds4_gpu_cleanup();
        if (g_n_gpus > 0) {
            fprintf(stderr,
                    "ds4: ROCm reinitialization refused because prior "
                    "device owners could not be released\n");
            return 0;
        }
    } else {
        if (!ds4_rocm_cleanup_mgpu_backend()) {
            fprintf(stderr,
                    "ds4: ROCm initialization refused because compatibility "
                    "owners could not be released\n");
            return 0;
        }
    }
    memset(g_gpu_peer_ok, 0, sizeof(g_gpu_peer_ok));
    g_n_gpus = cfg->n_gpus;
    g_force_host_bounce = getenv("DS4_FORCE_HOST_BOUNCE") != NULL;
    g_sync_xdev = getenv("DS4_ROCM_SYNC_XDEV") != NULL ||
                  getenv("DS4_CUDA_SYNC_XDEV") != NULL;

    for (int tier = 0; tier < g_n_gpus; tier++) {
        const int physical = cfg->device_indices[tier];
        g_gpu[tier].device_id = physical;
        g_gpu[tier].budget_bytes = cfg->vram_bytes[tier];
        g_gpu[tier].used_bytes = 0;
        if (!ds4_rocm_init_device_context(tier, physical,
                                          cfg->vram_bytes[tier]) ||
            !rocm_transport_ensure_tier(tier)) {
            ds4_gpu_cleanup();
            return 0;
        }
        g_gpu_peer_ok[tier][tier] = 1;
    }

    /* Enable and then data-validate every direction.  Some PCIe/driver
     * combinations advertise P2P yet corrupt realistic activation copies;
     * those directions automatically use the pinned-host fallback. */
    for (int src = 0; src < g_n_gpus; src++) {
        for (int dst = 0; dst < g_n_gpus; dst++) {
            if (src == dst) continue;
            int can_access = 0;
            if (hipDeviceCanAccessPeer(&can_access,
                                       g_gpu[src].device_id,
                                       g_gpu[dst].device_id) != hipSuccess ||
                !can_access || !rocm_set_physical(g_gpu[src].device_id)) {
                (void)hipGetLastError();
                continue;
            }
            hipError_t enable = hipDeviceEnablePeerAccess(
                    g_gpu[dst].device_id, 0);
            if (enable != hipSuccess &&
                enable != hipErrorPeerAccessAlreadyEnabled) {
                (void)hipGetLastError();
                continue;
            }
            (void)hipGetLastError();
            g_gpu_peer_ok[src][dst] =
                rocm_validate_peer_direction(src, dst);
            fprintf(stderr,
                    "ds4: ROCm peer path tier %d/device %d -> tier %d/device "
                    "%d %s\n",
                    src, g_gpu[src].device_id, dst, g_gpu[dst].device_id,
                    g_gpu_peer_ok[src][dst] ? "validated" :
                                              "disabled; using host bounce");
        }
    }

    if (!ds4_rocm_activate_device_context(0)) {
        ds4_gpu_cleanup();
        return 0;
    }
    g_current_tier = 0;
    return 1;
}

extern "C" int ds4_gpu_set_current_device(int tier) {
    if (!rocm_tier_valid(tier)) return 1;
    if (!ds4_rocm_activate_device_context(tier)) return 1;
    g_current_tier = tier;
    return 0;
}

extern "C" int ds4_gpu_set_current_device_fenced(int tier) {
    if (!rocm_tier_valid(tier)) return 1;
    const int previous = g_current_tier;
    if (previous < 0 || previous == tier) {
        return ds4_gpu_set_current_device(tier);
    }
    if (!rocm_set_physical(g_gpu[previous].device_id) ||
        !rocm_hip_ok(hipEventRecord(g_default_ready[previous], 0),
                     "fenced switch record")) {
        return 1;
    }
    if (ds4_gpu_set_current_device(tier) != 0 ||
        !rocm_hip_ok(hipStreamWaitEvent(0, g_default_ready[previous], 0),
                     "fenced switch wait")) {
        return 1;
    }
    if (g_gpu[tier].stream &&
        !rocm_hip_ok(hipStreamWaitEvent((hipStream_t)g_gpu[tier].stream,
                                       g_default_ready[previous], 0),
                     "fenced core stream wait")) {
        return 1;
    }
    return 0;
}

static void rocm_discard_unpublished_tensor_allocation(
        void *ptr, uint64_t bytes, int tier, int physical_device,
        int previous_physical_device) {
    if (ptr &&
        (!rocm_set_physical(physical_device) ||
         !rocm_hip_ok(hipFree(ptr),
                      "rollback tensor allocation after device restore"))) {
        if (bytes > (uint64_t)SIZE_MAX ||
            (size_t)bytes > SIZE_MAX - g_gpu[tier].used_bytes) {
            fprintf(stderr,
                    "ds4: FATAL: ROCm rollback tensor accounting overflow\n");
            abort();
        }
        g_gpu[tier].used_bytes += (size_t)bytes;
        if (!ds4_rocm_defer_tensor_owner(
                    ptr, bytes, tier, physical_device)) {
            fprintf(stderr,
                    "ds4: FATAL: ROCm rollback tensor owner could not be "
                    "deferred\n");
            abort();
        }
    }
    if (previous_physical_device >= 0) {
        (void)rocm_hip_ok(
                hipSetDevice(previous_physical_device),
                "retry device restore after tensor allocation rollback");
    }
}

extern "C" int ds4_gpu_tensor_alloc_on(ds4_gpu_tensor *t, int tier,
                                         uint64_t bytes) {
    if (!t) return 1;
    if (!rocm_tier_valid(tier) || bytes > (uint64_t)SIZE_MAX) return 2;
    if (bytes == 0) bytes = 1;
    rocm_physical_device_guard guard;
    if (!rocm_physical_device_guard_begin(
                &guard, "get active device before tensor allocation")) {
        return 3;
    }
    void *ptr = NULL;
    if (!rocm_set_physical(g_gpu[tier].device_id) ||
        !rocm_hip_ok(hipMalloc(&ptr, (size_t)bytes), "tensor alloc")) {
        (void)rocm_physical_device_guard_restore(
                &guard, "restore device after failed tensor allocation");
        return 3;
    }
    const int previous = guard.previous;
    if (!rocm_physical_device_guard_restore(
                &guard, "restore device after tensor allocation")) {
        rocm_discard_unpublished_tensor_allocation(
                ptr, bytes, tier, g_gpu[tier].device_id, previous);
        return 3;
    }
    t->ptr = ptr;
    t->bytes = bytes;
    t->owner = 1;
    t->device_id = tier;
    g_gpu[tier].used_bytes += (size_t)bytes;
    return 0;
}

extern "C" ds4_gpu_tensor *ds4_gpu_tensor_alloc_ptr_on(int tier,
                                                         uint64_t bytes) {
    if (!rocm_tier_valid(tier)) return NULL;
    ds4_gpu_tensor *t = (ds4_gpu_tensor *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    if (ds4_gpu_tensor_alloc_on(t, tier, bytes) != 0) {
        free(t);
        return NULL;
    }
    return t;
}

extern "C" ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed_on(int tier,
                                                             uint64_t bytes) {
    if (!rocm_tier_valid(tier) || bytes > (uint64_t)SIZE_MAX) return NULL;
    if (bytes == 0) bytes = 1;
    ds4_gpu_tensor *t = (ds4_gpu_tensor *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    rocm_physical_device_guard guard;
    if (!rocm_physical_device_guard_begin(
                &guard, "get active device before managed tensor allocation")) {
        free(t);
        return NULL;
    }
    void *ptr = NULL;
    if (!rocm_set_physical(g_gpu[tier].device_id) ||
        !rocm_hip_ok(hipMallocManaged(&ptr, (size_t)bytes),
                     "managed tensor alloc")) {
        (void)rocm_physical_device_guard_restore(
                &guard,
                "restore device after failed managed tensor allocation");
        free(t);
        return NULL;
    }
    const int previous = guard.previous;
    if (!rocm_physical_device_guard_restore(
                &guard, "restore device after managed tensor allocation")) {
        rocm_discard_unpublished_tensor_allocation(
                ptr, bytes, tier, g_gpu[tier].device_id, previous);
        free(t);
        return NULL;
    }
    t->ptr = ptr;
    t->bytes = bytes;
    t->owner = 1;
    t->device_id = tier;
    g_gpu[tier].used_bytes += (size_t)bytes;
    return t;
}

extern "C" void ds4_gpu_tensor_free_in_place(ds4_gpu_tensor *t) {
    if (!t) return;
    const int tier = rocm_tensor_tier(t);
    const uint64_t bytes = t->bytes;
    int previous = -1;
    (void)hipGetDevice(&previous);
    if (t->owner && t->ptr) {
        if (!rocm_tier_valid(tier)) {
            fprintf(stderr,
                    "ds4: FATAL: ROCm tensor has invalid owner tier %d\n",
                    tier);
            abort();
        }
        const int physical = g_gpu[tier].device_id;
        const int accounting_ok = bytes <= (uint64_t)SIZE_MAX &&
            g_gpu[tier].used_bytes >= (size_t)bytes;
        if (!accounting_ok || !rocm_set_physical(physical) ||
            !rocm_hip_ok(hipFree(t->ptr), "free tensor")) {
            /* This void API cannot surface a retryable error to its caller.
             * Transfer the descriptor to the core deferred-owner registry;
             * cleanup drains that registry before destroying device state. */
            if (!ds4_rocm_defer_tensor_owner(t->ptr, bytes, tier, physical)) {
                fprintf(stderr,
                        "ds4: FATAL: ROCm tensor owner could not be deferred\n");
                abort();
            }
            fprintf(stderr,
                    "ds4: ROCm deferred tensor owner on tier %d for cleanup\n",
                    tier);
            if (previous >= 0) {
                (void)rocm_hip_ok(hipSetDevice(previous),
                                  "restore device after tensor deferral");
            }
            memset(t, 0, sizeof(*t));
            t->device_id = -1;
            return;
        }
        g_gpu[tier].used_bytes -= (size_t)bytes;
    }
    if (previous >= 0 &&
        !rocm_hip_ok(hipSetDevice(previous),
                     "restore device after tensor free")) {
        fprintf(stderr,
                "ds4: FATAL: ROCm active device could not be restored after "
                "tensor free\n");
        abort();
    }
    memset(t, 0, sizeof(*t));
    t->device_id = -1;
}

extern "C" int ds4_gpu_tensor_device(const ds4_gpu_tensor *t) {
    return t ? t->device_id : -1;
}

extern "C" int ds4_gpu_tensor_copy_async(ds4_gpu_tensor *dst,
                                           const ds4_gpu_tensor *src,
                                           uint64_t bytes) {
    if (!dst || !src || bytes > dst->bytes || bytes > src->bytes) return 0;
    if (bytes == 0) return 1;
    return ds4_gpu_tensor_copy_xdev_default(dst, src, bytes);
}

static int rocm_xdev_bridge_producer(int tier) {
    if (!rocm_transport_ensure_tier(tier)) return 0;
    if (!rocm_hip_ok(hipEventRecord(g_default_ready[tier], 0),
                     "xdev default producer record") ||
        !rocm_hip_ok(hipStreamWaitEvent(g_xdev_stream[tier],
                                       g_default_ready[tier], 0),
                     "xdev wait default producer")) {
        return 0;
    }
    if (g_gpu[tier].stream && g_gpu[tier].boundary_event) {
        if (!rocm_hip_ok(hipEventRecord(
                                (hipEvent_t)g_gpu[tier].boundary_event,
                                (hipStream_t)g_gpu[tier].stream),
                         "xdev core producer record") ||
            !rocm_hip_ok(hipStreamWaitEvent(
                                g_xdev_stream[tier],
                                (hipEvent_t)g_gpu[tier].boundary_event, 0),
                         "xdev wait core producer")) {
            return 0;
        }
    }
    return 1;
}

static int rocm_xdev_wait_destination_before_write(int src_tier,
                                                    int dst_tier) {
    if (!rocm_tier_valid(src_tier) || !rocm_tier_valid(dst_tier) ||
        !rocm_set_physical(g_gpu[dst_tier].device_id)) return 0;
    if (!rocm_hip_ok(hipEventRecord(g_default_ready[dst_tier], 0),
                     "xdev destination ready record")) return 0;
    if (g_gpu[dst_tier].stream && g_gpu[dst_tier].boundary_event &&
        !rocm_hip_ok(hipEventRecord(
                            (hipEvent_t)g_gpu[dst_tier].boundary_event,
                            (hipStream_t)g_gpu[dst_tier].stream),
                     "xdev destination core ready record")) {
        return 0;
    }
    if (!rocm_set_physical(g_gpu[src_tier].device_id) ||
        !rocm_hip_ok(hipStreamWaitEvent(g_xdev_stream[src_tier],
                                       g_default_ready[dst_tier], 0),
                     "xdev wait destination default")) {
        return 0;
    }
    if (g_gpu[dst_tier].stream && g_gpu[dst_tier].boundary_event &&
        !rocm_hip_ok(hipStreamWaitEvent(
                            g_xdev_stream[src_tier],
                            (hipEvent_t)g_gpu[dst_tier].boundary_event, 0),
                     "xdev wait destination core")) {
        return 0;
    }
    return 1;
}

static int rocm_xdev_publish(int src_tier, int dst_tier) {
    if (!rocm_set_physical(g_gpu[src_tier].device_id) ||
        !rocm_hip_ok(hipEventRecord(g_xdev_done[src_tier],
                                    g_xdev_stream[src_tier]),
                     "xdev completion record") ||
        !rocm_set_physical(g_gpu[dst_tier].device_id) ||
        !rocm_hip_ok(hipStreamWaitEvent(0, g_xdev_done[src_tier], 0),
                     "xdev destination default wait")) {
        return 0;
    }
    if (g_gpu[dst_tier].stream &&
        !rocm_hip_ok(hipStreamWaitEvent((hipStream_t)g_gpu[dst_tier].stream,
                                       g_xdev_done[src_tier], 0),
                     "xdev destination core wait")) {
        return 0;
    }
    if (g_sync_xdev &&
        !rocm_hip_ok(hipStreamSynchronize(g_xdev_stream[src_tier]),
                     "xdev debug sync")) {
        return 0;
    }
    return 1;
}

static int rocm_xdev_ensure_bounce(int src_tier, int dst_tier,
                                   uint64_t bytes) {
    if (bytes > (uint64_t)SIZE_MAX) return 0;
    if (g_xdev_bounce_bytes[src_tier][dst_tier] >= bytes) return 1;
    if (g_xdev_bounce[src_tier][dst_tier]) {
        if (!rocm_hip_ok(hipHostFree(g_xdev_bounce[src_tier][dst_tier]),
                         "resize xdev host bounce")) {
            /* Keep the old pointer and size: it remains the live owner. */
            return 0;
        }
        g_xdev_bounce[src_tier][dst_tier] = NULL;
        g_xdev_bounce_bytes[src_tier][dst_tier] = 0;
    }
    void *replacement = NULL;
    if (!rocm_hip_ok(hipHostMalloc(&replacement, (size_t)bytes,
                                   hipHostMallocDefault),
                     "xdev pinned bounce allocation")) {
        return 0;
    }
    g_xdev_bounce[src_tier][dst_tier] = replacement;
    g_xdev_bounce_bytes[src_tier][dst_tier] = (size_t)bytes;
    return 1;
}

static int rocm_xdev_copy_unscoped(ds4_gpu_tensor *dst,
                                   const ds4_gpu_tensor *src,
                                   uint64_t bytes,
                                   int order_destination) {
    if (!dst || !src || bytes > dst->bytes || bytes > src->bytes ||
        bytes > (uint64_t)SIZE_MAX) return 0;
    if (bytes == 0) return 1;
    const int src_tier = rocm_tensor_tier(src);
    const int dst_tier = rocm_tensor_tier(dst);
    if (!rocm_tier_valid(src_tier) || !rocm_tier_valid(dst_tier) ||
        !rocm_xdev_bridge_producer(src_tier)) return 0;
    if (order_destination &&
        !rocm_xdev_wait_destination_before_write(src_tier, dst_tier)) {
        return 0;
    }

    if (src_tier == dst_tier) {
        if (!rocm_set_physical(g_gpu[src_tier].device_id) ||
            !rocm_hip_ok(hipMemcpyAsync(dst->ptr, src->ptr, (size_t)bytes,
                                       hipMemcpyDeviceToDevice,
                                       g_xdev_stream[src_tier]),
                         "same-device async copy")) {
            return 0;
        }
        return rocm_xdev_publish(src_tier, dst_tier);
    }

    if (!g_force_host_bounce && g_gpu_peer_ok[src_tier][dst_tier]) {
        if (!rocm_set_physical(g_gpu[src_tier].device_id) ||
            !rocm_hip_ok(hipMemcpyPeerAsync(
                                dst->ptr, g_gpu[dst_tier].device_id,
                                src->ptr, g_gpu[src_tier].device_id,
                                (size_t)bytes, g_xdev_stream[src_tier]),
                         "peer async copy")) {
            return 0;
        }
        return rocm_xdev_publish(src_tier, dst_tier);
    }

    if (!rocm_xdev_ensure_bounce(src_tier, dst_tier, bytes) ||
        !rocm_set_physical(g_gpu[src_tier].device_id) ||
        !rocm_hip_ok(hipMemcpyAsync(g_xdev_bounce[src_tier][dst_tier],
                                    src->ptr, (size_t)bytes,
                                    hipMemcpyDeviceToHost,
                                    g_xdev_stream[src_tier]),
                     "bounce device-to-host") ||
        !rocm_hip_ok(hipStreamSynchronize(g_xdev_stream[src_tier]),
                     "bounce source sync") ||
        !rocm_set_physical(g_gpu[dst_tier].device_id) ||
        !rocm_hip_ok(hipMemcpyAsync(dst->ptr,
                                    g_xdev_bounce[src_tier][dst_tier],
                                    (size_t)bytes, hipMemcpyHostToDevice,
                                    g_xdev_stream[dst_tier]),
                     "bounce host-to-device") ||
        !rocm_hip_ok(hipStreamSynchronize(g_xdev_stream[dst_tier]),
                     "bounce destination sync")) {
        return 0;
    }
    /* Publish completion from the source stream for the common event
     * protocol; the bounce destination is already synchronized here. */
    return rocm_xdev_publish(src_tier, dst_tier);
}

static int rocm_xdev_copy_impl(ds4_gpu_tensor *dst,
                               const ds4_gpu_tensor *src,
                               uint64_t bytes,
                               int order_destination) {
    rocm_physical_device_guard guard;
    if (!rocm_physical_device_guard_begin(
                &guard, "get active device before xdev copy")) {
        return 0;
    }
    const int ok = rocm_xdev_copy_unscoped(
            dst, src, bytes, order_destination);
    return rocm_physical_device_guard_finish(
            &guard, ok, "restore device after xdev copy");
}

extern "C" int ds4_gpu_tensor_copy_xdev(ds4_gpu_tensor *dst,
                                         const ds4_gpu_tensor *src,
                                         uint64_t bytes) {
    return rocm_xdev_copy_impl(dst, src, bytes, 0);
}

extern "C" int ds4_gpu_tensor_copy_xdev_default(ds4_gpu_tensor *dst,
                                                 const ds4_gpu_tensor *src,
                                                 uint64_t bytes) {
    return rocm_xdev_copy_impl(dst, src, bytes, 0);
}

extern "C" int ds4_gpu_tensor_copy_xdev_ordered(ds4_gpu_tensor *dst,
                                                 const ds4_gpu_tensor *src,
                                                 uint64_t bytes) {
    return rocm_xdev_copy_impl(dst, src, bytes, 1);
}

static int rocm_xdev_copy3_unscoped(
        ds4_gpu_tensor *dst0, const ds4_gpu_tensor *src0, uint64_t bytes0,
        ds4_gpu_tensor *dst1, const ds4_gpu_tensor *src1, uint64_t bytes1,
        ds4_gpu_tensor *dst2, const ds4_gpu_tensor *src2, uint64_t bytes2,
        int order_destination) {
    ds4_gpu_tensor *dst[3] = {dst0, dst1, dst2};
    const ds4_gpu_tensor *src[3] = {src0, src1, src2};
    const uint64_t bytes[3] = {bytes0, bytes1, bytes2};
    int first = -1;
    for (int i = 0; i < 3; i++) {
        if (bytes[i] == 0) continue;
        if (!dst[i] || !src[i] || bytes[i] > dst[i]->bytes ||
            bytes[i] > src[i]->bytes || bytes[i] > (uint64_t)SIZE_MAX) {
            return 0;
        }
        if (first < 0) first = i;
    }
    if (first < 0) return 1;
    const int src_tier = rocm_tensor_tier(src[first]);
    const int dst_tier = rocm_tensor_tier(dst[first]);
    for (int i = first + 1; i < 3; i++) {
        if (bytes[i] == 0) continue;
        if (rocm_tensor_tier(src[i]) != src_tier ||
            rocm_tensor_tier(dst[i]) != dst_tier) {
            for (int j = 0; j < 3; j++) {
                if (bytes[j] &&
                    !rocm_xdev_copy_impl(dst[j], src[j], bytes[j],
                                         order_destination)) {
                    return 0;
                }
            }
            return 1;
        }
    }
    if (!rocm_tier_valid(src_tier) || !rocm_tier_valid(dst_tier) ||
        !rocm_xdev_bridge_producer(src_tier)) return 0;
    if (order_destination && src_tier != dst_tier &&
        !rocm_xdev_wait_destination_before_write(src_tier, dst_tier)) {
        return 0;
    }

    const int peer = src_tier != dst_tier && !g_force_host_bounce &&
                     g_gpu_peer_ok[src_tier][dst_tier];
    if (src_tier != dst_tier && !peer) {
        for (int i = 0; i < 3; i++) {
            if (bytes[i] &&
                !rocm_xdev_copy_impl(dst[i], src[i], bytes[i],
                                     order_destination)) return 0;
        }
        return 1;
    }
    if (!rocm_set_physical(g_gpu[src_tier].device_id)) return 0;
    for (int i = 0; i < 3; i++) {
        if (bytes[i] == 0) continue;
        hipError_t err = peer
            ? hipMemcpyPeerAsync(dst[i]->ptr, g_gpu[dst_tier].device_id,
                                 src[i]->ptr, g_gpu[src_tier].device_id,
                                 (size_t)bytes[i], g_xdev_stream[src_tier])
            : hipMemcpyAsync(dst[i]->ptr, src[i]->ptr, (size_t)bytes[i],
                             hipMemcpyDeviceToDevice,
                             g_xdev_stream[src_tier]);
        if (!rocm_hip_ok(err, "grouped xdev copy")) return 0;
    }
    return rocm_xdev_publish(src_tier, dst_tier);
}

static int rocm_xdev_copy3_impl(
        ds4_gpu_tensor *dst0, const ds4_gpu_tensor *src0, uint64_t bytes0,
        ds4_gpu_tensor *dst1, const ds4_gpu_tensor *src1, uint64_t bytes1,
        ds4_gpu_tensor *dst2, const ds4_gpu_tensor *src2, uint64_t bytes2,
        int order_destination) {
    rocm_physical_device_guard guard;
    if (!rocm_physical_device_guard_begin(
                &guard, "get active device before grouped xdev copy")) {
        return 0;
    }
    const int ok = rocm_xdev_copy3_unscoped(
            dst0, src0, bytes0, dst1, src1, bytes1,
            dst2, src2, bytes2, order_destination);
    return rocm_physical_device_guard_finish(
            &guard, ok, "restore device after grouped xdev copy");
}

extern "C" int ds4_gpu_tensor_copy_xdev3(
        ds4_gpu_tensor *dst0, const ds4_gpu_tensor *src0, uint64_t bytes0,
        ds4_gpu_tensor *dst1, const ds4_gpu_tensor *src1, uint64_t bytes1,
        ds4_gpu_tensor *dst2, const ds4_gpu_tensor *src2, uint64_t bytes2) {
    return rocm_xdev_copy3_impl(dst0, src0, bytes0, dst1, src1, bytes1,
                                dst2, src2, bytes2, 0);
}

extern "C" int ds4_gpu_tensor_copy_xdev3_default_dst(
        ds4_gpu_tensor *dst0, const ds4_gpu_tensor *src0, uint64_t bytes0,
        ds4_gpu_tensor *dst1, const ds4_gpu_tensor *src1, uint64_t bytes1,
        ds4_gpu_tensor *dst2, const ds4_gpu_tensor *src2, uint64_t bytes2) {
    return rocm_xdev_copy3_impl(dst0, src0, bytes0, dst1, src1, bytes1,
                                dst2, src2, bytes2, 1);
}

static int rocm_xdev_wait_unscoped(const ds4_gpu_tensor *src, int dst_tier) {
    if (!src || !rocm_tier_valid(dst_tier)) return 0;
    const int src_tier = rocm_tensor_tier(src);
    if (!rocm_tier_valid(src_tier) || src_tier == dst_tier) return 1;
    if (!rocm_xdev_bridge_producer(src_tier)) return 0;
    return rocm_xdev_publish(src_tier, dst_tier);
}

extern "C" int ds4_gpu_tensor_wait_xdev(const ds4_gpu_tensor *src,
                                         int dst_tier) {
    rocm_physical_device_guard guard;
    if (!rocm_physical_device_guard_begin(
                &guard, "get active device before xdev wait")) {
        return 0;
    }
    const int ok = rocm_xdev_wait_unscoped(src, dst_tier);
    return rocm_physical_device_guard_finish(
            &guard, ok, "restore device after xdev wait");
}

extern "C" int ds4_gpu_tensor_wait_xdev_default(const ds4_gpu_tensor *src,
                                                 int dst_tier) {
    return ds4_gpu_tensor_wait_xdev(src, dst_tier);
}

extern "C" uint64_t ds4_gpu_tier_free_vram(int tier) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (!rocm_tier_valid(tier)) return 0;
    rocm_physical_device_guard guard;
    if (!rocm_physical_device_guard_begin(
                &guard, "get active device before free-VRAM query")) {
        return 0;
    }
    const int query_ok = rocm_set_physical(g_gpu[tier].device_id) &&
        rocm_hip_ok(hipMemGetInfo(&free_bytes, &total_bytes),
                    "query free VRAM");
    return rocm_physical_device_guard_finish(
            &guard, query_ok, "restore device after free-VRAM query")
        ? (uint64_t)free_bytes : 0;
}

extern "C" int ds4_gpu_args_probe_auto_cuda(
        const int *device_filter, int filter_len, ds4_gpu_config *out,
        size_t safety_margin_bytes, char *errbuf, size_t errbuflen) {
    if (!out) {
        if (errbuf && errbuflen) snprintf(errbuf, errbuflen, "internal: NULL out");
        return 1;
    }
    int visible = 0;
    hipError_t rc = hipGetDeviceCount(&visible);
    if (rc != hipSuccess || visible <= 0) {
        if (errbuf && errbuflen) {
            snprintf(errbuf, errbuflen, "hipGetDeviceCount failed: %s",
                     rc == hipSuccess ? "no devices" : hipGetErrorString(rc));
        }
        return 1;
    }
    memset(out, 0, sizeof(*out));
    out->safety_margin_bytes = safety_margin_bytes;
    const int requested = device_filter && filter_len > 0;
    if (filter_len < 0 || filter_len > DS4_MAX_GPUS) {
        if (errbuf && errbuflen) {
            snprintf(errbuf, errbuflen, "ROCm device filter has %d entries "
                     "(max %d)", filter_len, DS4_MAX_GPUS);
        }
        return 1;
    }
    const int candidates = requested ? filter_len : visible;
    int previous = -1;
    (void)hipGetDevice(&previous);
    for (int i = 0; i < candidates; i++) {
        const int device = requested ? device_filter[i] : i;
        if (device < 0 || device >= visible) {
            if (errbuf && errbuflen) {
                snprintf(errbuf, errbuflen,
                         "ROCm device %d is not in visible range 0..%d",
                         device, visible - 1);
            }
            if (previous >= 0) (void)hipSetDevice(previous);
            return 1;
        }
        for (int j = 0; j < out->n_gpus; j++) {
            if (out->device_indices[j] == device) {
                if (errbuf && errbuflen) {
                    snprintf(errbuf, errbuflen,
                             "ROCm device %d appears twice in the filter",
                             device);
                }
                if (previous >= 0) (void)hipSetDevice(previous);
                return 1;
            }
        }
        hipDeviceProp_t prop;
        memset(&prop, 0, sizeof(prop));
        rc = hipGetDeviceProperties(&prop, device);
        const int compatible = rc == hipSuccess &&
                               rocm_arch_matches(prop.gcnArchName) &&
                               prop.warpSize == 32;
        if (!compatible) {
            if (requested) {
                if (errbuf && errbuflen) {
                    snprintf(errbuf, errbuflen,
                             "ROCm device %d targets %s, but this binary "
                             "targets %s wave32",
                             device,
                             prop.gcnArchName[0] ? prop.gcnArchName :
                                                   "unknown",
                             DS4_ROCM_ARCH_NAME);
                }
                if (previous >= 0) (void)hipSetDevice(previous);
                return 1;
            }
            (void)hipGetLastError();
            continue;
        }
        if (out->n_gpus == DS4_MAX_GPUS) break;
        rc = hipSetDevice(device);
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (rc == hipSuccess) rc = hipMemGetInfo(&free_bytes, &total_bytes);
        if (rc != hipSuccess) {
            if (errbuf && errbuflen) {
                snprintf(errbuf, errbuflen,
                         "ROCm memory probe failed on device %d: %s",
                         device, hipGetErrorString(rc));
            }
            if (previous >= 0) (void)hipSetDevice(previous);
            return 1;
        }
        const size_t reserve_floor =
            (size_t)2ull * 1024ull * 1024ull * 1024ull;
        const size_t reserve_pct = free_bytes / 20u;
        const size_t reserve = reserve_floor > reserve_pct
            ? reserve_floor : reserve_pct;
        const int slot = out->n_gpus++;
        out->device_indices[slot] = device;
        out->vram_bytes[slot] = free_bytes > reserve
            ? free_bytes - reserve : 0;
    }
    if (previous >= 0) (void)hipSetDevice(previous);
    if (out->n_gpus == 0) {
        if (errbuf && errbuflen) {
            snprintf(errbuf, errbuflen,
                     "no visible ROCm device matches %s wave32",
                     DS4_ROCM_ARCH_NAME);
        }
        return 1;
    }
    return 0;
}

__global__ static void rocm_xdev_add_kernel(float *out, const float *a,
                                             const float *b, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" int ds4_gpu_add_xdev_tensor(ds4_gpu_tensor *out,
                                        const ds4_gpu_tensor *local,
                                        const ds4_gpu_tensor *remote,
                                        ds4_gpu_tensor *remote_tmp,
                                        uint32_t n) {
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!out || !local || !remote || out->bytes < bytes ||
        local->bytes < bytes || remote->bytes < bytes) return 0;
    if (n == 0) return 1;
    const int out_tier = rocm_tensor_tier(out);
    if (!rocm_tier_valid(out_tier) ||
        rocm_tensor_tier(local) != out_tier ||
        !rocm_transport_ensure_tier(out_tier)) return 0;

    const ds4_gpu_tensor *rhs = remote;
    if (rocm_tensor_tier(remote) != out_tier) {
        if (!remote_tmp || remote_tmp->bytes < bytes ||
            rocm_tensor_tier(remote_tmp) != out_tier ||
            !ds4_gpu_tensor_copy_xdev(remote_tmp, remote, bytes)) {
            return 0;
        }
        rhs = remote_tmp;
    }
    if (ds4_gpu_set_current_device(out_tier) != 0) return 0;
    hipStream_t stream = g_gpu[out_tier].stream
        ? (hipStream_t)g_gpu[out_tier].stream : (hipStream_t)0;
    /* `local` is commonly produced by a routed-MoE kernel on the default
     * stream, while the reduction below runs on the tier's core stream.
     * The remote copy publishes its completion to both streams, but that
     * does not order the independent local producer.  Bridge the default
     * stream explicitly before reading `local`; without this wait a large
     * prefill can add a stale/partially-written owner vector. */
    if (stream != (hipStream_t)0 &&
        (!rocm_hip_ok(hipEventRecord(g_default_ready[out_tier], 0),
                      "xdev add local producer record") ||
         !rocm_hip_ok(hipStreamWaitEvent(stream,
                                        g_default_ready[out_tier], 0),
                      "xdev add wait local producer"))) {
        return 0;
    }
    hipLaunchKernelGGL(rocm_xdev_add_kernel,
                       dim3((n + 255u) / 256u), dim3(256), 0, stream,
                       (float *)out->ptr, (const float *)local->ptr,
                       (const float *)rhs->ptr, n);
    if (!rocm_hip_ok(hipGetLastError(), "xdev add launch") ||
        !rocm_hip_ok(hipEventRecord(g_xdev_done[out_tier], stream),
                     "xdev add completion record") ||
        !rocm_hip_ok(hipStreamWaitEvent(0, g_xdev_done[out_tier], 0),
                     "xdev add default wait") ||
        !rocm_hip_ok(hipStreamWaitEvent(g_xdev_stream[out_tier],
                                       g_xdev_done[out_tier], 0),
                     "xdev add transport wait")) {
        return 0;
    }
    if (g_sync_xdev &&
        !rocm_hip_ok(hipStreamSynchronize(stream), "xdev add debug sync")) {
        return 0;
    }
    return 1;
}

extern "C" int ds4_gpu_register_model_map_no_copy(const void *model_map,
                                                    uint64_t model_size) {
    if (!model_map || model_size == 0) return 0;
    if (g_cache_model_map != model_map || g_cache_model_size != model_size) {
        if (!rocm_cache_release()) return 0;
    }
    g_cache_model_map = model_map;
    g_cache_model_size = model_size;
    return 1;
}

extern "C" int ds4_gpu_register_support_map(const void *map, uint64_t size,
                                             uint64_t bias) {
    if (!map || size == 0 || bias == 0) return 0;
    g_support_model_map = map;
    g_support_model_size = size;
    g_support_offset_bias = bias;
    return 1;
}

static int rocm_cache_range_compare(const void *lhs, const void *rhs) {
    const rocm_cache_range *a = (const rocm_cache_range *)lhs;
    const rocm_cache_range *b = (const rocm_cache_range *)rhs;
    if (a->source_offset < b->source_offset) return -1;
    if (a->source_offset > b->source_offset) return 1;
    if (a->device_id != b->device_id) {
        return (a->device_id > b->device_id) -
               (a->device_id < b->device_id);
    }
    return (a->slab_id > b->slab_id) - (a->slab_id < b->slab_id);
}

static void rocm_cache_sort(void) {
    qsort(g_cache_ranges, g_cache_range_count, sizeof(*g_cache_ranges),
          rocm_cache_range_compare);
}

static int rocm_cache_reserve_ranges(size_t needed) {
    if (needed <= g_cache_range_capacity) return 1;
    size_t capacity = g_cache_range_capacity ? g_cache_range_capacity : 64u;
    while (capacity < needed) {
        if (capacity > SIZE_MAX / 2u) return 0;
        capacity *= 2u;
    }
    if (capacity > SIZE_MAX / sizeof(*g_cache_ranges)) return 0;
    void *grown = realloc(g_cache_ranges,
                          capacity * sizeof(*g_cache_ranges));
    if (!grown) return 0;
    g_cache_ranges = (rocm_cache_range *)grown;
    g_cache_range_capacity = capacity;
    return 1;
}

static int rocm_cache_reserve_slabs(size_t needed) {
    if (needed <= g_cache_slab_capacity) return 1;
    size_t capacity = g_cache_slab_capacity ? g_cache_slab_capacity : 8u;
    while (capacity < needed) {
        if (capacity > SIZE_MAX / 2u) return 0;
        capacity *= 2u;
    }
    if (capacity > SIZE_MAX / sizeof(*g_cache_slabs)) return 0;
    void *grown = realloc(g_cache_slabs,
                          capacity * sizeof(*g_cache_slabs));
    if (!grown) return 0;
    g_cache_slabs = (rocm_cache_slab *)grown;
    g_cache_slab_capacity = capacity;
    return 1;
}

/* Roll back a slab that has not yet been exposed through resolver ranges.
 * If HIP cannot prove the upload idle and free the allocation, publish the
 * bare slab owner (without incomplete ranges) so checked backend cleanup can
 * retry it.  Capacity and accounting are reserved before hipMalloc. */
static void rocm_cache_rollback_unpublished_slab(int allocation_device,
                                                 int allocation_tier,
                                                 void *slab,
                                                 uint64_t bytes,
                                                 uint64_t slab_id) {
    if (!slab) return;
    const int released = rocm_set_physical(allocation_device) &&
        rocm_hip_ok(hipDeviceSynchronize(),
                    "synchronize failed selective cache upload") &&
        rocm_hip_ok(hipFree(slab),
                    "free failed selective cache upload");
    if (released) return;

    if (g_cache_slab_count >= g_cache_slab_capacity ||
        allocation_tier < 0 || allocation_tier >= g_n_gpus ||
        g_gpu[allocation_tier].device_id != allocation_device ||
        bytes > (uint64_t)SIZE_MAX ||
        (size_t)bytes > SIZE_MAX - g_gpu[allocation_tier].used_bytes) {
        fprintf(stderr,
                "ds4: FATAL: ROCm failed cache slab has no durable owner "
                "record\n");
        abort();
    }
    rocm_cache_slab *owned = &g_cache_slabs[g_cache_slab_count++];
    owned->slab_id = slab_id;
    owned->physical_device = allocation_device;
    owned->base = slab;
    owned->bytes = bytes;
    g_gpu[allocation_tier].used_bytes += (size_t)bytes;
    fprintf(stderr,
            "ds4: ROCm retained unpublished selective cache slab on device "
            "%d for checked cleanup\n",
            allocation_device);
}

static int rocm_cache_install_unscoped(int allocation_device,
                                       int entry_device,
                                       const char *host_base,
                                       uint64_t host_size,
                                       uint64_t key_bias,
                                       const ds4_tensor_range *ranges,
                                       int n_ranges,
                                       int filter_target) {
    if (!host_base || host_size == 0) return 3;
    const int allocation_tier = rocm_physical_to_tier(allocation_device);
    const int entry_tier = rocm_physical_to_tier(entry_device);
    if (allocation_tier < 0 || entry_tier < 0 ||
        !rocm_transport_ensure_tier(allocation_tier)) return 4;
    if (allocation_tier != entry_tier &&
        !g_gpu_peer_ok[entry_tier][allocation_tier]) {
        fprintf(stderr,
                "ds4: ROCm cache on physical device %d is not peer-readable "
                "from executor device %d\n",
                allocation_device, entry_device);
        return 11;
    }

    uint64_t want = 0;
    size_t selected_count = 0;
    for (int i = 0; i < n_ranges; i++) {
        if (filter_target && ranges[i].target_device != allocation_device) {
            continue;
        }
        const uint64_t offset = ranges[i].source_offset;
        const uint64_t bytes = ranges[i].bytes;
        if (bytes == 0) continue;
        if (offset > host_size || bytes > host_size - offset) return 8;
        if (key_bias > UINT64_MAX - offset) return 9;
        if (want > UINT64_MAX - 255u) return 10;
        want = (want + 255u) & ~UINT64_C(255);
        if (want > UINT64_MAX - bytes) return 10;
        want += bytes;
        selected_count++;
    }
    if (want == 0) return 0;
    if (want > (uint64_t)SIZE_MAX ||
        (size_t)want > SIZE_MAX - g_gpu[allocation_tier].used_bytes) {
        return 10;
    }
    if (selected_count > SIZE_MAX - g_cache_range_count ||
        !rocm_cache_reserve_ranges(g_cache_range_count + selected_count) ||
        g_cache_slab_count == SIZE_MAX ||
        !rocm_cache_reserve_slabs(g_cache_slab_count + 1u)) {
        return 6;
    }
    rocm_cache_range *pending = (rocm_cache_range *)calloc(
            selected_count, sizeof(*pending));
    if (!pending) return 6;

    if (!rocm_set_physical(allocation_device)) {
        free(pending);
        return 4;
    }
    void *slab = NULL;
    if (!rocm_hip_ok(hipMalloc(&slab, (size_t)want),
                     "selective cache allocation")) {
        free(pending);
        return 5;
    }
    const uint64_t slab_id = g_cache_next_slab_id++;
    if (slab_id == 0 || g_cache_next_slab_id == 0) {
        fprintf(stderr, "ds4: FATAL: ROCm cache slab id space exhausted\n");
        abort();
    }

    uint64_t write_offset = 0;
    size_t pending_count = 0;
    for (int i = 0; i < n_ranges; i++) {
        if (filter_target && ranges[i].target_device != allocation_device) {
            continue;
        }
        if (ranges[i].bytes == 0) continue;
        write_offset = (write_offset + 255u) & ~UINT64_C(255);
        char *device_ptr = (char *)slab + write_offset;
        if (!rocm_hip_ok(hipMemcpyAsync(
                                   device_ptr,
                                   host_base + ranges[i].source_offset,
                                   (size_t)ranges[i].bytes,
                                   hipMemcpyHostToDevice,
                                   g_xdev_stream[allocation_tier]),
                         "selective cache upload")) {
            rocm_cache_rollback_unpublished_slab(
                    allocation_device, allocation_tier, slab, want, slab_id);
            free(pending);
            return 7;
        }
        rocm_cache_range *entry = &pending[pending_count++];
        entry->source_offset = ranges[i].source_offset + key_bias;
        entry->bytes = ranges[i].bytes;
        entry->slab_id = slab_id;
        entry->device_id = entry_device;
        entry->device_ptr = device_ptr;
        write_offset += ranges[i].bytes;
    }
    if (!rocm_hip_ok(hipStreamSynchronize(g_xdev_stream[allocation_tier]),
                     "selective cache upload sync")) {
        rocm_cache_rollback_unpublished_slab(
                allocation_device, allocation_tier, slab, want, slab_id);
        free(pending);
        return 7;
    }
    rocm_cache_slab *owned = &g_cache_slabs[g_cache_slab_count++];
    owned->slab_id = slab_id;
    owned->physical_device = allocation_device;
    owned->base = slab;
    owned->bytes = want;
    memcpy(g_cache_ranges + g_cache_range_count, pending,
           pending_count * sizeof(*pending));
    g_cache_range_count += pending_count;
    free(pending);
    rocm_cache_sort();
    g_gpu[allocation_tier].used_bytes += (size_t)want;
    return 0;
}

static int rocm_cache_install(int allocation_device,
                              int entry_device,
                              const char *host_base,
                              uint64_t host_size,
                              uint64_t key_bias,
                              const ds4_tensor_range *ranges,
                              int n_ranges,
                              int filter_target) {
    enum { ROCM_CACHE_DEVICE_RESTORE_ERROR = 12 };
    rocm_physical_device_guard guard;
    if (!rocm_physical_device_guard_begin(
                &guard, "get active device before selective cache install")) {
        return ROCM_CACHE_DEVICE_RESTORE_ERROR;
    }
    const int result = rocm_cache_install_unscoped(
            allocation_device, entry_device, host_base, host_size, key_bias,
            ranges, n_ranges, filter_target);
    if (!rocm_physical_device_guard_restore(
                &guard, "restore device after selective cache install")) {
        return ROCM_CACHE_DEVICE_RESTORE_ERROR;
    }
    return result;
}

extern "C" int ds4_gpu_device_cache_tensors(
        int device_id, const ds4_tensor_range *ranges, int n_ranges) {
    if (rocm_physical_to_tier(device_id) < 0) return 1;
    if (n_ranges < 0 || (!ranges && n_ranges > 0)) return 2;
    if (n_ranges == 0) return 0;
    return rocm_cache_install(device_id, device_id,
                              (const char *)g_cache_model_map,
                              g_cache_model_size, 0,
                              ranges, n_ranges, 1);
}

extern "C" int ds4_gpu_device_cache_support_tensors(
        int device_id, int entry_device_id,
        const ds4_tensor_range *ranges, int n_ranges, int from_main_map) {
    if (rocm_physical_to_tier(device_id) < 0 ||
        rocm_physical_to_tier(entry_device_id) < 0) return 1;
    if (!ranges || n_ranges <= 0) return 2;
    if (from_main_map) {
        return rocm_cache_install(device_id, entry_device_id,
                                  (const char *)g_cache_model_map,
                                  g_cache_model_size, 0,
                                  ranges, n_ranges, 0);
    }
    if (g_support_offset_bias == 0) return 3;
    return rocm_cache_install(device_id, entry_device_id,
                              (const char *)g_support_model_map,
                              g_support_model_size, g_support_offset_bias,
                              ranges, n_ranges, 0);
}

static const rocm_cache_range *rocm_cache_find(uint64_t source_offset,
                                               uint64_t bytes,
                                               int expected_device,
                                               int strict) {
    if (g_cache_range_count == 0) return NULL;
    size_t lo = 0;
    size_t hi = g_cache_range_count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        if (source_offset < g_cache_ranges[mid].source_offset) hi = mid;
        else lo = mid + 1u;
    }
    const rocm_cache_range *any = NULL;
    while (lo != 0) {
        const rocm_cache_range *entry = &g_cache_ranges[--lo];
        if (source_offset < entry->source_offset) continue;
        const uint64_t into = source_offset - entry->source_offset;
        if (into > entry->bytes || bytes > entry->bytes - into) continue;
        if (entry->device_id == expected_device) return entry;
        if (!strict && !any) any = entry;
    }
    return any;
}

extern "C" int ds4_gpu_lookup_cache_strict(uint64_t source_offset,
                                            uint64_t bytes,
                                            int expected_device,
                                            void **out_device_ptr) {
    const rocm_cache_range *entry = rocm_cache_find(
            source_offset, bytes, expected_device, 1);
    if (!entry) return 0;
    if (out_device_ptr) {
        *out_device_ptr = (char *)entry->device_ptr +
                          (source_offset - entry->source_offset);
    }
    return 1;
}

extern "C" int ds4_gpu_lookup_model_cache_strict(
        const void *model_map, uint64_t source_offset, uint64_t bytes,
        int expected_device, void **out_device_ptr) {
    uint64_t cache_offset = source_offset;
    if (model_map == g_support_model_map) {
        if (!model_map || source_offset > g_support_model_size ||
            bytes > g_support_model_size - source_offset ||
            source_offset > UINT64_MAX - g_support_offset_bias) {
            return 0;
        }
        cache_offset = g_support_offset_bias + source_offset;
    } else if (model_map != g_cache_model_map) {
        /* Never resolve a raw offset from an unregistered mmap.  Offsets are
         * not globally unique until the registered-map normalization above
         * has selected the main or support key space. */
        return 0;
    } else if (source_offset > g_cache_model_size ||
               bytes > g_cache_model_size - source_offset) {
        return 0;
    }
    return ds4_gpu_lookup_cache_strict(cache_offset, bytes, expected_device,
                                        out_device_ptr);
}

extern "C" int ds4_gpu_lookup_cache(uint64_t source_offset, uint64_t bytes,
                                    int *out_device_id,
                                    void **out_device_ptr) {
    int active = -1;
    (void)hipGetDevice(&active);
    const rocm_cache_range *entry = rocm_cache_find(
            source_offset, bytes, active, 0);
    if (!entry) return 0;
    if (out_device_id) *out_device_id = entry->device_id;
    if (out_device_ptr) {
        *out_device_ptr = (char *)entry->device_ptr +
                          (source_offset - entry->source_offset);
    }
    return 1;
}

extern "C" int ds4_gpu_lookup_cache_device(uint64_t source_offset,
                                            uint64_t bytes) {
    int device = -1;
    return ds4_gpu_lookup_cache(source_offset, bytes, &device, NULL)
        ? device : -1;
}

extern "C" void ds4_gpu_enable_q8_dequant_gemm(void) {
}

static int g_rocm_q8_cache_suppressed = 0;

extern "C" int ds4_gpu_q8_cache_suppressed(void) {
    return g_rocm_q8_cache_suppressed;
}

extern "C" void ds4_gpu_set_q8_cache_suppressed(int suppressed) {
    g_rocm_q8_cache_suppressed = suppressed != 0;
}

extern "C" int ds4_gpu_set_decode_fast_attention(int enabled) {
    (void)enabled;
    return 0;
}

extern "C" int ds4_gpu_set_decode_score_vec4(int enabled) {
    (void)enabled;
    return 0;
}

extern "C" int ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint32_t n_rows) {
    return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size,
                                      weight_offset, in_dim, out_dim, x,
                                      n_rows);
}

extern "C" int ds4_gpu_matmul_q8_0_pair_decode_rows_exact_tensor(
        ds4_gpu_tensor *out0, ds4_gpu_tensor *out1, const void *model_map,
        uint64_t model_size, uint64_t weight0_offset,
        uint64_t weight1_offset, uint64_t in_dim, uint64_t out0_dim,
        uint64_t out1_dim, const ds4_gpu_tensor *x, uint32_t n_rows) {
    return ds4_gpu_matmul_q8_0_pair_tensor(
            out0, out1, model_map, model_size, weight0_offset, weight1_offset,
            in_dim, out0_dim, out1_dim, x, n_rows);
}

extern "C" int ds4_gpu_matmul_f16_router_rows_exact_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, const ds4_gpu_tensor *x, uint32_t n_rows) {
    return ds4_gpu_matmul_f16_tensor(out, model_map, model_size, weight_offset,
                                     4096u, 256u, x, n_rows);
}

extern "C" int ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(
        ds4_gpu_tensor *q_out, const ds4_gpu_tensor *q,
        const void *model_map, uint64_t model_size,
        uint64_t q_weight_offset, uint32_t q_n,
        ds4_gpu_tensor *kv_out, const ds4_gpu_tensor *kv,
        uint64_t kv_weight_offset, uint32_t kv_n, uint32_t rows,
        uint32_t kv_n_head, uint32_t kv_head_dim, uint32_t n_rot,
        uint32_t pos0, uint32_t n_ctx_orig, bool inverse,
        float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow, float eps) {
    return ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(
                   q_out, q, model_map, model_size, q_weight_offset, q_n,
                   kv_out, kv, kv_weight_offset, kv_n, rows, eps) != 0 &&
           ds4_gpu_rope_tail_tensor(
                   kv_out, rows, kv_n_head, kv_head_dim, n_rot, pos0,
                   n_ctx_orig, inverse, freq_base, freq_scale, ext_factor,
                   attn_factor, beta_fast, beta_slow) != 0;
}

extern "C" int ds4_gpu_embed_token_quant_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t weight_type, uint32_t n_vocab,
        uint32_t token, uint32_t n_embd) {
    if (weight_type != 8u) return 0;
    return ds4_gpu_embed_token_q8_0_tensor(out, model_map, model_size,
                                           weight_offset, n_vocab, token,
                                           n_embd);
}

extern "C" int ds4_gpu_embed_tokens_quant_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_vocab, uint32_t n_tokens,
        uint32_t n_embd) {
    if (weight_type != 8u) return 0;
    return ds4_gpu_embed_tokens_q8_0_tensor(out, tokens, model_map, model_size,
                                            weight_offset, n_vocab, n_tokens,
                                            n_embd);
}

extern "C" int ds4_gpu_matmul_quant_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t weight_type, uint64_t in_dim,
        uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (weight_type == 8u) {
        return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size,
                                          weight_offset, in_dim, out_dim, x,
                                          n_tok);
    }
    if (weight_type == 1u) {
        return ds4_gpu_matmul_f16_tensor(out, model_map, model_size,
                                         weight_offset, in_dim, out_dim, x,
                                         n_tok);
    }
    return 0;
}

extern "C" int ds4_gpu_matmul_quant_decode_mpp_model_view_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t weight_type, uint64_t in_dim,
        uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok) {
    if (weight_type == 8u) {
        return ds4_gpu_matmul_q8_0_decode_mpp_model_view_tensor(
                out, model_map, model_size, weight_offset, in_dim, out_dim,
                x, n_tok);
    }
    return ds4_gpu_matmul_quant_tensor(out, model_map, model_size,
                                       weight_offset, weight_type, in_dim,
                                       out_dim, x, n_tok);
}

extern "C" int ds4_gpu_glm_k_b_project_typed_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *kv_norm,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t n_head) {
    if (weight_type != 8u) return 0;
    return ds4_gpu_glm_k_b_project_tensor(out, kv_norm, model_map, model_size,
                                           weight_offset, n_tokens,
                                           kv_lora_dim, qk_nope, n_head);
}

extern "C" int ds4_gpu_glm_qk_lowrank_typed_tensor(
        ds4_gpu_tensor *qk_low, const ds4_gpu_tensor *q,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_head, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t qk_dim) {
    if (weight_type != 8u) return 0;
    return ds4_gpu_glm_qk_lowrank_q8_0_tensor(
            qk_low, q, model_map, model_size, weight_offset, n_head,
            kv_lora_dim, qk_nope, qk_dim);
}

extern "C" int ds4_gpu_glm_qk_lowrank_typed_batch_tensor(
        ds4_gpu_tensor *qk_low, const ds4_gpu_tensor *q,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_head,
        uint32_t kv_lora_dim, uint32_t qk_nope, uint32_t qk_dim) {
    if (weight_type != 8u) return 0;
    return ds4_gpu_glm_qk_lowrank_q8_0_batch_tensor(
            qk_low, q, model_map, model_size, weight_offset, n_tokens, n_head,
            kv_lora_dim, qk_nope, qk_dim);
}

extern "C" int ds4_gpu_glm_value_project_typed_batch_heads_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *lora,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_head,
        uint32_t kv_lora_dim, uint32_t value_dim) {
    if (weight_type != 8u) return 0;
    return ds4_gpu_glm_value_project_q8_0_batch_heads_tensor(
            heads, lora, model_map, model_size, weight_offset, n_tokens,
            n_head, kv_lora_dim, value_dim);
}

extern "C" int ds4_gpu_glm_attention_indexed_decode_typed_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low, const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache, const void *model_map,
        uint64_t model_size, uint64_t value_weight_offset,
        uint32_t value_weight_type, const ds4_gpu_tensor *selected,
        uint32_t n_selected, uint32_t cache_cap, bool cache_f16,
        uint32_t n_head, uint32_t kv_lora_dim, uint32_t qk_nope,
        uint32_t qk_rope, uint32_t value_dim, uint32_t n_ctx_orig,
        float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow) {
    if (value_weight_type != 8u) return 0;
    return ds4_gpu_glm_attention_indexed_decode_tensor(
            heads, q, qk_low, kv_lora_cache, k_rope_cache, model_map,
            model_size, value_weight_offset, selected, n_selected, cache_cap,
            cache_f16, n_head, kv_lora_dim, qk_nope, qk_rope, value_dim,
            n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor,
            beta_fast, beta_slow);
}

extern "C" int ds4_gpu_glm_attention_indexed_batch_typed_tensor(
        ds4_gpu_tensor *heads, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low, const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache, const void *model_map,
        uint64_t model_size, uint64_t value_weight_offset,
        uint32_t value_weight_type, const ds4_gpu_tensor *selected,
        uint32_t n_tokens, uint32_t n_selected, uint32_t cache_cap,
        bool cache_f16, uint32_t n_head, uint32_t kv_lora_dim,
        uint32_t qk_nope, uint32_t qk_rope, uint32_t value_dim,
        uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast,
        float beta_slow) {
    if (value_weight_type != 8u) return 0;
    return ds4_gpu_glm_attention_indexed_batch_tensor(
            heads, q, qk_low, kv_lora_cache, k_rope_cache, model_map,
            model_size, value_weight_offset, selected, n_tokens, n_selected,
            cache_cap, cache_f16, n_head, kv_lora_dim, qk_nope, qk_rope,
            value_dim, n_ctx_orig, freq_base, freq_scale, ext_factor,
            attn_factor, beta_fast, beta_slow);
}
