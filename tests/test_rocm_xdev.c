/* Live two-device ROCm transport and selective-cache regression test. */

#define _POSIX_C_SOURCE 200809L

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include "ds4_gpu_args.h"

#include <hip/hip_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition, label)                                             \
    do {                                                                    \
        if (!(condition)) {                                                 \
            fprintf(stderr, "FAIL: %s (line %d)\n", label, __LINE__);       \
            return 1;                                                       \
        }                                                                   \
    } while (0)

static int tensor_write_direct(ds4_gpu_tensor *tensor, const void *host,
                               size_t bytes) {
    const int tier = ds4_gpu_tensor_device(tensor);
    return tier >= 0 && tier < g_n_gpus &&
           hipSetDevice(g_gpu[tier].device_id) == hipSuccess &&
           hipMemcpy(tensor->ptr, host, bytes, hipMemcpyHostToDevice) ==
               hipSuccess;
}

static int tensor_read_direct(const ds4_gpu_tensor *tensor, void *host,
                              size_t bytes) {
    const int tier = ds4_gpu_tensor_device(tensor);
    return tier >= 0 && tier < g_n_gpus &&
           hipSetDevice(g_gpu[tier].device_id) == hipSuccess &&
           hipMemcpy(host, tensor->ptr, bytes, hipMemcpyDeviceToHost) ==
               hipSuccess;
}

static int exact_two_required(void) {
    const char *value = getenv("DS4_TEST_REQUIRE_EXACT_TWO");
    return value && strcmp(value, "1") == 0;
}

/* Returns 1 with a usable pair, 0 for an optional-test skip, and -1 when the
 * exact two-card release contract is requested but not satisfied. */
static int compatible_pair(int devices[2]) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) {
        if (exact_two_required()) {
            fprintf(stderr,
                    "FAIL: exact-pair release test could not enumerate HIP devices\n");
            return -1;
        }
        return 0;
    }
    if (exact_two_required() && count != 2) {
        fprintf(stderr,
                "FAIL: DS4_TEST_REQUIRE_EXACT_TWO=1 requires exactly two "
                "HIP-visible devices; found %d (expected "
                "HIP_VISIBLE_DEVICES=0,1)\n",
                count);
        return -1;
    }
    int found = 0;
    for (int device = 0; device < count && found < 2; device++) {
        hipDeviceProp_t prop;
        memset(&prop, 0, sizeof(prop));
        if (hipGetDeviceProperties(&prop, device) == hipSuccess &&
            strncmp(prop.gcnArchName, "gfx1030", 7) == 0 &&
            prop.warpSize == 32) {
            devices[found++] = device;
        }
    }
    if (exact_two_required() &&
        (found != 2 || devices[0] != 0 || devices[1] != 1)) {
        fprintf(stderr,
                "FAIL: exact-pair release test requires HIP-visible devices "
                "0 and 1 to both be gfx1030 wave32 devices\n");
        return -1;
    }
    return found == 2 ? 1 : 0;
}

static int init_pair(const int devices[2], int force_bounce) {
    if (force_bounce) setenv("DS4_FORCE_HOST_BOUNCE", "1", 1);
    else unsetenv("DS4_FORCE_HOST_BOUNCE");
    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 2;
    cfg.device_indices[0] = devices[0];
    cfg.device_indices[1] = devices[1];
    cfg.vram_bytes[0] = 256u * 1024u * 1024u;
    cfg.vram_bytes[1] = 256u * 1024u * 1024u;
    return ds4_gpu_init_multi(&cfg);
}

static int active_physical_device_is(int expected) {
    int current = -1;
    return hipGetDevice(&current) == hipSuccess && current == expected;
}

static int pointer_owner_is(const void *ptr, int expected) {
    hipPointerAttribute_t attr;
    memset(&attr, 0, sizeof(attr));
    return ptr && hipPointerGetAttributes(&attr, ptr) == hipSuccess &&
           attr.type == hipMemoryTypeDevice && attr.device == expected;
}

static int managed_pointer_owner_is(const void *ptr, int expected) {
    hipPointerAttribute_t attr;
    memset(&attr, 0, sizeof(attr));
    return ptr && hipPointerGetAttributes(&attr, ptr) == hipSuccess &&
           attr.isManaged && attr.device == expected;
}

static int verify_single_tmp_scratch_owner(int device,
                                           uint64_t expected_bytes,
                                           void **ptr_out) {
    uint64_t reserved = 0;
    int owner = -1;
    void *ptr = NULL;
    hipPointerAttribute_t attr;
    memset(&attr, 0, sizeof(attr));

    CHECK(ds4_gpu_rocm_tmp_scratch_debug(
              0, &reserved, &owner, &ptr),
          "singleton prefill scratch debug entry");
    CHECK(reserved >= expected_bytes && owner == device && ptr,
          "singleton prefill scratch has physical ownership");
    CHECK(hipPointerGetAttributes(&attr, ptr) == hipSuccess &&
              attr.type == hipMemoryTypeDevice && attr.device == device,
          "singleton prefill scratch pointer belongs to executor device");
    if (ptr_out) *ptr_out = ptr;
    return 0;
}

static int run_legacy_single(const int devices[2]) {
    const int device = devices[0];
    const int other_device = devices[1];
    const uint64_t small_reserve = 16ull * 1024ull * 1024ull;
    const uint64_t large_reserve = 64ull * 1024ull * 1024ull;
    CHECK(hipSetDevice(device) == hipSuccess && ds4_gpu_init(),
          "legacy single-device init");
    uint32_t input[1024];
    uint32_t output[1024];
    for (size_t i = 0; i < 1024; i++) input[i] = (uint32_t)(i * 2654435761u);
    ds4_gpu_tensor a = {0};
    ds4_gpu_tensor b = {0};
    a.device_id = b.device_id = -1;
    CHECK(ds4_gpu_tensor_alloc_on(&a, 0, sizeof(input)) == 0 &&
          ds4_gpu_tensor_alloc_on(&b, 0, sizeof(output)) == 0,
          "legacy single-device alloc");
    CHECK(tensor_write_direct(&a, input, sizeof(input)) &&
          ds4_gpu_tensor_copy_xdev(&b, &a, sizeof(input)) &&
          tensor_read_direct(&b, output, sizeof(output)) &&
          memcmp(input, output, sizeof(input)) == 0,
          "legacy same-device xdev copy");
    ds4_gpu_tensor_free_in_place(&a);
    ds4_gpu_tensor_free_in_place(&b);

    void *small_ptr = NULL;
    void *large_ptr = NULL;
    CHECK(ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(small_reserve),
          "singleton small configured-prefill scratch reserve");
    CHECK(verify_single_tmp_scratch_owner(
              device, small_reserve, &small_ptr) == 0,
          "verify singleton small prefill scratch ownership");
    CHECK(hipSetDevice(other_device) == hipSuccess,
          "switch away from singleton executor before scratch growth");
    CHECK(ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(large_reserve),
          "grow singleton configured-prefill scratch reserve");
    int restored_device = -1;
    CHECK(hipGetDevice(&restored_device) == hipSuccess &&
              restored_device == other_device,
          "singleton scratch growth restores caller's physical device");
    CHECK(verify_single_tmp_scratch_owner(
              device, large_reserve, &large_ptr) == 0 &&
              large_ptr != small_ptr,
          "verify singleton larger prefill scratch ownership");
    CHECK(ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(large_reserve),
          "repeat singleton configured-prefill scratch reserve");
    void *repeat_ptr = NULL;
    CHECK(verify_single_tmp_scratch_owner(
              device, large_reserve, &repeat_ptr) == 0 &&
              repeat_ptr == large_ptr,
          "singleton prefill scratch high-water is idempotent");
    ds4_gpu_cleanup();

    CHECK(hipSetDevice(other_device) == hipSuccess && ds4_gpu_init(),
          "reversed singleton scratch reinit");
    CHECK(ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(large_reserve),
          "reserve singleton prefill scratch after reinit");
    CHECK(verify_single_tmp_scratch_owner(
              other_device, large_reserve, NULL) == 0,
          "verify singleton prefill scratch ownership after reinit");
    CHECK(hipGetDevice(&restored_device) == hipSuccess &&
              restored_device == other_device,
          "reinitialized singleton scratch reserve restores device");
    ds4_gpu_cleanup();
    fprintf(stderr, "  legacy single-device PASS\n");
    return 0;
}

static int run_transport(const int devices[2], int force_bounce) {
    CHECK(init_pair(devices, force_bounce), "two-device init");
    CHECK(g_n_gpus == 2, "two logical tiers published");
    CHECK(g_gpu[0].device_id == devices[0] &&
          g_gpu[1].device_id == devices[1], "logical-to-physical map");
    CHECK(ds4_gpu_tier_free_vram(0) != 0 &&
          ds4_gpu_tier_free_vram(1) != 0, "per-tier free VRAM");

    enum { N = 256 * 1024 };
    const size_t bytes = (size_t)N * sizeof(float);
    float *src = (float *)malloc(bytes);
    float *dst = (float *)malloc(bytes);
    float *rhs = (float *)malloc(bytes);
    CHECK(src && dst && rhs, "host buffers");
    for (size_t i = 0; i < N; i++) {
        src[i] = (float)((int)(i % 1009u) - 504) * 0.125f;
        rhs[i] = (float)((int)(i % 251u) - 125) * 0.25f;
    }

    ds4_gpu_tensor a = {0}, b = {0}, local = {0}, sum = {0}, staging = {0};
    a.device_id = b.device_id = local.device_id = sum.device_id =
        staging.device_id = -1;
    CHECK(ds4_gpu_tensor_alloc_on(&a, 0, bytes) == 0, "tier0 alloc");
    CHECK(ds4_gpu_tensor_alloc_on(&b, 1, bytes) == 0, "tier1 alloc");
    CHECK(ds4_gpu_tensor_alloc_on(&local, 0, bytes) == 0, "local alloc");
    CHECK(ds4_gpu_tensor_alloc_on(&sum, 0, bytes) == 0, "sum alloc");
    CHECK(ds4_gpu_tensor_alloc_on(&staging, 0, bytes) == 0, "staging alloc");
    CHECK(tensor_write_direct(&a, src, bytes), "write tier0");
    CHECK(ds4_gpu_tensor_copy_xdev(&b, &a, bytes), "tier0 to tier1 copy");
    CHECK(tensor_read_direct(&b, dst, bytes), "read tier1");
    CHECK(memcmp(src, dst, bytes) == 0, "tier0 to tier1 bytes");

    /* Three activation fragments share one source-ready/destination-wait
     * event in the grouped handoff. */
    const uint64_t part = 4096;
    ds4_gpu_tensor a0 = {(char *)a.ptr, part, 0, 0};
    ds4_gpu_tensor a1 = {(char *)a.ptr + part, part, 0, 0};
    ds4_gpu_tensor a2 = {(char *)a.ptr + 2u * part, part, 0, 0};
    ds4_gpu_tensor b0 = {(char *)b.ptr, part, 0, 1};
    ds4_gpu_tensor b1 = {(char *)b.ptr + part, part, 0, 1};
    ds4_gpu_tensor b2 = {(char *)b.ptr + 2u * part, part, 0, 1};
    /* Change the source after the earlier full copy so this proves xdev3
     * actually moved bytes, without racing an unrelated destination-default
     * memset against the core-stream form of the API. */
    for (size_t i = 0; i < 3u * part / sizeof(float); i++) src[i] += 1.0f;
    CHECK(tensor_write_direct(&a, src, 3u * part),
          "rewrite grouped source");
    CHECK(ds4_gpu_tensor_copy_xdev3(&b0, &a0, part,
                                     &b1, &a1, part,
                                     &b2, &a2, part),
          "grouped cross-device copy");
    CHECK(tensor_read_direct(&b, dst, 3u * part), "read grouped copy");
    CHECK(memcmp(src, dst, 3u * part) == 0, "grouped copy bytes");
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
          hipMemset(a.ptr, 0, 3u * part) == hipSuccess,
          "clear grouped default destination");
    CHECK(ds4_gpu_tensor_copy_xdev3_default_dst(
                  &a0, &b0, part, &a1, &b1, part, &a2, &b2, part),
          "grouped default-destination copy");
    CHECK(tensor_read_direct(&a, dst, 3u * part),
          "read grouped default-destination copy");
    CHECK(memcmp(src, dst, 3u * part) == 0,
          "grouped default-destination bytes");

    memset(dst, 0, bytes);
    CHECK(ds4_gpu_tensor_copy_xdev_ordered(&a, &b, bytes),
          "ordered tier1 to tier0 copy");
    CHECK(tensor_read_direct(&a, dst, bytes), "read ordered copy");
    CHECK(memcmp(src, dst, bytes) == 0, "ordered copy bytes");
    CHECK(ds4_gpu_tensor_wait_xdev(&b, 0), "cross-device wait");

    CHECK(tensor_write_direct(&local, src, bytes), "write local add input");
    CHECK(tensor_write_direct(&b, rhs, bytes), "write remote add input");
    CHECK(ds4_gpu_add_xdev_tensor(&sum, &local, &b, &staging, N),
          "cross-device add");
    CHECK(tensor_read_direct(&sum, dst, bytes), "read add output");
    for (size_t i = 0; i < N; i++) {
        if (dst[i] != src[i] + rhs[i]) {
            fprintf(stderr, "FAIL: add mismatch at %zu\n", i);
            return 1;
        }
    }

    /* The production CPU-MoE path launches the local partial on the default
     * stream and immediately reduces it with a peer partial on the backend's
     * core stream.  A synchronous host write cannot expose a missing
     * default->core dependency, so deliberately leave substantial work in
     * front of an asynchronous local producer here. */
    CHECK(tensor_write_direct(&local, src, bytes),
          "initialize async local add input");
    for (uint32_t pass = 0; pass < 4096u; pass++) {
        CHECK(hipMemsetAsync(a.ptr, (int)(pass & 0xffu), bytes, 0) ==
                  hipSuccess,
              "queue default-stream delay");
    }
    CHECK(hipMemsetAsync(local.ptr, 0, bytes, 0) == hipSuccess,
          "queue async default-stream local producer");
    CHECK(ds4_gpu_add_xdev_tensor(&sum, &local, &b, &staging, N),
          "cross-device add after async default producer");
    CHECK(tensor_read_direct(&sum, dst, bytes),
          "read async-producer add output");
    for (size_t i = 0; i < N; i++) {
        if (dst[i] != rhs[i]) {
            fprintf(stderr,
                    "FAIL: async-producer add mismatch at %zu got=%g want=%g\n",
                    i, dst[i], rhs[i]);
            return 1;
        }
    }

    ds4_gpu_tensor *managed = ds4_gpu_tensor_alloc_managed_on(1, 4096);
    CHECK(managed && ds4_gpu_tensor_device(managed) == 1,
          "tier1 managed allocation");
    ds4_gpu_tensor_free(managed);
    ds4_gpu_tensor_free_in_place(&a);
    ds4_gpu_tensor_free_in_place(&b);
    ds4_gpu_tensor_free_in_place(&local);
    ds4_gpu_tensor_free_in_place(&sum);
    ds4_gpu_tensor_free_in_place(&staging);
    free(src);
    free(dst);
    free(rhs);
    ds4_gpu_cleanup();
    fprintf(stderr, "  transport PASS (%s)\n",
            force_bounce ? "forced host bounce" : "auto peer/fallback");
    return 0;
}

static int exercise_active_device_preservation(const int devices[2]) {
    enum { BYTES = 12 * 1024, PART = 4 * 1024 };
    unsigned char input[BYTES];
    for (size_t i = 0; i < sizeof(input); i++) {
        input[i] = (unsigned char)((i * 31u + 11u) & 0xffu);
    }

    CHECK(init_pair(devices, 0), "active-device pair init");
    CHECK(g_gpu[0].device_id == devices[0] &&
              g_gpu[1].device_id == devices[1],
          "active-device logical-to-physical map");

    CHECK(ds4_gpu_set_current_device(1) == 0 &&
              ds4_gpu_tier_free_vram(0) != 0,
          "query tier0 free VRAM from tier1");
    CHECK(active_physical_device_is(devices[1]),
          "tier0 free-VRAM query restores tier1 physical device");
    CHECK(ds4_gpu_set_current_device(0) == 0 &&
              ds4_gpu_tier_free_vram(1) != 0,
          "query tier1 free VRAM from tier0");
    CHECK(active_physical_device_is(devices[0]),
          "tier1 free-VRAM query restores tier0 physical device");

    ds4_gpu_tensor a = {0};
    ds4_gpu_tensor b = {0};
    a.device_id = b.device_id = -1;
    CHECK(ds4_gpu_set_current_device(1) == 0 &&
              ds4_gpu_tensor_alloc_on(&a, 0, BYTES) == 0,
          "allocate tier0 tensor from tier1");
    CHECK(active_physical_device_is(devices[1]) &&
              pointer_owner_is(a.ptr, devices[0]),
          "tier0 allocation restores tier1 and has tier0 physical owner");
    CHECK(ds4_gpu_set_current_device(0) == 0 &&
              ds4_gpu_tensor_alloc_on(&b, 1, BYTES) == 0,
          "allocate tier1 tensor from tier0");
    CHECK(active_physical_device_is(devices[0]) &&
              pointer_owner_is(b.ptr, devices[1]),
          "tier1 allocation restores tier0 and has tier1 physical owner");

    CHECK(ds4_gpu_set_current_device(0) == 0,
          "activate tier0 before managed tier1 allocation");
    ds4_gpu_tensor *managed = ds4_gpu_tensor_alloc_managed_on(1, 4096);
    CHECK(managed && ds4_gpu_tensor_device(managed) == 1 &&
              managed_pointer_owner_is(managed->ptr, devices[1]),
          "managed tier1 allocation has physical owner");
    CHECK(active_physical_device_is(devices[0]),
          "managed tier1 allocation restores tier0 physical device");
    ds4_gpu_tensor_free(managed);
    CHECK(tensor_write_direct(&a, input, BYTES) &&
              tensor_write_direct(&b, input, BYTES),
          "active-device tensor initialization");

    CHECK(ds4_gpu_set_current_device(0) == 0 &&
              active_physical_device_is(devices[0]),
          "activate tier0 before forward copy");
    CHECK(ds4_gpu_tensor_copy_xdev(&b, &a, BYTES),
          "active-device forward copy");
    CHECK(active_physical_device_is(devices[0]),
          "forward copy restores caller physical device");

    CHECK(ds4_gpu_set_current_device(1) == 0 &&
              active_physical_device_is(devices[1]),
          "activate tier1 before reverse copy");
    CHECK(ds4_gpu_tensor_copy_xdev(&a, &b, BYTES),
          "active-device reverse copy");
    CHECK(active_physical_device_is(devices[1]),
          "reverse copy restores caller physical device");

    CHECK(ds4_gpu_set_current_device(0) == 0,
          "activate tier0 before default copy");
    CHECK(ds4_gpu_tensor_copy_xdev_default(&b, &a, BYTES),
          "active-device default copy");
    CHECK(active_physical_device_is(devices[0]),
          "default copy restores caller physical device");

    CHECK(ds4_gpu_set_current_device(1) == 0,
          "activate tier1 before ordered copy");
    CHECK(ds4_gpu_tensor_copy_xdev_ordered(&a, &b, BYTES),
          "active-device ordered copy");
    CHECK(active_physical_device_is(devices[1]),
          "ordered copy restores caller physical device");

    ds4_gpu_tensor a0 = {(char *)a.ptr, PART, 0, 0};
    ds4_gpu_tensor a1 = {(char *)a.ptr + PART, PART, 0, 0};
    ds4_gpu_tensor a2 = {(char *)a.ptr + 2u * PART, PART, 0, 0};
    ds4_gpu_tensor b0 = {(char *)b.ptr, PART, 0, 1};
    ds4_gpu_tensor b1 = {(char *)b.ptr + PART, PART, 0, 1};
    ds4_gpu_tensor b2 = {(char *)b.ptr + 2u * PART, PART, 0, 1};

    CHECK(ds4_gpu_set_current_device(0) == 0,
          "activate tier0 before grouped copy");
    CHECK(ds4_gpu_tensor_copy_xdev3(&b0, &a0, PART,
                                     &b1, &a1, PART,
                                     &b2, &a2, PART),
          "active-device grouped forward copy");
    CHECK(active_physical_device_is(devices[0]),
          "grouped forward copy restores caller physical device");

    CHECK(ds4_gpu_set_current_device(1) == 0,
          "activate tier1 before grouped default copy");
    CHECK(ds4_gpu_tensor_copy_xdev3_default_dst(
                  &a0, &b0, PART, &a1, &b1, PART, &a2, &b2, PART),
          "active-device grouped reverse copy");
    CHECK(active_physical_device_is(devices[1]),
          "grouped reverse copy restores caller physical device");

    CHECK(ds4_gpu_set_current_device(0) == 0,
          "activate tier0 before forward wait");
    CHECK(ds4_gpu_tensor_wait_xdev(&a, 1),
          "active-device forward bridge wait");
    CHECK(active_physical_device_is(devices[0]),
          "forward bridge wait restores caller physical device");

    CHECK(ds4_gpu_set_current_device(1) == 0,
          "activate tier1 before reverse wait");
    CHECK(ds4_gpu_tensor_wait_xdev_default(&b, 0),
          "active-device reverse bridge wait");
    CHECK(active_physical_device_is(devices[1]),
          "reverse bridge wait restores caller physical device");

    const size_t model_bytes = 64u * 1024u;
    unsigned char *model = (unsigned char *)malloc(model_bytes);
    CHECK(model, "active-device cache model allocation");
    for (size_t i = 0; i < model_bytes; i++) {
        model[i] = (unsigned char)((i * 17u + 5u) & 0xffu);
    }
    CHECK(ds4_gpu_register_model_map_no_copy(model, model_bytes),
          "active-device cache model registration");

    ds4_tensor_range on_tier1 = {4096, 4096, devices[1]};
    CHECK(ds4_gpu_set_current_device(0) == 0,
          "activate tier0 before tier1 cache install");
    CHECK(ds4_gpu_device_cache_tensors(devices[1], &on_tier1, 1) == 0,
          "active-device tier1 cache install");
    CHECK(active_physical_device_is(devices[0]),
          "tier1 cache install restores tier0 physical device");
    void *cache1 = NULL;
    CHECK(ds4_gpu_lookup_cache_strict(4096, 64, devices[1], &cache1) &&
              pointer_owner_is(cache1, devices[1]),
          "tier1 cache pointer has physical owner");

    ds4_tensor_range on_tier0 = {16384, 4096, devices[0]};
    CHECK(ds4_gpu_set_current_device(1) == 0,
          "activate tier1 before tier0 cache install");
    CHECK(ds4_gpu_device_cache_tensors(devices[0], &on_tier0, 1) == 0,
          "active-device tier0 cache install");
    CHECK(active_physical_device_is(devices[1]),
          "tier0 cache install restores tier1 physical device");
    void *cache0 = NULL;
    CHECK(ds4_gpu_lookup_cache_strict(16384, 64, devices[0], &cache0) &&
              pointer_owner_is(cache0, devices[0]),
          "tier0 cache pointer has physical owner");

    ds4_gpu_tensor_free_in_place(&a);
    ds4_gpu_tensor_free_in_place(&b);
    ds4_gpu_cleanup();
    CHECK(g_n_gpus == 0, "active-device cleanup completed");
    free(model);
    return 0;
}

static int run_active_device_preservation(const int devices[2]) {
    CHECK(exercise_active_device_preservation(devices) == 0,
          "forward-map active-device preservation");
    const int reversed[2] = {devices[1], devices[0]};
    CHECK(exercise_active_device_preservation(reversed) == 0,
          "reversed-map active-device preservation after cleanup/reinit");
    fprintf(stderr,
            "  xdev/cache active physical-device preservation PASS\n");
    return 0;
}

static int run_cache(const int devices[2]) {
    CHECK(init_pair(devices, 0), "cache init");
    const size_t model_bytes = 1024u * 1024u;
    unsigned char *model = (unsigned char *)malloc(model_bytes);
    unsigned char got[4096];
    CHECK(model, "model host allocation");
    for (size_t i = 0; i < model_bytes; i++) {
        model[i] = (unsigned char)((i * 29u + 7u) & 0xffu);
    }
    CHECK(ds4_gpu_register_model_map_no_copy(model, model_bytes),
          "register model without full copy");
    ds4_tensor_range r0 = {0, 256u * 1024u, devices[0]};
    ds4_tensor_range r1 = {512u * 1024u, 128u * 1024u, devices[1]};
    CHECK(ds4_gpu_device_cache_tensors(devices[0], &r0, 1) == 0,
          "cache device0 range");
    CHECK(ds4_gpu_device_cache_tensors(devices[1], &r1, 1) == 0,
          "cache device1 range");
    void *ptr0 = NULL;
    void *ptr1 = NULL;
    CHECK(ds4_gpu_lookup_cache_strict(1234, sizeof(got), devices[0], &ptr0),
          "strict cache lookup device0");
    CHECK(!ds4_gpu_lookup_cache_strict(1234, sizeof(got), devices[1], &ptr1),
          "strict lookup rejects wrong device");
    CHECK(ds4_gpu_lookup_cache_strict(512u * 1024u + 77u, sizeof(got),
                                      devices[1], &ptr1),
          "strict cache lookup device1");
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
          hipMemcpy(got, ptr0, sizeof(got), hipMemcpyDeviceToHost) ==
              hipSuccess &&
          memcmp(got, model + 1234, sizeof(got)) == 0,
          "device0 cache contents");
    CHECK(hipSetDevice(devices[1]) == hipSuccess &&
          hipMemcpy(got, ptr1, sizeof(got), hipMemcpyDeviceToHost) ==
              hipSuccess &&
          memcmp(got, model + 512u * 1024u + 77u, sizeof(got)) == 0,
          "device1 cache contents");
    CHECK(!ds4_gpu_lookup_cache_strict(300u * 1024u, 16,
                                       devices[0], &ptr0),
          "strict cache miss has no host fallback");
    CHECK(!ds4_gpu_lookup_cache_strict(0, UINT64_MAX,
                                       devices[0], &ptr0),
          "strict cache lookup is overflow safe");

    /* Support-model slabs may physically spill to a peer while retaining
     * the executor's device id in the strict resolver. */
    if (g_gpu_peer_ok[0][1]) {
        const uint64_t bias = UINT64_C(1) << 40;
        unsigned char support[64u * 1024u];
        for (size_t i = 0; i < sizeof(support); i++) {
            support[i] = (unsigned char)((i * 13u + 19u) & 0xffu);
        }
        CHECK(ds4_gpu_register_support_map(support, sizeof(support), bias),
              "register support map");
        ds4_tensor_range sr = {1024, 16u * 1024u, devices[1]};
        CHECK(ds4_gpu_device_cache_support_tensors(
                      devices[1], devices[0], &sr, 1, 0) == 0,
              "install peer-readable support slab");
        void *support_ptr = NULL;
        CHECK(ds4_gpu_lookup_cache_strict(bias + 1024u + 37u, sizeof(got),
                                          devices[0], &support_ptr),
              "strict support lookup uses executor device");
        void *normalized_support_ptr = NULL;
        CHECK(ds4_gpu_lookup_model_cache_strict(
                      support, 1024u + 37u, sizeof(got), devices[0],
                      &normalized_support_ptr) &&
                  normalized_support_ptr == support_ptr,
              "model-aware support lookup normalizes the raw offset");
        CHECK(!ds4_gpu_lookup_model_cache_strict(
                      support, sizeof(support) - 8u, 16u, devices[0],
                      &normalized_support_ptr),
              "model-aware support lookup rejects an out-of-map range");
        CHECK(hipSetDevice(devices[1]) == hipSuccess &&
              hipMemcpy(got, support_ptr, sizeof(got),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              memcmp(got, support + 1024u + 37u, sizeof(got)) == 0,
              "support cache contents");
    }
    free(model);
    ds4_gpu_cleanup();
    fprintf(stderr, "  selective cache PASS\n");
    return 0;
}

static int install_q8_f16_fixture(unsigned char *model,
                                  uint64_t model_bytes,
                                  const int devices[2]) {
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(false);
    CHECK(ds4_gpu_register_model_map_no_copy(model, model_bytes),
          "register q8 f16 cache model");
    for (int tier = 0; tier < 2; tier++) {
        ds4_tensor_range range = {0, model_bytes, devices[tier]};
        CHECK(ds4_gpu_device_cache_tensors(devices[tier], &range, 1) == 0,
              "install per-device q8 model span");
    }
    return 0;
}

static int load_and_verify_q8_f16_cache(unsigned char *model,
                                        uint64_t model_bytes,
                                        uint64_t expanded_bytes,
                                        const int devices[2]) {
    enum { IN_DIM = 2048, OUT_DIM = 4096 };
    for (int tier = 0; tier < 2; tier++) {
        CHECK(ds4_gpu_set_current_device(tier) == 0,
              "activate q8 f16 cache tier");
        CHECK(ds4_gpu_cache_q8_f16_range(
                  model, model_bytes, 0, model_bytes, IN_DIM, OUT_DIM,
                  "ffn_down_shexp"),
              "preload per-device q8 f16 cache");
        CHECK(hipDeviceSynchronize() == hipSuccess,
              "synchronize q8 f16 cache preload");
    }
    for (int tier = 0; tier < 2; tier++) {
        uint64_t cached = 0;
        int owner = -1;
        void *cache_ptr = NULL;
        hipPointerAttribute_t attr;
        memset(&attr, 0, sizeof(attr));
        CHECK(ds4_gpu_rocm_q8_f16_cache_debug(
                  tier, &cached, &owner, &cache_ptr),
              "q8 f16 cache debug entry");
        CHECK(cached == expanded_bytes && owner == devices[tier] && cache_ptr,
              "q8 f16 cache is keyed to its executor device");
        CHECK(hipPointerGetAttributes(&attr, cache_ptr) == hipSuccess &&
                  attr.type == hipMemoryTypeDevice &&
                  attr.device == devices[tier],
              "q8 f16 cache pointer is physical executor VRAM");
    }
    return 0;
}

static int verify_q8_f16_cache_empty(void) {
    for (int tier = 0; tier < 2; tier++) {
        uint64_t cached = UINT64_MAX;
        int owner = -2;
        void *cache_ptr = (void *)(uintptr_t)1u;
        const int present = ds4_gpu_rocm_q8_f16_cache_debug(
                tier, &cached, &owner, &cache_ptr);
        CHECK(!present && cached == 0 && owner == -1 && cache_ptr == NULL,
              "q8 f16 cache release clears per-tier ownership state");
    }
    return 0;
}

static int run_q8_f16_cache_devices(const int devices[2]) {
    enum { IN_DIM = 2048, OUT_DIM = 4096 };
    const uint64_t blocks = (IN_DIM + 31u) / 32u;
    const uint64_t model_bytes = (uint64_t)OUT_DIM * blocks * 34u;
    const uint64_t expanded_bytes =
        (uint64_t)IN_DIM * OUT_DIM * sizeof(uint16_t);
    unsigned char *model = (unsigned char *)calloc(1, (size_t)model_bytes);
    CHECK(model, "q8 f16 cache model allocation");
    CHECK(init_pair(devices, 0), "q8 f16 cache init");
    CHECK(install_q8_f16_fixture(model, model_bytes, devices) == 0,
          "install first q8 f16 fixture");

    uint64_t free_before[2] = {0, 0};
    uint64_t free_loaded[2] = {0, 0};
    uint64_t free_released[2] = {0, 0};
    void *first_cache_ptr[2] = {NULL, NULL};
    for (int tier = 0; tier < 2; tier++) {
        free_before[tier] = ds4_gpu_tier_free_vram(tier);
        CHECK(free_before[tier] != 0, "q8 f16 cache baseline VRAM");
    }
    CHECK(load_and_verify_q8_f16_cache(
                  model, model_bytes, expanded_bytes, devices) == 0,
          "first q8 f16 load and ownership check");
    for (int tier = 0; tier < 2; tier++) {
        uint64_t cached = 0;
        int owner = -1;
        CHECK(ds4_gpu_rocm_q8_f16_cache_debug(
                  tier, &cached, &owner, &first_cache_ptr[tier]) &&
                  cached == expanded_bytes && owner == devices[tier] &&
                  first_cache_ptr[tier] != NULL,
              "capture first q8 f16 allocation owner");
        free_loaded[tier] = ds4_gpu_tier_free_vram(tier);
        CHECK(free_loaded[tier] != 0 &&
                  free_before[tier] >= free_loaded[tier],
              "q8 f16 cache post-load VRAM");
        const uint64_t used = free_before[tier] - free_loaded[tier];
        fprintf(stderr,
                "  q8 f16 tier %d/device %d allocation: %.2f MiB\n",
                tier, devices[tier], (double)used / 1048576.0);
    }

    /* Tier 0 owns one cache while physical device 1 is active.  The release
     * routine must switch to every allocation owner rather than freeing on the
     * caller's current device. */
    CHECK(hipSetDevice(devices[1]) == hipSuccess,
          "activate opposite physical device before q8 cache release");
    ds4_gpu_release_q8_f16_cache();
    CHECK(verify_q8_f16_cache_empty() == 0,
          "q8 f16 cache is empty after cross-device release");
    for (int tier = 0; tier < 2; tier++) {
        hipPointerAttribute_t attr;
        memset(&attr, 0, sizeof(attr));
        CHECK(hipSetDevice(devices[tier]) == hipSuccess,
              "activate q8 owner for released-pointer check");
        CHECK(hipDeviceSynchronize() == hipSuccess,
              "synchronize q8 owner after cache release");
        const hipError_t pointer_state =
            hipPointerGetAttributes(&attr, first_cache_ptr[tier]);
        CHECK(pointer_state != hipSuccess ||
                  attr.type == hipMemoryTypeUnregistered,
              "released q8 pointer is no longer a live device allocation");
        if (pointer_state != hipSuccess) (void)hipGetLastError();
        free_released[tier] = ds4_gpu_tier_free_vram(tier);
        fprintf(stderr,
                "  q8 f16 tier %d/device %d free MiB: before=%.2f "
                "loaded=%.2f released=%.2f recovered=%.2f\n",
                tier, devices[tier],
                (double)free_before[tier] / 1048576.0,
                (double)free_loaded[tier] / 1048576.0,
                (double)free_released[tier] / 1048576.0,
                free_released[tier] >= free_loaded[tier]
                    ? (double)(free_released[tier] - free_loaded[tier]) /
                          1048576.0
                    : -(double)(free_loaded[tier] - free_released[tier]) /
                          1048576.0);
    }

    CHECK(load_and_verify_q8_f16_cache(
                  model, model_bytes, expanded_bytes, devices) == 0,
          "q8 f16 reload after explicit release");
    for (int tier = 0; tier < 2; tier++) {
        const uint64_t free_reloaded = ds4_gpu_tier_free_vram(tier);
        fprintf(stderr,
                "  q8 f16 tier %d/device %d reloaded free MiB: %.2f\n",
                tier, devices[tier],
                (double)free_reloaded / 1048576.0);
        /* With bidirectional peer access enabled, ROCm's hipMemGetInfo can
         * charge peer mappings again when a just-freed address is reused.  Its
         * delta is therefore diagnostic only.  Release correctness is proved
         * above by successful owner-side frees (failed frees retain the debug
         * record), pointer invalidation, and an empty ownership table; this
         * reload and the reversed-device reinit below prove reuse/lifecycle. */
    }
    CHECK(hipSetDevice(devices[0]) == hipSuccess,
          "switch active physical device before q8 reinit");

    /* Reinitialize without an explicit cleanup.  This is the lifecycle that
     * used to memset live core contexts and leak their per-device allocations.
     * Reversing the map also detects stale Q8 ownership: tier 0 must now
     * allocate on the former tier-1 card. */
    const int reversed[2] = {devices[1], devices[0]};
    CHECK(init_pair(reversed, 0),
          "cleanup-owning reversed q8 f16 cache reinit");
    CHECK(install_q8_f16_fixture(model, model_bytes, reversed) == 0,
          "install reversed q8 f16 fixture");
    CHECK(load_and_verify_q8_f16_cache(
                  model, model_bytes, expanded_bytes, reversed) == 0,
          "reversed q8 f16 load and physical ownership check");

    ds4_gpu_cleanup();
    free(model);
    fprintf(stderr, "  per-device q8 f16 cache PASS\n");
    return 0;
}

static int verify_tmp_scratch_owners(const int devices[2],
                                     uint64_t expected_bytes) {
    for (int tier = 0; tier < 2; tier++) {
        uint64_t reserved = 0;
        int owner = -1;
        void *ptr = NULL;
        hipPointerAttribute_t attr;
        memset(&attr, 0, sizeof(attr));

        /* Introspection must report the allocation owner, not whichever
         * device happens to be active at the time of the query. */
        CHECK(hipSetDevice(devices[tier ^ 1]) == hipSuccess,
              "activate opposite device before scratch ownership query");
        CHECK(ds4_gpu_rocm_tmp_scratch_debug(
                  tier, &reserved, &owner, &ptr),
              "prefill scratch debug entry");
        CHECK(reserved >= expected_bytes && owner == devices[tier] && ptr,
              "prefill scratch has physical per-tier ownership");
        CHECK(hipPointerGetAttributes(&attr, ptr) == hipSuccess &&
                  attr.type == hipMemoryTypeDevice &&
                  attr.device == devices[tier],
              "prefill scratch pointer belongs to executor device");
    }
    return 0;
}

static int run_tmp_scratch_reserve_devices(const int devices[2]) {
    const uint64_t reserve_bytes = 64ull * 1024ull * 1024ull;
    CHECK(init_pair(devices, 0), "prefill scratch pair init");
    CHECK(ds4_gpu_set_current_device(1) == 0,
          "activate tier 1 before all-tier scratch reserve");
    CHECK(ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(reserve_bytes),
          "reserve configured-prefill scratch on both tiers");
    CHECK(verify_tmp_scratch_owners(devices, reserve_bytes) == 0,
          "verify first prefill scratch ownership");

    /* The high-water call is idempotent even after changing the active
     * physical device; it must not silently move or alias either owner. */
    CHECK(hipSetDevice(devices[0]) == hipSuccess,
          "switch physical device before repeated scratch reserve");
    CHECK(ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(reserve_bytes),
          "repeat configured-prefill scratch reserve");
    int restored_device = -1;
    CHECK(hipGetDevice(&restored_device) == hipSuccess &&
              restored_device == devices[0],
          "all-tier scratch reserve restores caller's physical device");
    CHECK(verify_tmp_scratch_owners(devices, reserve_bytes) == 0,
          "verify repeated prefill scratch ownership");
    ds4_gpu_cleanup();

    /* Reversing the logical map after cleanup catches stale singleton or
     * tier-index state: logical tier 0 must now own memory on the other card. */
    const int reversed[2] = {devices[1], devices[0]};
    CHECK(init_pair(reversed, 0),
          "cleanup-owning reversed prefill scratch reinit");
    CHECK(ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(reserve_bytes),
          "reserve prefill scratch after reversed reinit");
    CHECK(verify_tmp_scratch_owners(reversed, reserve_bytes) == 0,
          "verify reversed prefill scratch physical ownership");
    ds4_gpu_cleanup();
    fprintf(stderr, "  per-device configured-prefill scratch reserve PASS\n");
    return 0;
}

static int exercise_selected_readback_map(const int devices[2]) {
    enum { BYTES = 4096 };
    const unsigned char fill[2] = {0x3du, 0xa7u};
    unsigned char output[2][BYTES];
    ds4_gpu_tensor selected[2] = {{0}, {0}};
    uint64_t token[2] = {0, 0};
    void *event_handle[2] = {NULL, NULL};
    void *stream_handle[2] = {NULL, NULL};
    selected[0].device_id = selected[1].device_id = -1;

    CHECK(init_pair(devices, 0), "selected-readback pair init");
    for (int tier = 0; tier < 2; tier++) {
        CHECK(ds4_gpu_tensor_alloc_on(&selected[tier], tier, BYTES) == 0,
              "selected-readback tensor alloc");
        CHECK(ds4_gpu_set_current_device(tier) == 0,
              "activate selected-readback tier");
        CHECK(hipMemsetAsync(selected[tier].ptr, fill[tier], BYTES, 0) ==
                  hipSuccess,
              "enqueue selected-readback fixture");
        CHECK(ds4_gpu_signal_selected_readback_ready(&token[tier]),
              "signal selected-readback tier event");
        CHECK(token[tier] != 0,
              "selected-readback tier token is nonzero");
    }
    CHECK(token[0] != token[1],
          "selected-readback tier tokens are distinct");

    /* Read in reverse order after both tier events exist.  The read helper is
     * used by a service thread whose HIP current device may be unrelated to
     * the tensor owner, so it must restore the caller's physical device. */
    for (int tier = 1; tier >= 0; tier--) {
        const int caller_tier = tier ^ 1;
        memset(output[tier], 0, sizeof(output[tier]));
        CHECK(ds4_gpu_set_current_device(caller_tier) == 0,
              "activate opposite tier before selected readback");
        CHECK(ds4_gpu_tensor_read_after_selected_event(
                  &selected[tier], 0, output[tier], BYTES, token[tier],
                  "per-tier selected-readback regression"),
              "read selected tensor after its tier event");
        CHECK(active_physical_device_is(devices[caller_tier]),
              "selected readback restores caller physical device");
        for (size_t i = 0; i < BYTES; i++) {
            CHECK(output[tier][i] == fill[tier],
                  "selected readback preserves tier data ordering");
        }
    }
    CHECK(!ds4_gpu_tensor_read_after_selected_event(
              &selected[0], 0, output[0], BYTES, token[1],
              "intentional selected-readback tier mismatch"),
          "selected-readback rejects a token from another tier");

    for (int tier = 0; tier < 2; tier++) {
        int event_owner = -1;
        int stream_owner = -1;
        uint64_t last_token = 0;
        CHECK(ds4_gpu_rocm_selected_readback_debug(
                  tier, &event_owner, &stream_owner, &last_token,
                  &event_handle[tier], &stream_handle[tier]),
              "selected-readback ownership debug");
        CHECK(event_owner == devices[tier] &&
                  stream_owner == devices[tier] &&
                  last_token == token[tier] &&
                  event_handle[tier] && stream_handle[tier],
              "selected-readback objects have their tier physical owner");
    }
    CHECK(event_handle[0] != event_handle[1] &&
              stream_handle[0] != stream_handle[1],
          "selected-readback tiers have distinct event and stream objects");

    CHECK(ds4_gpu_set_current_device(1) == 0 &&
              ds4_gpu_wait_selected_readback_ready(
                  token[0], "opposite-tier selected wait"),
          "wait for tier0 selected event from tier1");
    CHECK(active_physical_device_is(devices[1]),
          "selected wait restores tier1 physical device");
    CHECK(ds4_gpu_set_current_device(0) == 0 &&
              ds4_gpu_commit_and_wait_selected_readback(
                  token[1], "opposite-tier selected commit/wait"),
          "commit/wait for tier1 selected event from tier0");
    CHECK(active_physical_device_is(devices[0]),
          "selected commit/wait restores tier0 physical device");

    ds4_gpu_tensor_free_in_place(&selected[0]);
    ds4_gpu_tensor_free_in_place(&selected[1]);
    CHECK(hipSetDevice(devices[1]) == hipSuccess,
          "switch device before selected-readback cleanup");
    ds4_gpu_cleanup();
    CHECK(g_n_gpus == 0, "selected-readback cleanup completed");
    for (int tier = 0; tier < 2; tier++) {
        int event_owner = -1;
        int stream_owner = -1;
        uint64_t last_token = UINT64_MAX;
        void *event = (void *)(uintptr_t)1u;
        void *stream = (void *)(uintptr_t)1u;
        CHECK(ds4_gpu_rocm_selected_readback_debug(
                  tier, &event_owner, &stream_owner, &last_token,
                  &event, &stream) &&
                  event_owner == -1 && stream_owner == -1 &&
                  last_token == 0 && !event && !stream,
              "selected-readback cleanup clears tier ownership");
    }
    return 0;
}

static int run_selected_readback_devices(const int devices[2]) {
    CHECK(exercise_selected_readback_map(devices) == 0,
          "forward-map selected-readback lifecycle");
    const int reversed[2] = {devices[1], devices[0]};
    CHECK(exercise_selected_readback_map(reversed) == 0,
          "reversed-map selected-readback lifecycle");
    fprintf(stderr, "  per-tier selected-readback ownership PASS\n");
    return 0;
}

static int verify_quality_all_tiers(const int devices[2],
                                    int expected_quality) {
    uint64_t generation[2] = {0, 0};
    void *handle[2] = {NULL, NULL};
    for (int tier = 0; tier < 2; tier++) {
        int physical = -1;
        int applied = -1;
        int math_mode = -1;
        CHECK(ds4_gpu_rocm_blas_quality_debug(
                  tier, &physical, &applied, &math_mode,
                  &generation[tier], &handle[tier]),
              "tier hipBLAS quality debug");
        CHECK(physical == devices[tier] &&
                  applied == expected_quality &&
                  math_mode >= 0 && generation[tier] != 0 && handle[tier],
              "quality mode applied to tier hipBLAS owner");
    }
    CHECK(generation[0] == generation[1],
          "quality update uses one all-tier generation");
    CHECK(handle[0] != handle[1],
          "quality update covers distinct tier hipBLAS handles");
    return 0;
}

static int exercise_quality_map(const int devices[2]) {
    CHECK(init_pair(devices, 0), "quality lifecycle pair init");
    CHECK(ds4_gpu_set_current_device(0) == 0,
          "activate tier0 before quality enable");
    ds4_gpu_set_quality(true);
    CHECK(active_physical_device_is(devices[0]),
          "quality enable restores tier0 physical device");
    CHECK(verify_quality_all_tiers(devices, 1) == 0,
          "quality enable reaches every tier handle");

    CHECK(ds4_gpu_set_current_device(1) == 0,
          "activate tier1 before quality disable");
    ds4_gpu_set_quality(false);
    CHECK(active_physical_device_is(devices[1]),
          "quality disable restores tier1 physical device");
    CHECK(verify_quality_all_tiers(devices, 0) == 0,
          "quality disable reaches every tier handle");
    ds4_gpu_cleanup();
    CHECK(g_n_gpus == 0, "quality lifecycle cleanup completed");
    return 0;
}

static int run_quality_lifecycle(const int devices[2]) {
    CHECK(exercise_quality_map(devices) == 0,
          "forward-map quality lifecycle");
    const int reversed[2] = {devices[1], devices[0]};
    CHECK(exercise_quality_map(reversed) == 0,
          "reversed-map quality lifecycle");
    fprintf(stderr, "  all-tier hipBLAS quality lifecycle PASS\n");
    return 0;
}

static int verify_runtime_config(int expected_quality,
                                 int expected_ssd,
                                 uint32_t expected_rpb,
                                 uint32_t expected_gate_rpb,
                                 uint32_t expected_down_rpb) {
    int quality = -1;
    int ssd = -1;
    uint32_t rpb = 0;
    uint32_t gate_rpb = 0;
    uint32_t down_rpb = 0;
    CHECK(ds4_gpu_rocm_runtime_config_debug(
              &quality, &ssd, &rpb, &gate_rpb, &down_rpb),
          "ROCm runtime config debug");
    CHECK(quality == expected_quality && ssd == expected_ssd &&
              rpb == expected_rpb && gate_rpb == expected_gate_rpb &&
              down_rpb == expected_down_rpb,
          "ROCm runtime config follows quality/SSD lifecycle");
    return 0;
}

static int run_runtime_config_lifecycle(const int devices[2]) {
    static const char *names[] = {
        "DS4_ROCM_MOE_DECODE_RPB",
        "DS4_ROCM_MOE_DECODE_GATE_RPB",
        "DS4_ROCM_MOE_DECODE_DOWN_RPB",
    };
    char *saved[3] = {NULL, NULL, NULL};
    int was_set[3] = {0, 0, 0};
    for (size_t i = 0; i < 3; i++) {
        const char *value = getenv(names[i]);
        was_set[i] = value != NULL;
        if (value) saved[i] = strdup(value);
        CHECK(!value || saved[i], "save ROCm RPB environment override");
        unsetenv(names[i]);
    }

    CHECK(init_pair(devices, 0), "runtime-config pair init");
    ds4_gpu_set_quality(false);
    CHECK(ds4_gpu_set_ssd_streaming(false),
          "select non-SSD runtime defaults");
    CHECK(verify_runtime_config(0, 0, 1u, 1u, 1u) == 0,
          "non-SSD runtime defaults");
    CHECK(ds4_gpu_set_ssd_streaming(true),
          "select SSD runtime defaults");
    CHECK(verify_runtime_config(0, 1, 2u, 1u, 2u) == 0,
          "SSD runtime defaults after transition");
    CHECK(ds4_gpu_set_ssd_streaming(false),
          "return to non-SSD runtime defaults");
    CHECK(verify_runtime_config(0, 0, 1u, 1u, 1u) == 0,
          "non-SSD runtime defaults after reverse transition");
    CHECK(ds4_gpu_set_ssd_streaming(true),
          "select SSD before quality defaults");
    ds4_gpu_set_quality(true);
    CHECK(verify_runtime_config(1, 1, 8u, 8u, 8u) == 0,
          "quality runtime defaults override SSD tuning");
    ds4_gpu_set_quality(false);
    CHECK(verify_runtime_config(0, 1, 2u, 1u, 2u) == 0,
          "SSD runtime defaults restored after quality transition");
    ds4_gpu_cleanup();

    const int reversed[2] = {devices[1], devices[0]};
    CHECK(init_pair(reversed, 0), "runtime-config reversed reinit");
    /* Cleanup must reset both the source mode and the lazily materialized
     * defaults; no setter call is allowed before this query. */
    CHECK(verify_runtime_config(0, 0, 1u, 1u, 1u) == 0,
          "cleanup resets SSD-derived runtime defaults");
    CHECK(ds4_gpu_set_ssd_streaming(true),
          "select SSD defaults after reversed reinit");
    CHECK(verify_runtime_config(0, 1, 2u, 1u, 2u) == 0,
          "SSD defaults rematerialize after reversed reinit");
    ds4_gpu_cleanup();

    for (size_t i = 0; i < 3; i++) {
        if (was_set[i]) setenv(names[i], saved[i], 1);
        else unsetenv(names[i]);
        free(saved[i]);
    }
    fprintf(stderr, "  SSD-derived runtime-config lifecycle PASS\n");
    return 0;
}

int main(void) {
    int devices[2] = {-1, -1};
    const int pair_state = compatible_pair(devices);
    if (pair_state < 0) return 1;
    if (pair_state == 0) {
        fprintf(stderr, "SKIP: need two visible gfx1030 wave32 devices\n");
        return 0;
    }

    ds4_gpu_config auto_cfg;
    char err[256] = {0};
    CHECK(ds4_gpu_args_probe_auto_cuda(devices, 2, &auto_cfg, 0,
                                       err, sizeof(err)) == 0,
          err[0] ? err : "two-device auto probe");
    CHECK(auto_cfg.n_gpus == 2 &&
          auto_cfg.device_indices[0] == devices[0] &&
          auto_cfg.device_indices[1] == devices[1],
          "auto probe preserves filtered pair");
    memset(&auto_cfg, 0, sizeof(auto_cfg));
    memset(err, 0, sizeof(err));
    CHECK(ds4_gpu_args_probe_auto_cuda(NULL, 0, &auto_cfg, 0,
                                       err, sizeof(err)) == 0,
          err[0] ? err : "unfiltered auto probe");
    CHECK(exact_two_required() ? auto_cfg.n_gpus == 2 : auto_cfg.n_gpus >= 2,
          "unfiltered probe finds the exact visible V620 pair");
    for (int i = 0; i < auto_cfg.n_gpus; i++) {
        hipDeviceProp_t prop;
        memset(&prop, 0, sizeof(prop));
        CHECK(hipGetDeviceProperties(&prop, auto_cfg.device_indices[i]) ==
                  hipSuccess &&
              strncmp(prop.gcnArchName, "gfx1030", 7) == 0,
              "unfiltered probe excludes incompatible gfx targets");
    }

    CHECK(run_legacy_single(devices) == 0, "legacy single-device suite");
    CHECK(run_transport(devices, 0) == 0, "automatic transport suite");
    CHECK(run_transport(devices, 1) == 0, "bounce transport suite");
    CHECK(run_active_device_preservation(devices) == 0,
          "active physical-device preservation suite");
    CHECK(run_cache(devices) == 0, "selective cache suite");
    CHECK(run_q8_f16_cache_devices(devices) == 0,
          "per-device q8 f16 cache suite");
    CHECK(run_tmp_scratch_reserve_devices(devices) == 0,
          "per-device configured-prefill scratch reserve suite");
    CHECK(run_selected_readback_devices(devices) == 0,
          "per-tier selected-readback suite");
    CHECK(run_quality_lifecycle(devices) == 0,
          "all-tier hipBLAS quality lifecycle suite");
    CHECK(run_runtime_config_lifecycle(devices) == 0,
          "ROCm runtime-config lifecycle suite");
    unsetenv("DS4_FORCE_HOST_BOUNCE");
    fprintf(stderr, "test_rocm_xdev PASS\n");
    return 0;
}
