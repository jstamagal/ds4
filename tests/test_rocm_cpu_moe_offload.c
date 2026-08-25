/* Live dual-RDNA2 regression for locked-RAM and explicit-SSD MoE sources. */

#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(condition, label)                                             \
    do {                                                                    \
        if (!(condition)) {                                                 \
            fprintf(stderr, "FAIL: %s (line %d)\n", label, __LINE__);       \
            return 1;                                                       \
        }                                                                   \
    } while (0)

typedef struct {
    uint64_t selected_total_misses;
    uint64_t selected_max_tier_misses;
    uint64_t improved_calls;
    uint64_t primary_misses_saved;
} profile_assignment_policy_stats;

typedef struct {
    uint64_t samples;
    uint64_t fixed_home_misses;
    uint64_t fixed_peer_misses;
    uint64_t fixed_total_misses;
    uint64_t fixed_max_tier_misses;
    profile_assignment_policy_stats whole_total_first;
    profile_assignment_policy_stats whole_max_first;
    profile_assignment_policy_stats arbitrary_total_first;
    profile_assignment_policy_stats arbitrary_max_first;
} profile_assignment_stats;

_Static_assert(sizeof(profile_assignment_stats) == 21u * sizeof(uint64_t),
               "profile assignment snapshot has an all-u64 ABI");

/* Backend-local observability; intentionally not part of ds4_gpu.h. */
extern int ds4_rocm_cpu_moe_offload_stats(
        int tier,
        uint64_t *hits,
        uint64_t *misses,
        uint64_t *h2d_bytes,
        uint32_t *resident);
extern int ds4_rocm_cpu_moe_offload_compact_checksum(
        int tier, uint32_t compact_expert, uint64_t *checksum);
extern int ds4_rocm_moe_expert_cache_debug(
        int tier,
        int *physical_device,
        void **device_ptr,
        uint64_t *slot_bytes);
extern int ds4_rocm_cpu_moe_offload_exec_debug(
        int tier, int *uses_slot_ptrs, void **slot_ptr_table);
extern int ds4_rocm_cpu_moe_assignment_debug(
        int tier,
        int *active,
        uint32_t *home_rank_mask,
        uint32_t *rank_count,
        uint32_t ranks[3],
        void **gathered_weights);
extern int ds4_rocm_cpu_moe_profile_rank_debug(
        uint32_t rank,
        uint64_t *samples,
        uint64_t *assigned_hits,
        uint64_t *assigned_miss_other_hit,
        uint64_t *miss_neither,
        uint64_t *both,
        uint64_t *home_only,
        uint64_t *peer_only);
extern int ds4_rocm_cpu_moe_profile_resident_debug(
        uint64_t *samples,
        uint64_t *intersection_sum,
        uint64_t *intersection_max,
        uint64_t *intersection_final,
        uint64_t *union_sum,
        uint64_t *union_max,
        uint64_t *union_final,
        uint64_t *duplicate_bytes_sum,
        uint64_t *duplicate_bytes_max,
        uint64_t *duplicate_bytes_final);
extern int ds4_rocm_cpu_moe_profile_assignment_debug(
        profile_assignment_stats *stats);

/* Keep this fixture deliberately small while driving the same multi-row,
 * sorted-pair, compact-selected path as prefill. */
enum {
    TP_TOTAL_EXPERT = 16,
    TP_USED_EXPERT = 6,
    TP_TOKENS = 10,
    TP_MODEL_DIM = 256,
    TP_FFN_DIM = 256,
    TP_MXFP4_QK = 32,
    TP_MXFP4_TYPE = 39,
};

typedef struct {
    uint8_t e;
    uint8_t qs[TP_MXFP4_QK / 2];
} tp_block_mxfp4;

typedef struct {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
} tp_block_q2_k;

typedef struct {
    uint16_t d;
    uint16_t qs[32];
} tp_block_iq2_xxs;

typedef struct {
    ds4_gpu_tensor x;
    ds4_gpu_tensor selected;
    ds4_gpu_tensor weights;
    ds4_gpu_tensor gate;
    ds4_gpu_tensor up;
    ds4_gpu_tensor mid;
    ds4_gpu_tensor down;
    ds4_gpu_tensor out;
} tp_moe_tensors;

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

static int init_pair(const int devices[2]) {
    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 2;
    cfg.device_indices[0] = devices[0];
    cfg.device_indices[1] = devices[1];
    cfg.vram_bytes[0] = 256u * 1024u * 1024u;
    cfg.vram_bytes[1] = 256u * 1024u * 1024u;
    return ds4_gpu_init_multi(&cfg);
}

static int write_selected(ds4_gpu_tensor *selected,
                          const int32_t ids[8], int physical_device) {
    return hipSetDevice(physical_device) == hipSuccess &&
           hipMemcpy(selected->ptr, ids, 8u * sizeof(*ids),
                     hipMemcpyHostToDevice) == hipSuccess;
}

static int read_stats(int tier, uint64_t *hits, uint64_t *misses,
                      uint64_t *h2d, uint32_t *resident) {
    return ds4_rocm_cpu_moe_offload_stats(
            tier, hits, misses, h2d, resident);
}

static unsigned char model_byte(uint32_t offset) {
    return (unsigned char)((offset * 37u + 11u) & 0xffu);
}

static uint64_t expected_checksum(uint32_t model_base, uint32_t expert) {
    const uint32_t gate_offset = expert * 64u;
    const uint32_t up_offset = 8u * 64u + expert * 64u;
    const uint32_t down_offset = 16u * 64u + expert * 96u;
    uint64_t hash = UINT64_C(1469598103934665603);
    for (uint32_t i = 0; i < 64u; i++) {
        hash ^= model_byte(model_base + gate_offset + i);
        hash *= UINT64_C(1099511628211);
    }
    for (uint32_t i = 0; i < 64u; i++) {
        hash ^= model_byte(model_base + up_offset + i);
        hash *= UINT64_C(1099511628211);
    }
    for (uint32_t i = 0; i < 96u; i++) {
        hash ^= model_byte(model_base + down_offset + i);
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static uint32_t tp_mix32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

static uint64_t tp_align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

static void tp_fill_mxfp4(void *base, uint64_t bytes, uint32_t salt) {
    tp_block_mxfp4 *blocks = (tp_block_mxfp4 *)base;
    const uint64_t count = bytes / sizeof(*blocks);
    for (uint64_t block = 0; block < count; block++) {
        const uint32_t key = tp_mix32((uint32_t)block ^ salt);
        blocks[block].e = (uint8_t)(120u + key % 4u);
        for (uint32_t i = 0; i < sizeof(blocks[block].qs); i++) {
            const uint32_t h = tp_mix32(key + i * 0x9e3779b9u);
            const uint8_t lo = (uint8_t)(1u + h % 7u);
            const uint8_t hi = (uint8_t)(1u + (h >> 8u) % 7u);
            blocks[block].qs[i] = (uint8_t)(lo | (hi << 4u));
        }
    }
}

static void tp_fill_q2_k(void *base, uint64_t bytes, uint32_t salt) {
    tp_block_q2_k *blocks = (tp_block_q2_k *)base;
    const uint64_t count = bytes / sizeof(*blocks);
    for (uint64_t block = 0; block < count; block++) {
        const uint32_t key = tp_mix32((uint32_t)block ^ salt);
        for (uint32_t i = 0; i < sizeof(blocks[block].scales); i++) {
            blocks[block].scales[i] =
                (uint8_t)(tp_mix32(key + 17u * i) & 0x3fu);
        }
        for (uint32_t i = 0; i < sizeof(blocks[block].qs); i++) {
            blocks[block].qs[i] =
                (uint8_t)tp_mix32(key + 0x9e3779b9u * (i + 1u));
        }
        /* Finite, modest binary16 scales; storing the bits avoids a host-side
         * half dependency in this C regression. */
        blocks[block].d = 0x2800u;
        blocks[block].dmin = 0x2000u;
    }
}

static void tp_fill_iq2_xxs(void *base, uint64_t bytes, uint32_t salt) {
    tp_block_iq2_xxs *blocks = (tp_block_iq2_xxs *)base;
    const uint64_t count = bytes / sizeof(*blocks);
    for (uint64_t block = 0; block < count; block++) {
        const uint32_t key = tp_mix32((uint32_t)block ^ salt);
        blocks[block].d = 0x2800u;
        for (uint32_t i = 0; i < 32u; i++) {
            blocks[block].qs[i] =
                (uint16_t)tp_mix32(key + 0x9e3779b9u * (i + 1u));
        }
    }
}

static uint64_t tp_expert_checksum(
        const unsigned char *model,
        const ds4_gpu_stream_expert_table *table,
        uint32_t expert) {
    const unsigned char *parts[3] = {
        model + table->gate_offset +
            (uint64_t)expert * table->gate_expert_bytes,
        model + table->up_offset +
            (uint64_t)expert * table->gate_expert_bytes,
        model + table->down_offset +
            (uint64_t)expert * table->down_expert_bytes,
    };
    const uint64_t sizes[3] = {
        table->gate_expert_bytes,
        table->gate_expert_bytes,
        table->down_expert_bytes,
    };
    uint64_t hash = UINT64_C(1469598103934665603);
    for (uint32_t part = 0; part < 3; part++) {
        for (uint64_t i = 0; i < sizes[part]; i++) {
            hash ^= parts[part][i];
            hash *= UINT64_C(1099511628211);
        }
    }
    return hash;
}

static int verify_moe_cache_owner(int tier, int physical_device,
                                  uint64_t expected_slot_bytes) {
    int owner = -1;
    void *device_ptr = NULL;
    uint64_t slot_bytes = 0;
    hipPointerAttribute_t attr;
    memset(&attr, 0, sizeof(attr));
    CHECK(ds4_rocm_moe_expert_cache_debug(
                  tier, &owner, &device_ptr, &slot_bytes),
          "expert-cache debug entry");
    CHECK(owner == physical_device && device_ptr != NULL &&
              slot_bytes == expected_slot_bytes,
          "expert cache is owned by its physical executor");
    CHECK(hipPointerGetAttributes(&attr, device_ptr) == hipSuccess &&
              attr.type == hipMemoryTypeDevice &&
              attr.device == physical_device,
          "expert-cache pointer is physical executor VRAM");
    return 0;
}

static int verify_moe_caches_empty(void) {
    for (int tier = 0; tier < 2; tier++) {
        int owner = -2;
        void *device_ptr = (void *)(uintptr_t)1u;
        uint64_t slot_bytes = UINT64_MAX;
        const int present = ds4_rocm_moe_expert_cache_debug(
                tier, &owner, &device_ptr, &slot_bytes);
        CHECK(!present && owner == -1 && device_ptr == NULL &&
                  slot_bytes == 0,
              "expert-cache release clears physical ownership state");
    }
    return 0;
}

typedef struct {
    uint64_t samples;
    uint64_t assigned_hits;
    uint64_t assigned_miss_other_hit;
    uint64_t miss_neither;
    uint64_t both;
    uint64_t home_only;
    uint64_t peer_only;
} profile_rank_stats;

typedef struct {
    uint64_t samples;
    uint64_t intersection_sum;
    uint64_t intersection_max;
    uint64_t intersection_final;
    uint64_t union_sum;
    uint64_t union_max;
    uint64_t union_final;
    uint64_t duplicate_bytes_sum;
    uint64_t duplicate_bytes_max;
    uint64_t duplicate_bytes_final;
} profile_resident_stats;

static int read_profile_rank(uint32_t rank, profile_rank_stats *stats) {
    if (!stats) return 0;
    memset(stats, 0, sizeof(*stats));
    return ds4_rocm_cpu_moe_profile_rank_debug(
            rank,
            &stats->samples,
            &stats->assigned_hits,
            &stats->assigned_miss_other_hit,
            &stats->miss_neither,
            &stats->both,
            &stats->home_only,
            &stats->peer_only);
}

static int read_profile_resident(profile_resident_stats *stats) {
    if (!stats) return 0;
    memset(stats, 0, sizeof(*stats));
    return ds4_rocm_cpu_moe_profile_resident_debug(
            &stats->samples,
            &stats->intersection_sum,
            &stats->intersection_max,
            &stats->intersection_final,
            &stats->union_sum,
            &stats->union_max,
            &stats->union_final,
            &stats->duplicate_bytes_sum,
            &stats->duplicate_bytes_max,
            &stats->duplicate_bytes_final);
}

static int read_profile_assignment(profile_assignment_stats *stats) {
    if (!stats) return 0;
    memset(stats, 0, sizeof(*stats));
    return ds4_rocm_cpu_moe_profile_assignment_debug(stats);
}

static int profile_fixture_configure(
        const ds4_gpu_stream_expert_table *table,
        uint64_t slot_bytes,
        uint32_t cache_slots) {
    const uint64_t budget =
        2ull * 1024ull * 1024ull * 1024ull +
        (uint64_t)cache_slots * slot_bytes;
    const uint64_t budgets[2] = {budget, budget};
    CHECK(ds4_gpu_set_moe_expert_source(
                  DS4_GPU_MOE_EXPERT_SOURCE_RAM, budgets, 2u),
          "configure profile RAM expert source");
    CHECK(ds4_gpu_moe_expert_source_register_table(table),
          "register profile expert table");
    CHECK(ds4_gpu_moe_expert_source_finalize(),
          "finalize profile expert source");
    return 0;
}

typedef struct {
    const char *name;
    uint32_t seed_calls;
    int32_t seed[2][6];
    uint64_t fixed_home_uploads;
    uint64_t fixed_peer_uploads;
    profile_assignment_stats expected;
} profile_assignment_case;

static void print_profile_assignment_case(
        const profile_assignment_case *test_case,
        const profile_assignment_stats *actual) {
    fprintf(stderr,
            "  ownership oracle %-24s fixed=%llu+%llu total=%llu max=%llu "
            "whole(T=%llu/%llu i=%llu s=%llu; M=%llu/%llu i=%llu s=%llu) "
            "arbitrary(T=%llu/%llu i=%llu s=%llu; "
            "M=%llu/%llu i=%llu s=%llu)\n",
            test_case->name,
            (unsigned long long)actual->fixed_home_misses,
            (unsigned long long)actual->fixed_peer_misses,
            (unsigned long long)actual->fixed_total_misses,
            (unsigned long long)actual->fixed_max_tier_misses,
            (unsigned long long)actual->whole_total_first.
                selected_total_misses,
            (unsigned long long)actual->whole_total_first.
                selected_max_tier_misses,
            (unsigned long long)actual->whole_total_first.improved_calls,
            (unsigned long long)actual->whole_total_first.
                primary_misses_saved,
            (unsigned long long)actual->whole_max_first.
                selected_total_misses,
            (unsigned long long)actual->whole_max_first.
                selected_max_tier_misses,
            (unsigned long long)actual->whole_max_first.improved_calls,
            (unsigned long long)actual->whole_max_first.
                primary_misses_saved,
            (unsigned long long)actual->arbitrary_total_first.
                selected_total_misses,
            (unsigned long long)actual->arbitrary_total_first.
                selected_max_tier_misses,
            (unsigned long long)actual->arbitrary_total_first.improved_calls,
            (unsigned long long)actual->arbitrary_total_first.
                primary_misses_saved,
            (unsigned long long)actual->arbitrary_max_first.
                selected_total_misses,
            (unsigned long long)actual->arbitrary_max_first.
                selected_max_tier_misses,
            (unsigned long long)actual->arbitrary_max_first.improved_calls,
            (unsigned long long)actual->arbitrary_max_first.
                primary_misses_saved);
}

/* Exact pre-prepare cache states for the fixed split, the exact whole-half
 * alternative, and the exhaustive balanced-3/3 oracle.  Profiling is off
 * while each state is seeded, so every snapshot contains exactly one probe.
 * H2D deltas prove the simulator remains observational: production still
 * executes the fixed original-rank assignment. */
static int run_assignment_profile_semantics(const int devices[2]) {
    enum {
        PROFILE_EXPERTS = 16,
        PROFILE_SELECTED = 6,
        PROFILE_GATE_BYTES = 64,
        PROFILE_DOWN_BYTES = 96,
        PROFILE_MODEL_BYTES = 4096,
    };
    static const int32_t probe[PROFILE_SELECTED] = {0, 1, 2, 3, 4, 5};
    static const profile_assignment_case cases[] = {
        {
            .name = "fixed tie",
            .seed_calls = 1,
            .seed = {{0, 1, 2, 3, 4, 5}},
            .fixed_home_uploads = 0,
            .fixed_peer_uploads = 0,
            .expected = {
                .samples = 1,
                .whole_total_first = {0, 0, 0, 0},
                .whole_max_first = {0, 0, 0, 0},
                .arbitrary_total_first = {0, 0, 0, 0},
                .arbitrary_max_first = {0, 0, 0, 0},
            },
        },
        {
            .name = "whole-half swap",
            .seed_calls = 1,
            .seed = {{3, 4, 5, 0, 1, 2}},
            .fixed_home_uploads = 3,
            .fixed_peer_uploads = 3,
            .expected = {
                .samples = 1,
                .fixed_home_misses = 3,
                .fixed_peer_misses = 3,
                .fixed_total_misses = 6,
                .fixed_max_tier_misses = 3,
                .whole_total_first = {0, 0, 1, 6},
                .whole_max_first = {0, 0, 1, 3},
                .arbitrary_total_first = {0, 0, 1, 6},
                .arbitrary_max_first = {0, 0, 1, 3},
            },
        },
        {
            .name = "interleaved arbitrary",
            .seed_calls = 1,
            .seed = {{0, 1, 3, 2, 4, 5}},
            .fixed_home_uploads = 1,
            .fixed_peer_uploads = 1,
            .expected = {
                .samples = 1,
                .fixed_home_misses = 1,
                .fixed_peer_misses = 1,
                .fixed_total_misses = 2,
                .fixed_max_tier_misses = 1,
                .whole_total_first = {2, 1, 0, 0},
                .whole_max_first = {2, 1, 0, 0},
                .arbitrary_total_first = {0, 0, 1, 2},
                .arbitrary_max_first = {0, 0, 1, 1},
            },
        },
        {
            .name = "total-vs-critical",
            .seed_calls = 2,
            .seed = {
                {0, 6, 7, 0, 1, 2},
                {8, 9, 10, 3, 11, 12},
            },
            .fixed_home_uploads = 2,
            .fixed_peer_uploads = 2,
            .expected = {
                .samples = 1,
                .fixed_home_misses = 2,
                .fixed_peer_misses = 2,
                .fixed_total_misses = 4,
                .fixed_max_tier_misses = 2,
                .whole_total_first = {3, 3, 1, 1},
                .whole_max_first = {4, 2, 0, 0},
                .arbitrary_total_first = {2, 2, 1, 2},
                .arbitrary_max_first = {2, 2, 1, 0},
            },
        },
    };
    const uint64_t slot_bytes =
        2u * PROFILE_GATE_BYTES + PROFILE_DOWN_BYTES;
    unsigned char *model = mmap(NULL, PROFILE_MODEL_BYTES,
                                PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(model != MAP_FAILED, "map ownership profile fixture");
    for (uint32_t i = 0; i < PROFILE_MODEL_BYTES; i++) {
        model[i] = model_byte(i);
    }

    ds4_gpu_stream_expert_table table;
    memset(&table, 0, sizeof(table));
    table.model_map = model;
    table.model_size = PROFILE_MODEL_BYTES;
    table.layer = 4u;
    table.n_total_expert = PROFILE_EXPERTS;
    table.gate_offset = 0;
    table.up_offset = PROFILE_EXPERTS * PROFILE_GATE_BYTES;
    table.down_offset = 2u * PROFILE_EXPERTS * PROFILE_GATE_BYTES;
    table.gate_expert_bytes = PROFILE_GATE_BYTES;
    table.down_expert_bytes = PROFILE_DOWN_BYTES;

    ds4_gpu_tensor selected;
    memset(&selected, 0, sizeof(selected));
    selected.device_id = -1;
    CHECK(ds4_gpu_tensor_alloc_on(
                  &selected, 0, PROFILE_SELECTED * sizeof(int32_t)) == 0,
          "allocate ownership profile selected IDs");

    const char *old_profile = getenv("DS4_ROCM_CPU_MOE_PROFILE");
    char *old_profile_copy = old_profile ? strdup(old_profile) : NULL;
    CHECK(!old_profile || old_profile_copy,
          "save ownership profile environment setting");
    for (uint32_t case_index = 0;
         case_index < sizeof(cases) / sizeof(cases[0]); case_index++) {
        const profile_assignment_case *test_case = &cases[case_index];
        CHECK(unsetenv("DS4_ROCM_CPU_MOE_PROFILE") == 0,
              "disable ownership profile while seeding cache state");
        CHECK(profile_fixture_configure(
                      &table, slot_bytes, PROFILE_EXPERTS) == 0,
              "configure ownership profile expert source");
        for (uint32_t seed = 0; seed < test_case->seed_calls; seed++) {
            CHECK(hipSetDevice(devices[0]) == hipSuccess &&
                      hipMemcpy(selected.ptr, test_case->seed[seed],
                                PROFILE_SELECTED * sizeof(int32_t),
                                hipMemcpyHostToDevice) == hipSuccess,
                  "upload ownership profile cache seed");
            CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                          &table, &selected, 1u, PROFILE_SELECTED, 0, 1),
                  "seed ownership profile cache state");
        }

        profile_assignment_stats actual;
        CHECK(read_profile_assignment(&actual) && actual.samples == 0,
              "ownership simulator is opt-in only");
        uint64_t misses_before[2] = {0, 0};
        uint64_t h2d_before[2] = {0, 0};
        uint64_t misses_after[2] = {0, 0};
        uint64_t h2d_after[2] = {0, 0};
        for (int tier = 0; tier < 2; tier++) {
            CHECK(read_stats(tier, NULL, &misses_before[tier],
                             &h2d_before[tier], NULL),
                  "read ownership profile pre-probe cache stats");
        }
        CHECK(setenv("DS4_ROCM_CPU_MOE_PROFILE", "1", 1) == 0,
              "enable ownership profile probe");
        CHECK(hipSetDevice(devices[0]) == hipSuccess &&
                  hipMemcpy(selected.ptr, probe, sizeof(probe),
                            hipMemcpyHostToDevice) == hipSuccess,
              "upload ownership profile probe");
        CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                      &table, &selected, 1u, PROFILE_SELECTED, 0, 1),
              "run ownership profile probe");
        for (int tier = 0; tier < 2; tier++) {
            CHECK(read_stats(tier, NULL, &misses_after[tier],
                             &h2d_after[tier], NULL),
                  "read ownership profile post-probe cache stats");
        }
        CHECK(misses_after[0] - misses_before[0] ==
                  test_case->fixed_home_uploads &&
              misses_after[1] - misses_before[1] ==
                  test_case->fixed_peer_uploads &&
              h2d_after[0] - h2d_before[0] ==
                  test_case->fixed_home_uploads * slot_bytes &&
              h2d_after[1] - h2d_before[1] ==
                  test_case->fixed_peer_uploads * slot_bytes,
              "simulator leaves production fixed ownership unchanged");
        CHECK(read_profile_assignment(&actual),
              "read ownership profile exact oracle");
        print_profile_assignment_case(test_case, &actual);
        CHECK(memcmp(&actual, &test_case->expected, sizeof(actual)) == 0,
              test_case->name);

        CHECK(ds4_gpu_set_moe_expert_source(
                      DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
              "release ownership profile expert source");
        CHECK(read_profile_assignment(&actual) && actual.samples == 0,
              "ownership profile counters reset on source release");
    }

    if (old_profile_copy) {
        CHECK(setenv("DS4_ROCM_CPU_MOE_PROFILE",
                     old_profile_copy, 1) == 0,
              "restore ownership profile environment setting");
    } else {
        CHECK(unsetenv("DS4_ROCM_CPU_MOE_PROFILE") == 0,
              "restore disabled ownership profile setting");
    }
    free(old_profile_copy);
    ds4_gpu_tensor_free_in_place(&selected);
    CHECK(munmap(model, PROFILE_MODEL_BYTES) == 0,
          "unmap ownership profile fixture");
    fprintf(stderr,
            "  opt-in ownership simulator fixed, whole-half, exhaustive "
            "balanced-3/3, objective-order, and policy-neutral oracles\n");
    return 0;
}

/* Exact cache-state oracle for the opt-in cross-tier profiler.  The first
 * route leaves disjoint tier caches, the second swaps the assigned halves so
 * every miss is already resident on the other tier, and the third observes
 * the now-duplicated warm set.  Releasing and rebuilding the source proves
 * profile state is lifecycle-owned rather than process-global residue. */
static int run_cross_tier_profile_semantics(const int devices[2]) {
    enum {
        PROFILE_EXPERTS = 16,
        PROFILE_SELECTED_TOO_MANY = PROFILE_EXPERTS + 1,
        PROFILE_GATE_BYTES = 64,
        PROFILE_DOWN_BYTES = 96,
        PROFILE_MODEL_BYTES = 4096,
    };
    const uint64_t slot_bytes =
        2u * PROFILE_GATE_BYTES + PROFILE_DOWN_BYTES;
    unsigned char *model = mmap(NULL, PROFILE_MODEL_BYTES,
                                PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(model != MAP_FAILED, "map profile expert fixture");
    for (uint32_t i = 0; i < PROFILE_MODEL_BYTES; i++) {
        model[i] = model_byte(i);
    }

    ds4_gpu_stream_expert_table table;
    memset(&table, 0, sizeof(table));
    table.model_map = model;
    table.model_size = PROFILE_MODEL_BYTES;
    table.layer = 3u;
    table.n_total_expert = PROFILE_EXPERTS;
    table.gate_offset = 0;
    table.up_offset = PROFILE_EXPERTS * PROFILE_GATE_BYTES;
    table.down_offset = 2u * PROFILE_EXPERTS * PROFILE_GATE_BYTES;
    table.gate_expert_bytes = PROFILE_GATE_BYTES;
    table.down_expert_bytes = PROFILE_DOWN_BYTES;

    ds4_gpu_tensor selected;
    memset(&selected, 0, sizeof(selected));
    selected.device_id = -1;
    CHECK(ds4_gpu_tensor_alloc_on(
                  &selected, 0,
                  PROFILE_SELECTED_TOO_MANY * sizeof(int32_t)) == 0,
          "allocate profile selected IDs");
    const int32_t disjoint[PROFILE_EXPERTS] = {
         0,  1,  2,  3,  4,  5,  6,  7,
         8,  9, 10, 11, 12, 13, 14, 15,
    };
    const int32_t swapped[PROFILE_EXPERTS] = {
         8,  9, 10, 11, 12, 13, 14, 15,
         0,  1,  2,  3,  4,  5,  6,  7,
    };
    int32_t too_many[PROFILE_SELECTED_TOO_MANY];
    for (uint32_t i = 0; i < PROFILE_SELECTED_TOO_MANY; i++) {
        too_many[i] = (int32_t)(i % PROFILE_EXPERTS);
    }

    const char *old_profile = getenv("DS4_ROCM_CPU_MOE_PROFILE");
    char *old_profile_copy = old_profile ? strdup(old_profile) : NULL;
    CHECK(!old_profile || old_profile_copy,
          "save existing CPU MoE profile setting");
    CHECK(unsetenv("DS4_ROCM_CPU_MOE_PROFILE") == 0,
          "disable profile for opt-in guard");
    CHECK(profile_fixture_configure(
                  &table, slot_bytes, PROFILE_EXPERTS) == 0,
          "configure profile opt-in guard fixture");
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
              hipMemcpy(selected.ptr, disjoint, sizeof(disjoint),
                        hipMemcpyHostToDevice) == hipSuccess,
          "upload unprofiled selected IDs");
    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1u, PROFILE_EXPERTS, 0, 1),
          "prepare with profiling disabled");
    profile_rank_stats rank_stats;
    profile_resident_stats resident;
    CHECK(read_profile_rank(0, &rank_stats) && rank_stats.samples == 0,
          "profile rank counters are opt-in only");
    CHECK(read_profile_resident(&resident) && resident.samples == 0,
          "profile residency counters are opt-in only");
    CHECK(ds4_gpu_set_moe_expert_source(
                  DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
          "release unprofiled expert source");

    CHECK(setenv("DS4_ROCM_CPU_MOE_PROFILE", "1", 1) == 0,
          "enable cross-tier CPU MoE profile");
    CHECK(profile_fixture_configure(
                  &table, slot_bytes, PROFILE_EXPERTS) == 0,
          "reinitialize profiled expert source");
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
              hipMemcpy(selected.ptr, too_many, sizeof(too_many),
                        hipMemcpyHostToDevice) == hipSuccess,
          "upload over-capacity combined selected IDs");
    CHECK(!ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1u,
                  PROFILE_SELECTED_TOO_MANY, 0, 1),
          "reject more than eight selected experts per tier");
    CHECK(!ds4_rocm_cpu_moe_profile_rank_debug(
                  PROFILE_EXPERTS, NULL, NULL, NULL, NULL,
                  NULL, NULL, NULL),
          "reject profile rank beyond combined coordinator capacity");
    CHECK(hipMemcpy(selected.ptr, disjoint, sizeof(disjoint),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload disjoint profiled IDs");
    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1u, PROFILE_EXPERTS, 0, 1),
          "profile cold disjoint tier caches");
    CHECK(read_profile_resident(&resident) && resident.samples == 1 &&
              resident.intersection_sum == 0 &&
              resident.intersection_max == 0 &&
              resident.intersection_final == 0 &&
              resident.union_sum == 16 && resident.union_max == 16 &&
              resident.union_final == 16 &&
              resident.duplicate_bytes_sum == 0 &&
              resident.duplicate_bytes_max == 0 &&
              resident.duplicate_bytes_final == 0,
          "profile disjoint resident union and intersection");

    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
              hipMemcpy(selected.ptr, swapped, sizeof(swapped),
                        hipMemcpyHostToDevice) == hipSuccess,
          "upload cross-tier-hit profiled IDs");
    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1u, PROFILE_EXPERTS, 0, 1),
          "profile assigned misses resident on other tier");
    CHECK(read_profile_resident(&resident) && resident.samples == 2 &&
              resident.intersection_sum == 16 &&
              resident.intersection_max == 16 &&
              resident.intersection_final == 16 &&
              resident.union_sum == 32 && resident.union_max == 16 &&
              resident.union_final == 16 &&
              resident.duplicate_bytes_sum == 16u * slot_bytes &&
              resident.duplicate_bytes_max == 16u * slot_bytes &&
              resident.duplicate_bytes_final == 16u * slot_bytes,
          "profile duplicated resident set after cross-tier misses");

    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1u, PROFILE_EXPERTS, 0, 1),
          "profile fully warm duplicated tier caches");
    CHECK(read_profile_resident(&resident) && resident.samples == 3 &&
              resident.intersection_sum == 32 &&
              resident.intersection_max == 16 &&
              resident.intersection_final == 16 &&
              resident.union_sum == 48 && resident.union_max == 16 &&
              resident.union_final == 16 &&
              resident.duplicate_bytes_sum == 32u * slot_bytes &&
              resident.duplicate_bytes_max == 16u * slot_bytes &&
              resident.duplicate_bytes_final == 16u * slot_bytes,
          "profile resident mean inputs, maxima, and final state");
    for (uint32_t rank = 0; rank < PROFILE_EXPERTS; rank++) {
        CHECK(read_profile_rank(rank, &rank_stats),
              "read profiled original-rank counters");
        CHECK(rank_stats.samples == 3 &&
                  rank_stats.assigned_hits == 1 &&
                  rank_stats.assigned_miss_other_hit == 1 &&
                  rank_stats.miss_neither == 1 &&
                  rank_stats.both == 1 &&
                  rank_stats.home_only == (rank >= 8u ? 1u : 0u) &&
                  rank_stats.peer_only == (rank < 8u ? 1u : 0u),
              "profile original-rank cache-state partition semantics");
    }
    fprintf(stderr,
            "  profile oracle: each rank samples=3 assigned_hit=1 "
            "assigned_miss_other_hit=1 miss_neither=1; resident "
            "intersection mean=%.2f max=16 final=16, union "
            "mean=16.00 max=16 final=16, duplicate_bytes "
            "mean=%.2f max=%llu final=%llu\n",
            (double)resident.intersection_sum /
                (double)resident.samples,
            (double)resident.duplicate_bytes_sum /
                (double)resident.samples,
            (unsigned long long)resident.duplicate_bytes_max,
            (unsigned long long)resident.duplicate_bytes_final);

    CHECK(hipSetDevice(devices[1]) == hipSuccess,
          "switch device before profiled source release");
    CHECK(ds4_gpu_set_moe_expert_source(
                  DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
          "release profiled expert source");
    for (uint32_t rank = 0; rank < PROFILE_EXPERTS; rank++) {
        CHECK(read_profile_rank(rank, &rank_stats) &&
                  rank_stats.samples == 0 &&
                  rank_stats.assigned_hits == 0 &&
                  rank_stats.assigned_miss_other_hit == 0 &&
                  rank_stats.miss_neither == 0 && rank_stats.both == 0 &&
                  rank_stats.home_only == 0 && rank_stats.peer_only == 0,
              "profile rank counters reset on source release");
    }
    CHECK(read_profile_resident(&resident) && resident.samples == 0 &&
              resident.intersection_sum == 0 && resident.union_sum == 0 &&
              resident.duplicate_bytes_sum == 0,
          "profile residency counters reset on source release");

    CHECK(profile_fixture_configure(
                  &table, slot_bytes, PROFILE_EXPERTS) == 0,
          "reinitialize profile source after counter reset");
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
              hipMemcpy(selected.ptr, disjoint, sizeof(disjoint),
                        hipMemcpyHostToDevice) == hipSuccess,
          "upload cold IDs after profile reinitialization");
    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1u, PROFILE_EXPERTS, 0, 1),
          "profile cold caches after source reinitialization");
    CHECK(read_profile_rank(0, &rank_stats) &&
              rank_stats.samples == 1 && rank_stats.assigned_hits == 0 &&
              rank_stats.assigned_miss_other_hit == 0 &&
              rank_stats.miss_neither == 1,
          "profile reinitialization starts from clean rank counters");
    CHECK(read_profile_resident(&resident) && resident.samples == 1 &&
              resident.intersection_final == 0 &&
              resident.union_final == 16 &&
              resident.duplicate_bytes_final == 0,
          "profile reinitialization starts from clean resident counters");
    CHECK(ds4_gpu_set_moe_expert_source(
                  DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
          "release reinitialized profile source");

    if (old_profile_copy) {
        CHECK(setenv("DS4_ROCM_CPU_MOE_PROFILE",
                     old_profile_copy, 1) == 0,
              "restore CPU MoE profile setting");
    } else {
        CHECK(unsetenv("DS4_ROCM_CPU_MOE_PROFILE") == 0,
              "restore disabled CPU MoE profile setting");
    }
    free(old_profile_copy);
    ds4_gpu_tensor_free_in_place(&selected);
    CHECK(munmap(model, PROFILE_MODEL_BYTES) == 0,
          "unmap profile expert fixture");
    fprintf(stderr,
            "  opt-in cross-tier MoE profile rank, intersection, union, "
            "duplicate-byte, reset, and reinit semantics\n");
    return 0;
}

static void tp_tensors_reset(tp_moe_tensors *t) {
    memset(t, 0, sizeof(*t));
    t->x.device_id = -1;
    t->selected.device_id = -1;
    t->weights.device_id = -1;
    t->gate.device_id = -1;
    t->up.device_id = -1;
    t->mid.device_id = -1;
    t->down.device_id = -1;
    t->out.device_id = -1;
}

static int tp_tensors_alloc(tp_moe_tensors *t, int tier) {
    const uint64_t rows = (uint64_t)TP_TOKENS * TP_USED_EXPERT;
    tp_tensors_reset(t);
    return ds4_gpu_tensor_alloc_on(
                   &t->x, tier,
                   (uint64_t)TP_TOKENS * TP_MODEL_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->selected, tier, rows * sizeof(int32_t)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->weights, tier, rows * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->gate, tier,
                   rows * TP_FFN_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->up, tier,
                   rows * TP_FFN_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->mid, tier,
                   rows * TP_FFN_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->down, tier,
                   rows * TP_MODEL_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->out, tier,
                   (uint64_t)TP_TOKENS * TP_MODEL_DIM * sizeof(float)) == 0;
}

static void tp_tensors_free(tp_moe_tensors *t) {
    ds4_gpu_tensor_free_in_place(&t->out);
    ds4_gpu_tensor_free_in_place(&t->down);
    ds4_gpu_tensor_free_in_place(&t->mid);
    ds4_gpu_tensor_free_in_place(&t->up);
    ds4_gpu_tensor_free_in_place(&t->gate);
    ds4_gpu_tensor_free_in_place(&t->weights);
    ds4_gpu_tensor_free_in_place(&t->selected);
    ds4_gpu_tensor_free_in_place(&t->x);
}

static int tp_decode_tensors_alloc(
        tp_moe_tensors *t, int tier, uint32_t n_expert) {
    const uint64_t rows = n_expert;
    tp_tensors_reset(t);
    return ds4_gpu_tensor_alloc_on(
                   &t->x, tier, TP_MODEL_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->selected, tier, rows * sizeof(int32_t)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->weights, tier, rows * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->gate, tier,
                   rows * TP_FFN_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->up, tier,
                   rows * TP_FFN_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->mid, tier,
                   rows * TP_FFN_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->down, tier,
                   rows * TP_MODEL_DIM * sizeof(float)) == 0 &&
           ds4_gpu_tensor_alloc_on(
                   &t->out, tier, TP_MODEL_DIM * sizeof(float)) == 0;
}

static int tp_decode_upload_inputs(
        tp_moe_tensors *t,
        int physical_device,
        const float *x,
        const int32_t *selected,
        const float *weights,
        uint32_t n_expert) {
    return hipSetDevice(physical_device) == hipSuccess &&
           hipMemcpy(t->x.ptr, x, TP_MODEL_DIM * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(t->selected.ptr, selected,
                     n_expert * sizeof(int32_t),
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(t->weights.ptr, weights,
                     n_expert * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess;
}

static int tp_decode_launch(
        tp_moe_tensors *t,
        const ds4_gpu_stream_expert_table *table,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_row_bytes,
        uint64_t down_row_bytes,
        uint32_t n_expert) {
    return ds4_gpu_routed_moe_one_tensor(
            &t->out, &t->gate, &t->up, &t->mid, &t->down,
            table->model_map, table->model_size,
            table->gate_offset, table->up_offset, table->down_offset,
            gate_type, down_type,
            table->gate_expert_bytes, gate_row_bytes,
            table->down_expert_bytes, down_row_bytes,
            TP_MODEL_DIM, TP_FFN_DIM, TP_MODEL_DIM,
            &t->selected, &t->weights,
            table->n_total_expert, n_expert, 7.0f, &t->x, NULL,
            table->layer, false);
}

static int tp_decode_launch_with_routes(
        tp_moe_tensors *t,
        const ds4_gpu_stream_expert_table *table,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_row_bytes,
        uint64_t down_row_bytes,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_expert) {
    return ds4_gpu_routed_moe_one_tensor(
            &t->out, &t->gate, &t->up, &t->mid, &t->down,
            table->model_map, table->model_size,
            table->gate_offset, table->up_offset, table->down_offset,
            gate_type, down_type,
            table->gate_expert_bytes, gate_row_bytes,
            table->down_expert_bytes, down_row_bytes,
            TP_MODEL_DIM, TP_FFN_DIM, TP_MODEL_DIM,
            selected, weights,
            table->n_total_expert, n_expert, 7.0f, &t->x, NULL,
            table->layer, false);
}

static int tp_read_decode_output(
        const tp_moe_tensors *t, int physical_device, float *out) {
    return hipSetDevice(physical_device) == hipSuccess &&
           hipMemcpy(out, t->out.ptr, TP_MODEL_DIM * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess;
}

static int tp_compare_decode_output(
        const float *got, const float *want, const char *label) {
    float max_error = 0.0f;
    uint32_t nonzero = 0;
    for (uint32_t i = 0; i < TP_MODEL_DIM; i++) {
        const float error = fabsf(got[i] - want[i]);
        if (!isfinite(got[i]) || !isfinite(want[i])) {
            fprintf(stderr, "FAIL: %s non-finite output at %u (%g vs %g)\n",
                    label, i, got[i], want[i]);
            return 0;
        }
        if (error > max_error) max_error = error;
        if (want[i] != 0.0f) nonzero++;
    }
    if (memcmp(got, want, TP_MODEL_DIM * sizeof(float)) != 0) {
        uint32_t first = 0;
        while (first < TP_MODEL_DIM &&
               memcmp(got + first, want + first, sizeof(float)) == 0) {
            first++;
        }
        fprintf(stderr,
                "FAIL: %s is not bit-exact (first=%u got=%a want=%a "
                "max_error=%g)\n",
                label, first, got[first], want[first], max_error);
        return 0;
    }
    if (nonzero == 0u) {
        fprintf(stderr, "FAIL: %s produced an all-zero oracle\n", label);
        return 0;
    }
    return 1;
}

static int run_cache_assignment_combine_mask_oracle(
        const int devices[2]) {
    enum { RANKS = 6, SLOTS = 3 };
    ds4_gpu_tensor home = {0};
    ds4_gpu_tensor peer = {0};
    ds4_gpu_tensor selected = {0};
    ds4_gpu_tensor out = {0};
    home.device_id = peer.device_id = selected.device_id = out.device_id = -1;
    const uint64_t slot_bytes =
        (uint64_t)SLOTS * TP_MODEL_DIM * sizeof(float);
    CHECK(ds4_gpu_tensor_alloc_on(&home, 0, slot_bytes) == 0 &&
              ds4_gpu_tensor_alloc_on(&peer, 0, slot_bytes) == 0 &&
              ds4_gpu_tensor_alloc_on(
                  &selected, 0, RANKS * sizeof(int32_t)) == 0 &&
              ds4_gpu_tensor_alloc_on(
                  &out, 0, TP_MODEL_DIM * sizeof(float)) == 0,
          "allocate exhaustive assignment combine oracle tensors");

    int32_t selected_host[RANKS] = {0, 1, 2, 3, 4, 5};
    float original[RANKS][TP_MODEL_DIM];
    for (uint32_t rank = 0; rank < RANKS; rank++) {
        for (uint32_t col = 0; col < TP_MODEL_DIM; col++) {
            const uint32_t bits = tp_mix32(
                0x9e3779b9u * (rank + 1u) + col);
            original[rank][col] =
                (float)((int32_t)(bits % 4093u) - 2046) /
                (float)(257u + 31u * rank);
        }
    }
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
              hipMemcpy(selected.ptr, selected_host,
                        sizeof(selected_host),
                        hipMemcpyHostToDevice) == hipSuccess,
          "upload exhaustive assignment selected ranks");

    uint32_t masks_tested = 0;
    for (uint32_t mask = 0; mask < (1u << RANKS); mask++) {
        if (__builtin_popcount(mask) != SLOTS) continue;
        float home_host[SLOTS][TP_MODEL_DIM];
        float peer_host[SLOTS][TP_MODEL_DIM];
        uint32_t home_slot = 0;
        uint32_t peer_slot = 0;
        for (uint32_t rank = 0; rank < RANKS; rank++) {
            float (*dst)[TP_MODEL_DIM] = (mask & (1u << rank))
                ? home_host : peer_host;
            uint32_t *slot = (mask & (1u << rank))
                ? &home_slot : &peer_slot;
            memcpy(dst[(*slot)++], original[rank],
                   TP_MODEL_DIM * sizeof(float));
        }
        CHECK(home_slot == SLOTS && peer_slot == SLOTS &&
                  hipMemcpy(home.ptr, home_host, sizeof(home_host),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(peer.ptr, peer_host, sizeof(peer_host),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  ds4_gpu_routed_moe_cache_assigned_combine_tensor(
                      &out, &home, &peer, &selected, mask,
                      TP_MODEL_DIM),
              "launch exhaustive assignment combine mask");
        float actual[TP_MODEL_DIM];
        float expected[TP_MODEL_DIM];
        CHECK(hipMemcpy(actual, out.ptr, sizeof(actual),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "read exhaustive assignment combine output");
        for (uint32_t col = 0; col < TP_MODEL_DIM; col++) {
            volatile float first = 0.0f;
            volatile float second = 0.0f;
            first = first + original[0][col];
            first = first + original[1][col];
            first = first + original[2][col];
            second = second + original[3][col];
            second = second + original[4][col];
            second = second + original[5][col];
            expected[col] = (float)first + (float)second;
        }
        CHECK(memcmp(actual, expected, sizeof(actual)) == 0,
              "all balanced masks restore the exact fixed-half tree");
        masks_tested++;
    }
    CHECK(masks_tested == 20u,
          "enumerate all C(6,3) assignment masks");

    float sentinel[TP_MODEL_DIM];
    float unchanged[TP_MODEL_DIM];
    for (uint32_t col = 0; col < TP_MODEL_DIM; col++) {
        sentinel[col] = (float)col - 73.25f;
    }
    CHECK(hipMemcpy(out.ptr, sentinel, sizeof(sentinel),
                    hipMemcpyHostToDevice) == hipSuccess &&
              !ds4_gpu_routed_moe_cache_assigned_combine_tensor(
                  &out, &home, &peer, &selected, 0x03u,
                  TP_MODEL_DIM) &&
              hipMemcpy(unchanged, out.ptr, sizeof(unchanged),
                        hipMemcpyDeviceToHost) == hipSuccess &&
              memcmp(unchanged, sentinel, sizeof(sentinel)) == 0,
          "invalid unbalanced mask fails without modifying output");

    ds4_gpu_tensor_free_in_place(&out);
    ds4_gpu_tensor_free_in_place(&selected);
    ds4_gpu_tensor_free_in_place(&peer);
    ds4_gpu_tensor_free_in_place(&home);
    fprintf(stderr,
            "  exact cache-assignment combine mapping for all 20 balanced "
            "masks plus invalid-mask no-write\n");
    return 0;
}

static int tp_verify_exec_mode(
        int tier, int physical_device, int expect_slot_ptrs) {
    int uses_slot_ptrs = -1;
    void *slot_ptr_table = (void *)(uintptr_t)1u;
    CHECK(ds4_rocm_cpu_moe_offload_exec_debug(
                  tier, &uses_slot_ptrs, &slot_ptr_table),
          "CPU MoE execution descriptor debug entry");
    CHECK(uses_slot_ptrs == expect_slot_ptrs,
          "CPU MoE execution descriptor mode");
    if (expect_slot_ptrs) {
        hipPointerAttribute_t attr;
        memset(&attr, 0, sizeof(attr));
        CHECK(slot_ptr_table != NULL &&
                  hipPointerGetAttributes(&attr, slot_ptr_table) == hipSuccess &&
                  attr.type == hipMemoryTypeDevice &&
                  attr.device == physical_device,
              "slot pointer table belongs to the physical executor");
    } else {
        CHECK(slot_ptr_table == NULL,
              "contiguous rollback does not expose a slot pointer table");
    }
    return 0;
}

/* Keep a routed decode backlog live on one physical device, then replace
 * every persistent expert slot from the other device.  The eviction uploads
 * must wait for the victim tier's most recent routed-MoE use event, not for
 * whichever device happens to be active on the host thread.  Alternating the
 * home and victim tiers covers both physical V620s. */
static int tp_run_last_use_eviction_ordering(
        const int devices[2],
        const ds4_gpu_stream_expert_table *table,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_row_bytes,
        uint64_t down_row_bytes,
        uint64_t slot_bytes) {
    enum {
        EVICTION_SET_COUNT = 2,
        EVICTION_USED_EXPERT = 8,
        EVICTION_GLOBAL_ROUTES = 16,
        EVICTION_BACKLOG = 32,
        EVICTION_ROUNDS = 6,
    };
    static const int32_t route_ids[EVICTION_SET_COUNT]
                                         [EVICTION_USED_EXPERT] = {
        {0, 1, 2, 3, 4, 5, 6, 7},
        {8, 9, 10, 11, 12, 13, 14, 15},
    };
    static const float route_weights[EVICTION_USED_EXPERT] = {
        0.05f, 0.07f, 0.11f, 0.13f, 0.17f, 0.19f, 0.23f, 0.29f,
    };
    float x[TP_MODEL_DIM];
    for (uint32_t col = 0; col < TP_MODEL_DIM; col++) {
        const uint32_t h = tp_mix32(col + 0x6a09e667u);
        x[col] = (float)((int32_t)(h % 255u) - 127) / 448.0f;
    }

    for (int victim = 0; victim < 2; victim++) {
        const int home = victim ^ 1;
        ds4_gpu_tensor global_selected[EVICTION_SET_COUNT];
        tp_moe_tensors work[EVICTION_SET_COUNT];
        float reference[EVICTION_SET_COUNT][TP_MODEL_DIM];
        float actual[TP_MODEL_DIM];
        memset(global_selected, 0, sizeof(global_selected));
        for (int set = 0; set < EVICTION_SET_COUNT; set++) {
            global_selected[set].device_id = -1;
            tp_tensors_reset(&work[set]);
            CHECK(ds4_gpu_tensor_alloc_on(
                          &global_selected[set], home,
                          EVICTION_GLOBAL_ROUTES * sizeof(int32_t)) == 0,
                  "last-use global selected tensor");
            int32_t pair_routes[EVICTION_GLOBAL_ROUTES];
            for (uint32_t i = 0; i < EVICTION_USED_EXPERT; i++) {
                pair_routes[i] = route_ids[set][i];
                pair_routes[i + EVICTION_USED_EXPERT] =
                    route_ids[set][i];
            }
            CHECK(hipSetDevice(devices[home]) == hipSuccess &&
                      hipMemcpy(global_selected[set].ptr, pair_routes,
                                sizeof(pair_routes),
                                hipMemcpyHostToDevice) == hipSuccess,
                  "upload last-use global routes");
            CHECK(tp_decode_tensors_alloc(
                          &work[set], victim, EVICTION_USED_EXPERT),
                  "last-use routed decode tensors");
            CHECK(tp_decode_upload_inputs(
                          &work[set], devices[victim], x,
                          route_ids[set], route_weights,
                          EVICTION_USED_EXPERT),
                  "upload last-use routed decode inputs");
        }

        /* Establish bit-exact, synchronized output oracles for both disjoint
         * eight-expert working sets.  With exactly eight cache slots, changing
         * sets below necessarily replaces every slot. */
        for (int set = 0; set < EVICTION_SET_COUNT; set++) {
            CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                          table, &global_selected[set], 1u,
                          EVICTION_GLOBAL_ROUTES, home, victim),
                  "prepare last-use oracle experts");
            CHECK(ds4_gpu_set_current_device(victim) == 0 &&
                      tp_decode_launch(
                          &work[set], table, gate_type, down_type,
                          gate_row_bytes,
                          down_row_bytes, EVICTION_USED_EXPERT),
                  "launch last-use oracle decode");
            CHECK(tp_verify_exec_mode(
                          victim, devices[victim], 1) == 0,
                  "last-use oracle uses persistent slot pointers");
            CHECK(tp_read_decode_output(
                          &work[set], devices[victim], reference[set]),
                  "read last-use oracle decode");
            CHECK(tp_compare_decode_output(
                          reference[set], reference[set],
                          "last-use nonzero decode oracle"),
                  "last-use decode oracle is finite and nonzero");
        }

        int active = EVICTION_SET_COUNT - 1;
        for (uint32_t round = 0; round < EVICTION_ROUNDS; round++) {
            const int replacement = active ^ 1;

            /* Re-arm the eager descriptor before each launch.  Readback is
             * on the home device, so it does not synchronize this victim's
             * default stream.  The resulting decode calls form a real queue
             * of slot consumers on the victim GPU. */
            for (uint32_t queued = 0; queued < EVICTION_BACKLOG; queued++) {
                CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                              table, &global_selected[active], 1u,
                              EVICTION_GLOBAL_ROUTES, home, victim),
                      "re-arm last-use backlog descriptor");
                CHECK(ds4_gpu_set_current_device(victim) == 0 &&
                          tp_decode_launch(
                                  &work[active], table, gate_type, down_type,
                                  gate_row_bytes, down_row_bytes,
                              EVICTION_USED_EXPERT),
                      "queue last-use routed decode backlog");
            }

            uint64_t misses_before[2] = {0, 0};
            uint64_t h2d_before[2] = {0, 0};
            uint32_t resident_before[2] = {0, 0};
            for (int tier = 0; tier < 2; tier++) {
                CHECK(read_stats(tier, NULL, &misses_before[tier],
                                 &h2d_before[tier],
                                 &resident_before[tier]),
                      "read pre-eviction last-use stats");
                CHECK(resident_before[tier] == EVICTION_USED_EXPERT,
                      "forced-small cache is full before last-use eviction");
            }

            CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                          table, &global_selected[replacement], 1u,
                          EVICTION_GLOBAL_ROUTES, home, victim),
                  "replace live last-use expert slots");
            for (int tier = 0; tier < 2; tier++) {
                uint64_t misses_after = 0;
                uint64_t h2d_after = 0;
                uint32_t resident_after = 0;
                CHECK(read_stats(tier, NULL, &misses_after, &h2d_after,
                                 &resident_after),
                      "read post-eviction last-use stats");
                CHECK(misses_after == misses_before[tier] +
                                           EVICTION_USED_EXPERT &&
                          h2d_after == h2d_before[tier] +
                                           EVICTION_USED_EXPERT * slot_bytes &&
                          resident_after == EVICTION_USED_EXPERT,
                      "last-use transition replaced all eight cache slots");
            }

            /* prepare_selected returns only after the replacement uploads.
             * Therefore this read observes the output produced while those
             * same slots were live and catches premature overwrite. */
            CHECK(tp_read_decode_output(
                          &work[active], devices[victim], actual),
                  "read eviction-ordered routed decode output");
            CHECK(tp_compare_decode_output(
                          actual, reference[active],
                          victim == 0
                              ? "GPU0 last-use eviction ordering"
                              : "GPU1 last-use eviction ordering"),
                  "eviction waited for routed slot consumers");
            active = replacement;
        }

        CHECK(hipSetDevice(devices[home]) == hipSuccess,
              "switch device before last-use tensor cleanup");
        for (int set = EVICTION_SET_COUNT - 1; set >= 0; set--) {
            tp_tensors_free(&work[set]);
            ds4_gpu_tensor_free_in_place(&global_selected[set]);
        }
        fprintf(stderr,
                "  tier %d last-use event ordered %u full-cache evictions "
                "after %u queued decodes each\n",
                victim, (unsigned)EVICTION_ROUNDS,
                (unsigned)EVICTION_BACKLOG);
    }
    return 0;
}

static int tp_upload_inputs(tp_moe_tensors *t, int physical_device,
                            const float *x, const int32_t *selected,
                            const float *weights) {
    const uint64_t route_count =
        (uint64_t)TP_TOKENS * TP_USED_EXPERT;
    return hipSetDevice(physical_device) == hipSuccess &&
           hipMemcpy(t->x.ptr, x,
                     (size_t)TP_TOKENS * TP_MODEL_DIM * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(t->selected.ptr, selected,
                     (size_t)route_count * sizeof(int32_t),
                     hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(t->weights.ptr, weights,
                     (size_t)route_count * sizeof(float),
                     hipMemcpyHostToDevice) == hipSuccess;
}

static int tp_launch_full(
        tp_moe_tensors *t, const ds4_gpu_stream_expert_table *table,
        uint64_t gate_row_bytes, uint64_t down_row_bytes) {
    bool mid_is_f16 = true;
    const int ok = ds4_gpu_routed_moe_batch_tensor(
            &t->out, &t->gate, &t->up, &t->mid, &t->down,
            table->model_map, table->model_size,
            table->gate_offset, table->up_offset, table->down_offset,
            TP_MXFP4_TYPE, TP_MXFP4_TYPE,
            table->gate_expert_bytes, gate_row_bytes,
            table->down_expert_bytes, down_row_bytes,
            TP_MODEL_DIM, TP_FFN_DIM, TP_MODEL_DIM,
            &t->selected, &t->weights,
            TP_TOTAL_EXPERT, TP_USED_EXPERT, 7.0f, &t->x,
            table->layer, TP_TOKENS, &mid_is_f16, false);
    return ok && !mid_is_f16;
}

static int tp_launch_owned(
        tp_moe_tensors *t, const ds4_gpu_stream_expert_table *table,
        uint64_t gate_row_bytes, uint64_t down_row_bytes,
        uint32_t expert_base, uint32_t expert_count) {
    bool mid_is_f16 = true;
    const int ok = ds4_gpu_routed_moe_batch_owned_tensor(
            &t->out, &t->gate, &t->up, &t->mid, &t->down,
            table->model_map, table->model_size,
            table->gate_offset, table->up_offset, table->down_offset,
            TP_MXFP4_TYPE, TP_MXFP4_TYPE,
            table->gate_expert_bytes, gate_row_bytes,
            table->down_expert_bytes, down_row_bytes,
            TP_MODEL_DIM, TP_FFN_DIM, TP_MODEL_DIM,
            &t->selected, &t->weights,
            TP_TOTAL_EXPERT, TP_USED_EXPERT,
            expert_base, expert_count, 7.0f, &t->x,
            table->layer, TP_TOKENS, &mid_is_f16);
    if (!ok || mid_is_f16) {
        fprintf(stderr,
                "owned fixture call result ok=%d mid_is_f16=%d base=%u count=%u\n",
                ok, (int)mid_is_f16, expert_base, expert_count);
    }
    return ok && !mid_is_f16;
}

static void tp_borrow_view(
        ds4_gpu_tensor *view,
        const ds4_gpu_tensor *base,
        uint64_t offset,
        uint64_t bytes) {
    memset(view, 0, sizeof(*view));
    view->ptr = (char *)base->ptr + offset;
    view->bytes = bytes;
    view->device_id = base->device_id;
}

/* Exercise the engine's exact cache-aware decode contract against the old
 * fixed split.  Distinct per-rank weights make an ID-only reorder fail.  This
 * helper runs once with locked RAM/Q2 and once with explicit SSD/IQ2 in the
 * enclosing fixture. */
static int run_cache_aware_assignment_decode(
        const int devices[2],
        const ds4_gpu_stream_expert_table *table,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_row_bytes,
        uint64_t down_row_bytes,
        uint64_t slot_bytes) {
    enum { RANKS = 6, FLUSH_RANKS = 16 };
    static const int32_t probes[2][RANKS] = {
        {0, 1, 2, 3, 4, 5},
        {0, -1, 1, 2, -1, 3},
    };
    static const int32_t seeds[2][RANKS] = {
        {0, 1, 3, 2, 4, 5},
        {0, 8, 2, 1, 9, 3},
    };
    static const uint32_t home_ranks[3] = {0, 1, 3};
    static const uint32_t peer_ranks[3] = {2, 4, 5};
    static const int32_t flush_ids[FLUSH_RANKS] = {
         6,  7,  8,  9, 10, 11, 12, 13,
         6,  7,  8,  9, 10, 11, 12, 13,
    };
    const float weights[RANKS] = {
        0.03125f, 0.078125f, 0.140625f,
        0.21875f, 0.328125f, 0.46875f,
    };
    float x[TP_MODEL_DIM];
    for (uint32_t col = 0; col < TP_MODEL_DIM; col++) {
        const uint32_t h = tp_mix32(col + 0x51ed270bu);
        x[col] = (float)((int32_t)(h % 255u) - 127) / 640.0f;
    }

    tp_moe_tensors home, peer;
    tp_tensors_reset(&home);
    tp_tensors_reset(&peer);
    CHECK(tp_decode_tensors_alloc(&home, 0, RANKS) &&
              tp_decode_tensors_alloc(&peer, 1, RANKS),
          "allocate cache-aware decode tensors on both GPUs");
    ds4_gpu_tensor staging = {0};
    ds4_gpu_tensor reference = {0};
    ds4_gpu_tensor combined[2] = {{0}, {0}};
    ds4_gpu_tensor peer_tmp = {0};
    staging.device_id = reference.device_id = peer_tmp.device_id = -1;
    combined[0].device_id = combined[1].device_id = -1;
    CHECK(ds4_gpu_tensor_alloc_on(
                  &staging, 0, FLUSH_RANKS * sizeof(int32_t)) == 0 &&
              ds4_gpu_tensor_alloc_on(
                  &reference, 0, TP_MODEL_DIM * sizeof(float)) == 0 &&
              ds4_gpu_tensor_alloc_on(
                  &combined[0], 0, TP_MODEL_DIM * sizeof(float)) == 0 &&
              ds4_gpu_tensor_alloc_on(
                  &combined[1], 0, TP_MODEL_DIM * sizeof(float)) == 0 &&
              ds4_gpu_tensor_alloc_on(
                  &peer_tmp, 0,
                  3ull * TP_MODEL_DIM * sizeof(float)) == 0,
          "allocate cache-aware reduction tensors");

    const char *old_assignment =
        getenv("DS4_ROCM_CPU_MOE_CACHE_AWARE_ASSIGNMENT");
    char *old_assignment_copy = old_assignment
        ? strdup(old_assignment) : NULL;
    CHECK(!old_assignment || old_assignment_copy,
          "save cache-aware assignment environment");

    for (uint32_t case_index = 0; case_index < 2u; case_index++) {
        float case_weights[RANKS];
        memcpy(case_weights, weights, sizeof(case_weights));
        /* A negative route is padding and contributes zero.  The zero weight
         * also keeps the legacy fixed-split oracle neutral while still
         * exercising negative-ID cache accounting and assigned-rank restore. */
        if (case_index != 0u) {
            case_weights[1] = 0.0f;
            case_weights[4] = 0.0f;
        }
        CHECK(tp_decode_upload_inputs(
                      &home, devices[0], x, probes[case_index], case_weights,
                      RANKS) &&
                  tp_decode_upload_inputs(
                      &peer, devices[1], x, probes[case_index], case_weights,
                      RANKS),
              "upload full-six cache-aware decode inputs");

        CHECK(hipSetDevice(devices[0]) == hipSuccess &&
                  hipMemcpy(staging.ptr, flush_ids, sizeof(flush_ids),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  ds4_gpu_cpu_moe_offload_prepare_selected(
                      table, &staging, 1u, FLUSH_RANKS, 0, 1),
              "flush prior assignment experts from both caches");

        CHECK(setenv("DS4_ROCM_CPU_MOE_CACHE_AWARE_ASSIGNMENT", "0", 1)
                  == 0,
              "disable cache-aware assignment for fixed oracle");
        uint64_t fixed_misses_before[2] = {0, 0};
        for (int tier = 0; tier < 2; tier++) {
            CHECK(read_stats(tier, NULL, &fixed_misses_before[tier],
                             NULL, NULL),
                  "read pre-oracle fixed miss counts");
        }
        uint32_t mask = 0;
        int assignment_active = -1;
        CHECK(ds4_gpu_cpu_moe_offload_prepare_selected_assigned(
                      table, &home.selected, 1u, RANKS, 0, 1, 0,
                      &mask, &assignment_active) &&
                  mask == 0x07u && assignment_active == 0,
              "rollback environment retains fixed 3/3 ownership");
        const uint64_t fixed_valid = case_index == 0u ? 3u : 2u;
        for (int tier = 0; tier < 2; tier++) {
            uint64_t misses_after = 0;
            CHECK(read_stats(tier, NULL, &misses_after, NULL, NULL) &&
                      misses_after ==
                          fixed_misses_before[tier] + fixed_valid,
                  "rollback fixed split has exact cache misses");
        }

        ds4_gpu_tensor home_selected, home_weights;
        ds4_gpu_tensor peer_selected, peer_weights;
        tp_borrow_view(&home_selected, &home.selected, 0,
                       3u * sizeof(int32_t));
        tp_borrow_view(&home_weights, &home.weights, 0,
                       3u * sizeof(float));
        tp_borrow_view(&peer_selected, &peer.selected,
                       3u * sizeof(int32_t), 3u * sizeof(int32_t));
        tp_borrow_view(&peer_weights, &peer.weights,
                       3u * sizeof(float), 3u * sizeof(float));
        CHECK(ds4_gpu_set_current_device(1) == 0 &&
                  tp_decode_launch_with_routes(
                      &peer, table, gate_type, down_type, gate_row_bytes,
                      down_row_bytes, &peer_selected, &peer_weights, 3u),
              "launch peer fixed reference half");
        CHECK(ds4_gpu_set_current_device(0) == 0 &&
                  tp_decode_launch_with_routes(
                      &home, table, gate_type, down_type, gate_row_bytes,
                      down_row_bytes, &home_selected, &home_weights, 3u),
              "launch home fixed reference half");
        CHECK(ds4_gpu_add_xdev_tensor(
                      &reference, &home.out, &peer.out,
                      &peer_tmp, TP_MODEL_DIM),
              "form fixed exact decode reference");

        CHECK(hipSetDevice(devices[0]) == hipSuccess &&
                  hipMemcpy(staging.ptr, flush_ids, sizeof(flush_ids),
                            hipMemcpyHostToDevice) == hipSuccess &&
                  ds4_gpu_cpu_moe_offload_prepare_selected(
                      table, &staging, 1u, FLUSH_RANKS, 0, 1),
              "evict fixed-oracle experts before assignment seed");
        CHECK(hipMemcpy(staging.ptr, seeds[case_index],
                        sizeof(seeds[case_index]),
                        hipMemcpyHostToDevice) == hipSuccess &&
                  ds4_gpu_cpu_moe_offload_prepare_selected(
                      table, &staging, 1u, RANKS, 0, 1),
              "seed interleaved cache residency");
        CHECK(setenv("DS4_ROCM_CPU_MOE_CACHE_AWARE_ASSIGNMENT", "1", 1)
                  == 0,
              "enable cache-aware assignment");

        uint64_t hits_before[2] = {0, 0};
        uint64_t misses_before[2] = {0, 0};
        uint64_t h2d_before[2] = {0, 0};
        for (int tier = 0; tier < 2; tier++) {
            CHECK(read_stats(tier, &hits_before[tier],
                             &misses_before[tier], &h2d_before[tier], NULL),
                  "read pre-assignment cache accounting");
        }

        for (uint32_t queued = 0; queued < 2u; queued++) {
            mask = 0;
            assignment_active = 0;
            CHECK(ds4_gpu_cpu_moe_offload_prepare_selected_assigned(
                          table, &home.selected, 1u, RANKS, 0, 1, 0,
                          &mask, &assignment_active) &&
                      mask == 0x0bu && assignment_active == 1,
                  "max-first assignment chooses interleaved 0x0b mask");
            if (queued == 0u) {
                const uint64_t expected_hits =
                    case_index == 0u ? 3u : 2u;
                for (int tier = 0; tier < 2; tier++) {
                    uint64_t hits_after = 0;
                    uint64_t misses_after = 0;
                    uint64_t h2d_after = 0;
                    CHECK(read_stats(tier, &hits_after, &misses_after,
                                     &h2d_after, NULL) &&
                              hits_after ==
                                  hits_before[tier] + expected_hits &&
                              misses_after == misses_before[tier] &&
                              h2d_after == h2d_before[tier],
                          "assigned resident experts are cache-only hits");
                }
            }

            CHECK(ds4_gpu_set_current_device(1) == 0 &&
                      tp_decode_launch_with_routes(
                          &peer, table, gate_type, down_type, gate_row_bytes,
                          down_row_bytes, &peer.selected, &peer.weights, 3u),
                  "launch peer cache-assigned slots");
            CHECK(ds4_gpu_set_current_device(0) == 0 &&
                      tp_decode_launch_with_routes(
                          &home, table, gate_type, down_type, gate_row_bytes,
                          down_row_bytes, &home.selected, &home.weights, 3u),
                  "launch home cache-assigned slots");

            for (int tier = 0; tier < 2; tier++) {
                int debug_active = 0;
                uint32_t debug_mask = 0;
                uint32_t rank_count = 0;
                uint32_t ranks[3] = {0, 0, 0};
                void *gathered_weights = NULL;
                const uint32_t *expected_ranks =
                    tier == 0 ? home_ranks : peer_ranks;
                CHECK(ds4_rocm_cpu_moe_assignment_debug(
                              tier, &debug_active, &debug_mask,
                              &rank_count, ranks, &gathered_weights) &&
                          debug_active == 1 && debug_mask == 0x0bu &&
                          rank_count == 3u &&
                          memcmp(ranks, expected_ranks,
                                 sizeof(ranks)) == 0,
                      "execution descriptor preserves original rank map");
                hipPointerAttribute_t attr;
                memset(&attr, 0, sizeof(attr));
                CHECK(gathered_weights != NULL &&
                          hipPointerGetAttributes(
                              &attr, gathered_weights) == hipSuccess &&
                          attr.type == hipMemoryTypeDevice &&
                          attr.device == devices[tier],
                      "gathered rank weights belong to physical executor");
            }

            CHECK(ds4_gpu_set_current_device(1) == 0 &&
                      !tp_decode_launch_with_routes(
                          &peer, table, gate_type, down_type,
                          gate_row_bytes, down_row_bytes,
                          &peer.selected, &peer.weights, 3u) &&
                      ds4_gpu_set_current_device(0) == 0 &&
                      !tp_decode_launch_with_routes(
                          &home, table, gate_type, down_type,
                          gate_row_bytes, down_row_bytes,
                          &home.selected, &home.weights, 3u),
                  "assigned execution descriptors are single-use on both GPUs");

            /* No host synchronization inside this loop.  Every ordered copy
             * overwrites the same scratch after the preceding combine has
             * consumed it; alternating outputs lets both final queues be
             * checked below. */
            for (uint32_t stress = 0; stress < 16u; stress++) {
                CHECK(ds4_gpu_tensor_copy_xdev_ordered(
                              &peer_tmp, &peer.down,
                              3ull * TP_MODEL_DIM * sizeof(float)),
                      "copy three peer assignment slots with reuse ordering");
                CHECK(ds4_gpu_routed_moe_cache_assigned_combine_tensor(
                              &combined[stress & 1u], &home.down, &peer_tmp,
                              &home.selected, mask, TP_MODEL_DIM),
                      "restore exact original-rank reduction order");
            }
        }

        float reference_out[TP_MODEL_DIM];
        float actual[TP_MODEL_DIM];
        CHECK(hipSetDevice(devices[0]) == hipSuccess &&
                  hipMemcpy(reference_out, reference.ptr,
                            sizeof(reference_out),
                            hipMemcpyDeviceToHost) == hipSuccess,
              "read fixed assignment reference");
        for (uint32_t queued = 0; queued < 2u; queued++) {
            CHECK(hipMemcpy(actual, combined[queued].ptr, sizeof(actual),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                      tp_compare_decode_output(
                          actual, reference_out,
                          case_index == 0u
                              ? "cache-aware original-rank decode"
                              : "cache-aware negative-ID decode"),
                  "cache-aware output is bit-exact to fixed split");
        }
    }

    if (old_assignment_copy) {
        CHECK(setenv("DS4_ROCM_CPU_MOE_CACHE_AWARE_ASSIGNMENT",
                     old_assignment_copy, 1) == 0,
              "restore cache-aware assignment environment");
    } else {
        CHECK(unsetenv("DS4_ROCM_CPU_MOE_CACHE_AWARE_ASSIGNMENT") == 0,
              "restore default cache-aware assignment environment");
    }
    free(old_assignment_copy);
    ds4_gpu_tensor_free_in_place(&peer_tmp);
    ds4_gpu_tensor_free_in_place(&combined[1]);
    ds4_gpu_tensor_free_in_place(&combined[0]);
    ds4_gpu_tensor_free_in_place(&reference);
    ds4_gpu_tensor_free_in_place(&staging);
    tp_tensors_free(&peer);
    tp_tensors_free(&home);
    fprintf(stderr,
            "  %s cache-aware max-first 3/3 assignment, distinct weights, "
            "negative IDs, rollback, and ordered reuse parity\n",
            gate_type == 16u
                ? (down_type == 16u ? "RAM IQ2/IQ2" : "SSD IQ2/Q2")
                : "RAM Q2/Q2");
    (void)slot_bytes;
    return 0;
}

/* Decode must consume persistent LRU slots directly.  Compare that default
 * against the explicit contiguous rollback for both the all-Q2 kernel and the
 * production DeepSeek Flash layout (IQ2_XXS gate/up with Q2_K down). */
static int run_decode_slot_ptr_parity(
        const int devices[2], uint32_t gate_type, uint32_t down_type,
        int use_ssd) {
    enum {
        DECODE_TOTAL_EXPERT = 16,
        DECODE_USED_EXPERT = 6,
        DECODE_Q2_TYPE = 10,
        DECODE_IQ2_TYPE = 16,
    };
    CHECK(sizeof(tp_block_q2_k) == 84u, "Q2_K test block layout");
    CHECK(sizeof(tp_block_iq2_xxs) == 66u,
          "IQ2_XXS test block layout");
    CHECK(gate_type == DECODE_Q2_TYPE || gate_type == DECODE_IQ2_TYPE,
          "supported decode parity gate type");
    CHECK(down_type == DECODE_Q2_TYPE || down_type == DECODE_IQ2_TYPE,
          "supported decode parity down type");

    const uint64_t gate_block_bytes = gate_type == DECODE_IQ2_TYPE
        ? sizeof(tp_block_iq2_xxs) : sizeof(tp_block_q2_k);
    const uint64_t gate_row_bytes = gate_block_bytes;
    const uint64_t gate_expert_bytes = TP_FFN_DIM * gate_row_bytes;
    const uint64_t gate_table_bytes =
        DECODE_TOTAL_EXPERT * gate_expert_bytes;
    const uint64_t down_row_bytes = down_type == DECODE_IQ2_TYPE
        ? sizeof(tp_block_iq2_xxs) : sizeof(tp_block_q2_k);
    const uint64_t down_expert_bytes = TP_MODEL_DIM * down_row_bytes;
    const uint64_t down_table_bytes =
        DECODE_TOTAL_EXPERT * down_expert_bytes;
    const uint64_t gate_offset = 0u;
    const uint64_t up_offset = tp_align_up(gate_table_bytes, 4096u);
    const uint64_t down_offset =
        tp_align_up(up_offset + gate_table_bytes, 4096u);
    const uint64_t model_size =
        tp_align_up(down_offset + down_table_bytes, 4096u);
    const uint64_t slot_bytes =
        2u * gate_expert_bytes + down_expert_bytes;

    char path[] = "/tmp/ds4-rocm-decode-moe-XXXXXX";
    int fd = -1;
    int map_flags = MAP_PRIVATE | MAP_ANONYMOUS;
    if (use_ssd) {
        fd = mkstemp(path);
        CHECK(fd >= 0, "decode SSD temporary expert file");
        CHECK(ftruncate(fd, (off_t)model_size) == 0,
              "size decode SSD temporary expert file");
        map_flags = MAP_SHARED;
    }
    unsigned char *model = mmap(NULL, (size_t)model_size,
                                PROT_READ | PROT_WRITE,
                                map_flags, fd, 0);
    CHECK(model != MAP_FAILED, "decode synthetic model map");
    if (gate_type == DECODE_IQ2_TYPE) {
        tp_fill_iq2_xxs(model + gate_offset, gate_table_bytes, 0x31415926u);
        tp_fill_iq2_xxs(model + up_offset, gate_table_bytes, 0x27182818u);
    } else {
        tp_fill_q2_k(model + gate_offset, gate_table_bytes, 0x31415926u);
        tp_fill_q2_k(model + up_offset, gate_table_bytes, 0x27182818u);
    }
    if (down_type == DECODE_IQ2_TYPE) {
        tp_fill_iq2_xxs(model + down_offset, down_table_bytes, 0xdeadbeefu);
    } else {
        tp_fill_q2_k(model + down_offset, down_table_bytes, 0xdeadbeefu);
    }

    ds4_gpu_stream_expert_table table;
    memset(&table, 0, sizeof(table));
    table.model_map = model;
    table.model_size = model_size;
    table.layer = down_type == DECODE_IQ2_TYPE
        ? 24u : (gate_type == DECODE_IQ2_TYPE ? 23u : 22u);
    table.n_total_expert = DECODE_TOTAL_EXPERT;
    table.gate_offset = gate_offset;
    table.up_offset = up_offset;
    table.down_offset = down_offset;
    table.gate_expert_bytes = gate_expert_bytes;
    table.down_expert_bytes = down_expert_bytes;

    if (use_ssd) {
        const uint64_t transient = 2ull * 1024ull * 1024ull * 1024ull;
        const uint64_t budgets[2] = {
            transient + 8u * slot_bytes,
            transient + 8u * slot_bytes,
        };
        CHECK(msync(model, (size_t)model_size, MS_SYNC) == 0,
              "flush decode SSD expert fixture");
        CHECK(ds4_gpu_set_model_fd_for_map(fd, model),
              "bind decode SSD expert fd");
        CHECK(ds4_gpu_set_moe_expert_source(
                      DS4_GPU_MOE_EXPERT_SOURCE_SSD, budgets, 2u),
              "configure decode SSD expert source");
    } else {
        ds4_gpu_set_cpu_moe_offload(
                true, 2ull * 1024ull * 1024ull * 1024ull +
                      8u * slot_bytes);
    }
    {
        const uint64_t q8_limits[2] = {
            32ull * 1024ull * 1024ull,
            48ull * 1024ull * 1024ull,
        };
        CHECK(ds4_gpu_set_moe_q8_f16_cache_limits(q8_limits, 2u),
              "configure disjoint per-tier Q8 acceleration budgets");
        CHECK(ds4_gpu_rocm_q8_f16_cache_limit_debug(0) == q8_limits[0] &&
                  ds4_gpu_rocm_q8_f16_cache_limit_debug(1) == q8_limits[1],
              "dynamic MoE Q8 caps preserve distinct tier ownership");
    }
    CHECK(ds4_gpu_moe_expert_source_register_table(&table),
          "register decode expert table");
    CHECK(ds4_gpu_moe_expert_source_finalize(),
          "finalize decode expert source");
    CHECK(mprotect(model, (size_t)model_size, PROT_NONE) == 0,
          "poison decode source mapping after finalize");

    float x[TP_MODEL_DIM];
    for (uint32_t col = 0; col < TP_MODEL_DIM; col++) {
        const uint32_t h = tp_mix32(col + 0x1234u);
        x[col] = (float)((int32_t)(h % 255u) - 127) / 512.0f;
    }
    const int32_t selected[DECODE_USED_EXPERT] = {1, 1, 3, 5, 3, 7};
    const float weights[DECODE_USED_EXPERT] = {
        0.11f, 0.13f, 0.17f, 0.19f, 0.23f, 0.29f,
    };

    CHECK(unsetenv("DS4_ROCM_CPU_MOE_SLOT_PTRS") == 0,
          "enable decode slot pointers");
    ds4_gpu_set_quality(false);
    for (int tier = 0; tier < 2; tier++) {
        tp_moe_tensors tensors;
        float pointer_out[TP_MODEL_DIM];
        float pointer_reinit_out[TP_MODEL_DIM];
        float contiguous_out[TP_MODEL_DIM];
        float pointer_quality_out[TP_MODEL_DIM];
        float contiguous_quality_out[TP_MODEL_DIM];
        uint64_t h2d_after_cold = 0;
        CHECK(tp_decode_tensors_alloc(
                      &tensors, tier, DECODE_USED_EXPERT),
              "decode parity tensors");
        CHECK(tp_decode_upload_inputs(
                      &tensors, devices[tier], x, selected, weights,
                      DECODE_USED_EXPERT),
              "upload decode parity inputs");
        CHECK(ds4_gpu_set_current_device(tier) == 0,
              "activate decode parity tier");

        CHECK(unsetenv("DS4_ROCM_CPU_MOE_SLOT_PTRS") == 0 &&
                  tp_decode_launch(
                      &tensors, &table, gate_type, down_type, gate_row_bytes,
                      down_row_bytes, DECODE_USED_EXPERT),
              "launch persistent-slot decode");
        CHECK(hipSetDevice(devices[tier ^ 1]) == hipSuccess,
              "switch active device before slot-table ownership check");
        CHECK(tp_verify_exec_mode(tier, devices[tier], 1) == 0,
              "persistent-slot descriptor ownership");
        CHECK(tp_read_decode_output(
                      &tensors, devices[tier], pointer_out),
              "read persistent-slot decode output");
        CHECK(read_stats(tier, NULL, NULL, &h2d_after_cold, NULL),
              "read decode cold H2D total");

        CHECK(setenv("DS4_ROCM_CPU_MOE_SLOT_PTRS", "0", 1) == 0 &&
                  tp_decode_launch(
                      &tensors, &table, gate_type, down_type, gate_row_bytes,
                      down_row_bytes, DECODE_USED_EXPERT),
              "launch contiguous decode rollback");
        CHECK(tp_verify_exec_mode(tier, devices[tier], 0) == 0,
              "contiguous rollback descriptor");
        CHECK(tp_read_decode_output(
                      &tensors, devices[tier], contiguous_out),
              "read contiguous decode rollback output");
        CHECK(tp_compare_decode_output(
                      pointer_out, contiguous_out,
                      gate_type == DECODE_IQ2_TYPE
                          ? "IQ2_XXS/Q2_K slot-vs-contiguous decode"
                          : "Q2_K slot-vs-contiguous decode"),
              "decode pointer-table parity");

        CHECK(unsetenv("DS4_ROCM_CPU_MOE_SLOT_PTRS") == 0 &&
                  tp_decode_launch(
                      &tensors, &table, gate_type, down_type, gate_row_bytes,
                      down_row_bytes, DECODE_USED_EXPERT),
              "reinitialize persistent-slot decode descriptor");
        CHECK(hipSetDevice(devices[tier ^ 1]) == hipSuccess,
              "switch active device before reinitialized table check");
        CHECK(tp_verify_exec_mode(tier, devices[tier], 1) == 0,
              "reinitialized slot descriptor ownership");
        CHECK(tp_read_decode_output(
                      &tensors, devices[tier], pointer_reinit_out),
              "read reinitialized persistent-slot output");
        CHECK(tp_compare_decode_output(
                      pointer_reinit_out, pointer_out,
                      "warm reinitialized slot-pointer decode"),
              "slot descriptor reinitialization parity");
        {
            uint64_t h2d_after_modes = UINT64_MAX;
            CHECK(read_stats(tier, NULL, NULL, &h2d_after_modes, NULL) &&
                      h2d_after_modes == h2d_after_cold,
                  "slot/contiguous mode switches keep experts warm");
        }

        if (gate_type == DECODE_Q2_TYPE &&
            down_type == DECODE_Q2_TYPE) {
            ds4_gpu_set_quality(true);
            CHECK(unsetenv("DS4_ROCM_CPU_MOE_SLOT_PTRS") == 0 &&
                      tp_decode_launch(
                          &tensors, &table, gate_type, down_type,
                          gate_row_bytes,
                          down_row_bytes, DECODE_USED_EXPERT),
                  "launch persistent-slot quality row decode");
            CHECK(hipSetDevice(devices[tier ^ 1]) == hipSuccess,
                  "switch active device before quality table check");
            CHECK(tp_verify_exec_mode(tier, devices[tier], 1) == 0,
                  "quality row slot descriptor");
            CHECK(tp_read_decode_output(
                          &tensors, devices[tier], pointer_quality_out),
                  "read persistent-slot quality row output");
            CHECK(setenv("DS4_ROCM_CPU_MOE_SLOT_PTRS", "0", 1) == 0 &&
                      tp_decode_launch(
                          &tensors, &table, gate_type, down_type,
                          gate_row_bytes,
                          down_row_bytes, DECODE_USED_EXPERT),
                  "launch contiguous quality row rollback");
            CHECK(tp_verify_exec_mode(tier, devices[tier], 0) == 0,
                  "quality row contiguous descriptor");
            CHECK(tp_read_decode_output(
                          &tensors, devices[tier], contiguous_quality_out),
                  "read contiguous quality row output");
            CHECK(tp_compare_decode_output(
                          pointer_quality_out, contiguous_quality_out,
                          "Q2_K quality row slot-vs-contiguous decode"),
                  "quality row pointer-table parity");
            ds4_gpu_set_quality(false);
        }
        tp_tensors_free(&tensors);
    }

    ds4_gpu_set_quality(false);
    CHECK(unsetenv("DS4_ROCM_CPU_MOE_SLOT_PTRS") == 0,
          "restore decode slot-pointer default");
    CHECK(run_cache_aware_assignment_decode(
                  devices, &table, gate_type, down_type, gate_row_bytes,
                  down_row_bytes, slot_bytes) == 0,
          "cache-aware arbitrary 3/3 decode assignment");
    CHECK(tp_run_last_use_eviction_ordering(
                  devices, &table, gate_type, down_type, gate_row_bytes,
                  down_row_bytes, slot_bytes) == 0,
          "per-tier routed-MoE last-use eviction ordering");
    CHECK(hipSetDevice(devices[1]) == hipSuccess,
          "activate opposite device before decode-cache release");
    CHECK(ds4_gpu_set_moe_expert_source(
                  DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
          "release decode expert source");
    CHECK(ds4_gpu_rocm_q8_f16_cache_limit_debug(0) == UINT64_MAX &&
              ds4_gpu_rocm_q8_f16_cache_limit_debug(1) == UINT64_MAX,
          "releasing dynamic MoE restores ordinary Q8 cache policy");
    CHECK(verify_moe_caches_empty() == 0,
          "decode expert caches cleared on release");
    for (int tier = 0; tier < 2; tier++) {
        int assignment_active = -1;
        uint32_t assignment_mask = UINT32_MAX;
        uint32_t rank_count = UINT32_MAX;
        uint32_t ranks[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
        void *gathered_weights = (void *)(uintptr_t)1u;
        CHECK(ds4_rocm_cpu_moe_assignment_debug(
                      tier, &assignment_active, &assignment_mask,
                      &rank_count, ranks, &gathered_weights) &&
                  assignment_active == 0 && assignment_mask == 0u &&
                  rank_count == 0u && gathered_weights == NULL,
              "assignment execution state cleared on source release");
    }
    if (use_ssd) {
        CHECK(ds4_gpu_set_model_fd_for_map(-1, NULL),
              "unbind decode SSD expert fd");
        CHECK(close(fd) == 0, "close decode SSD expert file");
        CHECK(unlink(path) == 0, "unlink decode SSD expert file");
    }
    CHECK(munmap(model, (size_t)model_size) == 0,
          "unmap poisoned decode source");
    fprintf(stderr,
            "  %s %s/%s decode slot-pointer parity and eviction ordering "
            "on both GPUs\n",
            use_ssd ? "SSD" : "RAM",
            gate_type == DECODE_IQ2_TYPE ? "IQ2_XXS" : "Q2_K",
            down_type == DECODE_IQ2_TYPE ? "IQ2_XXS" : "Q2_K");
    return 0;
}

/* Regression for the exact broken prefill contract: the full compact-selected
 * batch result must equal two owned compact-selected partials followed by the
 * cross-device reduction.  The home partial is intentionally left pending on
 * the default stream when add_xdev is called. */
static int run_tp_owned_batch_parity(const int devices[2], int use_ssd) {
    CHECK(sizeof(tp_block_mxfp4) == 17u, "MXFP4 test block layout");
    const uint64_t gate_row_bytes =
        (TP_MODEL_DIM / TP_MXFP4_QK) * sizeof(tp_block_mxfp4);
    const uint64_t gate_expert_bytes =
        TP_FFN_DIM * gate_row_bytes;
    const uint64_t gate_table_bytes =
        TP_TOTAL_EXPERT * gate_expert_bytes;
    const uint64_t down_row_bytes =
        (TP_FFN_DIM / TP_MXFP4_QK) * sizeof(tp_block_mxfp4);
    const uint64_t down_expert_bytes =
        TP_MODEL_DIM * down_row_bytes;
    const uint64_t down_table_bytes =
        TP_TOTAL_EXPERT * down_expert_bytes;
    const uint64_t gate_offset = 0;
    const uint64_t up_offset = tp_align_up(gate_table_bytes, 4096u);
    const uint64_t down_offset =
        tp_align_up(up_offset + gate_table_bytes, 4096u);
    const uint64_t model_size =
        tp_align_up(down_offset + down_table_bytes, 4096u);
    char path[] = "/tmp/ds4-rocm-ssd-moe-XXXXXX";
    int fd = -1;
    int map_flags = MAP_PRIVATE | MAP_ANONYMOUS;
    if (use_ssd) {
        fd = mkstemp(path);
        CHECK(fd >= 0, "SSD parity temporary expert file");
        CHECK(ftruncate(fd, (off_t)model_size) == 0,
              "size SSD parity temporary expert file");
        map_flags = MAP_SHARED;
    }
    unsigned char *model = mmap(NULL, (size_t)model_size,
                                PROT_READ | PROT_WRITE,
                                map_flags, fd, 0);
    CHECK(model != MAP_FAILED, "owned-batch synthetic model map");
    tp_fill_mxfp4(model + gate_offset, gate_table_bytes, 0x12345678u);
    tp_fill_mxfp4(model + up_offset, gate_table_bytes, 0x9abcdef0u);
    tp_fill_mxfp4(model + down_offset, down_table_bytes, 0x0f1e2d3cu);

    ds4_gpu_stream_expert_table table;
    memset(&table, 0, sizeof(table));
    table.model_map = model;
    table.model_size = model_size;
    table.layer = 11u;
    table.n_total_expert = TP_TOTAL_EXPERT;
    table.gate_offset = gate_offset;
    table.up_offset = up_offset;
    table.down_offset = down_offset;
    table.gate_expert_bytes = gate_expert_bytes;
    table.down_expert_bytes = down_expert_bytes;
    const uint64_t slot_bytes =
        2u * gate_expert_bytes + down_expert_bytes;
    uint64_t probe_checksum[8];
    for (uint32_t expert = 0; expert < 8u; expert++) {
        probe_checksum[expert] = tp_expert_checksum(model, &table, expert);
    }
    if (use_ssd) {
        const uint64_t transient =
            DS4_GPU_MOE_TRANSIENT_RESERVE_BYTES;
        const uint64_t budgets[2] = {
            transient + TP_TOTAL_EXPERT * slot_bytes,
            transient + 12u * slot_bytes,
        };
        CHECK(msync(model, (size_t)model_size, MS_SYNC) == 0,
              "flush SSD parity expert fixture");

        /* The engine must bind the fd together with its exact source map.
         * Prove that the backend rejects a table registered from any other
         * mapping, then reset and use the engine's production binding. */
        CHECK(ds4_gpu_set_model_fd_for_map(fd, model + 1u),
              "bind deliberately mismatched SSD source map");
        CHECK(ds4_gpu_set_moe_expert_source(
                      DS4_GPU_MOE_EXPERT_SOURCE_SSD, budgets, 2u),
              "configure mismatched SSD source guard");
        CHECK(ds4_gpu_moe_expert_source_register_table(&table),
              "register table for mismatched fd-map guard");
        CHECK(!ds4_gpu_moe_expert_source_finalize(),
              "reject SSD table whose map differs from its bound fd map");
        CHECK(ds4_gpu_set_moe_expert_source(
                      DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
              "reset mismatched SSD source guard");

        CHECK(ds4_gpu_set_model_fd_for_map(fd, model),
              "bind SSD expert fd to source mapping");
        CHECK(ds4_gpu_set_moe_expert_source(
                      DS4_GPU_MOE_EXPERT_SOURCE_SSD, budgets, 2u),
              "configure explicit per-tier SSD expert budgets");
    } else {
        ds4_gpu_set_cpu_moe_offload(
                true, 2ull * 1024ull * 1024ull * 1024ull +
                      TP_TOTAL_EXPERT * slot_bytes);
    }
    CHECK(ds4_gpu_moe_expert_source_register_table(&table),
          "register owned-batch table");
    if (use_ssd) {
        ds4_gpu_stream_expert_table second_table = table;
        second_table.layer++;
        CHECK(ds4_gpu_moe_expert_source_register_table(&second_table),
              "register second SSD source table");
    }
    CHECK(ds4_gpu_moe_expert_source_finalize(),
          use_ssd ? "finalize SSD tables without RAM arena"
                  : "finalize owned-batch RAM table");

    if (use_ssd) {
        CHECK(mprotect(model, (size_t)model_size, PROT_NONE) == 0,
              "make finalized SSD source mapping unreadable");
        CHECK(fcntl(fd, F_GETFD) >= 0,
              "SSD source fd remains open after finalize");

        ds4_gpu_tensor probe_selected;
        memset(&probe_selected, 0, sizeof(probe_selected));
        probe_selected.device_id = -1;
        CHECK(ds4_gpu_tensor_alloc_on(
                      &probe_selected, 0, 8u * sizeof(int32_t)) == 0,
              "SSD cold/warm probe selected tensor");
        const int32_t probe_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        CHECK(write_selected(&probe_selected, probe_ids, devices[0]),
              "upload SSD cold/warm probe IDs");
        CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                      &table, &probe_selected, 1u, 8u, 0, 1),
              "cold SSD selected staging on both tiers");

        uint64_t hits[2] = {0, 0};
        uint64_t misses[2] = {0, 0};
        uint64_t h2d[2] = {0, 0};
        uint32_t resident[2] = {0, 0};
        for (int tier = 0; tier < 2; tier++) {
            CHECK(read_stats(tier, &hits[tier], &misses[tier],
                             &h2d[tier], &resident[tier]),
                  "cold SSD expert-cache stats");
            CHECK(hits[tier] == 0 && misses[tier] == 4 &&
                      h2d[tier] == 4u * slot_bytes &&
                      resident[tier] == 4,
                  "cold SSD staging populated four experts per tier");
            CHECK(verify_moe_cache_owner(
                          tier, devices[tier], slot_bytes) == 0,
                  "SSD expert-cache physical ownership");
            for (uint32_t compact = 0; compact < 4u; compact++) {
                uint64_t actual_checksum = 0;
                const uint32_t expert =
                    compact + (tier == 0 ? 0u : 4u);
                CHECK(ds4_rocm_cpu_moe_offload_compact_checksum(
                              tier, compact, &actual_checksum),
                      "read cold SSD compact expert checksum");
                CHECK(actual_checksum == probe_checksum[expert],
                      "SSD staged expert bytes match file oracle");
            }
        }

        CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                      &table, &probe_selected, 1u, 8u, 0, 1),
              "warm SSD selected staging on both tiers");
        for (int tier = 0; tier < 2; tier++) {
            uint64_t warm_h2d = 0;
            CHECK(read_stats(tier, &hits[tier], &misses[tier],
                             &warm_h2d, &resident[tier]),
                  "warm SSD expert-cache stats");
            CHECK(hits[tier] == 4 && misses[tier] == 4 &&
                      warm_h2d == h2d[tier] && resident[tier] == 4,
                  "warm SSD staging was cache-only on both tiers");
        }
        CHECK(fcntl(fd, F_GETFD) >= 0,
              "SSD source fd stays open through cold and warm staging");
        ds4_gpu_tensor_free_in_place(&probe_selected);
    }

    float x[TP_TOKENS * TP_MODEL_DIM];
    int32_t selected[TP_TOKENS * TP_USED_EXPERT];
    float weights[TP_TOKENS * TP_USED_EXPERT];
    static const int32_t routes[5][TP_USED_EXPERT] = {
        {0, 1, 2, 8, 9, 10},
        {8, 9, 10, 11, 12, 13},
        {0, 1, 2, 3, 4, 5},
        {15, 0, 14, 1, 13, 2},
        {7, 6, 5, 4, 3, 2},
    };
    for (uint32_t token = 0; token < TP_TOKENS; token++) {
        for (uint32_t col = 0; col < TP_MODEL_DIM; col++) {
            const uint32_t h = tp_mix32(token * 0x9e3779b9u + col + 1u);
            x[(uint64_t)token * TP_MODEL_DIM + col] =
                (float)((int32_t)(h % 255u) - 127) / 384.0f;
        }
        for (uint32_t slot = 0; slot < TP_USED_EXPERT; slot++) {
            const uint64_t pair =
                (uint64_t)token * TP_USED_EXPERT + slot;
            selected[pair] = routes[token % 5u][slot];
            weights[pair] = 0.08f + 0.025f * (float)slot;
        }
    }

    tp_moe_tensors home, peer;
    CHECK(tp_tensors_alloc(&home, 0), "owned-batch home tensors");
    CHECK(tp_tensors_alloc(&peer, 1), "owned-batch peer tensors");
    ds4_gpu_tensor combined = {0}, remote_tmp = {0};
    combined.device_id = remote_tmp.device_id = -1;
    const uint64_t out_count =
        (uint64_t)TP_TOKENS * TP_MODEL_DIM;
    const uint64_t out_bytes = out_count * sizeof(float);
    CHECK(ds4_gpu_tensor_alloc_on(&combined, 0, out_bytes) == 0 &&
          ds4_gpu_tensor_alloc_on(&remote_tmp, 0, out_bytes) == 0,
          "owned-batch reduction tensors");

    float reference[TP_TOKENS * TP_MODEL_DIM];
    float actual[TP_TOKENS * TP_MODEL_DIM];
    float home_partial[TP_TOKENS * TP_MODEL_DIM];
    float peer_partial[TP_TOKENS * TP_MODEL_DIM];
    CHECK(tp_upload_inputs(&home, devices[0], x, selected, weights),
          "upload full-batch reference inputs");
    CHECK(ds4_gpu_set_current_device(0) == 0 &&
          tp_launch_full(&home, &table, gate_row_bytes, down_row_bytes),
          "launch full compact-selected batch reference");
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
          hipMemcpy(reference, home.out.ptr, (size_t)out_bytes,
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read full-batch reference");

    CHECK(tp_upload_inputs(&home, devices[0], x, selected, weights) &&
          tp_upload_inputs(&peer, devices[1], x, selected, weights),
          "upload owned-batch inputs");
    CHECK(ds4_gpu_set_current_device(1) == 0 &&
          tp_launch_owned(&peer, &table, gate_row_bytes, down_row_bytes,
                          TP_TOTAL_EXPERT / 2u,
                          TP_TOTAL_EXPERT / 2u),
          "launch peer owned compact batch");
    CHECK(ds4_gpu_set_current_device(0) == 0 &&
          tp_launch_owned(&home, &table, gate_row_bytes, down_row_bytes,
                          0u, TP_TOTAL_EXPERT / 2u),
          "launch home owned compact batch");
    CHECK(ds4_gpu_add_xdev_tensor(&combined, &home.out, &peer.out,
                                  &remote_tmp, (uint32_t)out_count),
          "reduce owned compact batches");
    CHECK(hipSetDevice(devices[0]) == hipSuccess &&
          hipMemcpy(actual, combined.ptr, (size_t)out_bytes,
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read owned-batch reduction");
    CHECK(hipMemcpy(home_partial, home.out.ptr, (size_t)out_bytes,
                    hipMemcpyDeviceToHost) == hipSuccess &&
          hipSetDevice(devices[1]) == hipSuccess &&
          hipMemcpy(peer_partial, peer.out.ptr, (size_t)out_bytes,
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read owned-batch partials");

    float max_error = 0.0f;
    uint64_t nonzero = 0;
    for (uint64_t i = 0; i < out_count; i++) {
        const float partial_sum = home_partial[i] + peer_partial[i];
        const float reduce_error = fabsf(actual[i] - partial_sum);
        const float reduce_allowed =
            1.0e-6f + 1.0e-6f * fabsf(partial_sum);
        if (!isfinite(partial_sum) || reduce_error > reduce_allowed) {
            fprintf(stderr,
                    "FAIL: owned-batch xdev reduction at %llu got=%g home=%g peer=%g err=%g\n",
                    (unsigned long long)i, actual[i], home_partial[i],
                    peer_partial[i], reduce_error);
            return 1;
        }
        const float error = fabsf(actual[i] - reference[i]);
        const float allowed = 1.0e-3f + 2.0e-4f * fabsf(reference[i]);
        if (!isfinite(actual[i]) || error > allowed) {
            fprintf(stderr,
                    "FAIL: owned-batch parity at %llu got=%g home=%g peer=%g want=%g err=%g allowed=%g\n",
                    (unsigned long long)i, actual[i], home_partial[i],
                    peer_partial[i], reference[i], error, allowed);
            return 1;
        }
        if (error > max_error) max_error = error;
        if (reference[i] != 0.0f) nonzero++;
    }
    CHECK(nonzero != 0, "owned-batch reference is nonzero");
    fprintf(stderr,
            "  10-row %s full-vs-owned compact MoE parity max_error=%g\n",
            use_ssd ? "SSD" : "RAM", max_error);

    ds4_gpu_tensor_free_in_place(&remote_tmp);
    ds4_gpu_tensor_free_in_place(&combined);
    tp_tensors_free(&peer);
    tp_tensors_free(&home);
    CHECK(hipSetDevice(devices[1]) == hipSuccess,
          "activate opposite physical device before expert-cache release");
    CHECK(ds4_gpu_set_moe_expert_source(
                  DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
          "release dynamic expert source");
    CHECK(verify_moe_caches_empty() == 0,
          "dynamic expert-cache ownership cleared on release");
    for (int tier = 0; tier < 2; tier++) {
        uint64_t hits = UINT64_MAX;
        uint64_t misses = UINT64_MAX;
        uint64_t h2d = UINT64_MAX;
        uint32_t resident = UINT32_MAX;
        CHECK(read_stats(tier, &hits, &misses, &h2d, &resident) &&
                  hits == 0 && misses == 0 && h2d == 0 && resident == 0,
              "dynamic expert-cache stats cleared on release");
    }
    if (use_ssd) {
        CHECK(ds4_gpu_set_model_fd_for_map(-1, NULL),
              "unbind released SSD expert fd");
        CHECK(close(fd) == 0, "close SSD parity expert file");
        CHECK(unlink(path) == 0, "unlink SSD parity expert file");
    }
    CHECK(munmap(model, (size_t)model_size) == 0,
          "unmap owned-batch synthetic model");
    return 0;
}

int main(void) {
    int devices[2] = {-1, -1};
    const int pair_state = compatible_pair(devices);
    if (pair_state < 0) return 1;
    if (pair_state == 0) {
        fprintf(stderr,
                "SKIP: two visible gfx1030 wave32 devices are required\n");
        return 0;
    }
    CHECK(init_pair(devices), "two-device init");
    CHECK(run_cache_assignment_combine_mask_oracle(devices) == 0,
          "exhaustive cache-assignment combine mapping");
    CHECK(run_cross_tier_profile_semantics(devices) == 0,
          "cross-tier cache profile semantics and lifecycle");
    CHECK(run_assignment_profile_semantics(devices) == 0,
          "cache-aware ownership simulation semantics and lifecycle");

    enum {
        N_EXPERT = 8,
        GATE_EXPERT_BYTES = 64,
        DOWN_EXPERT_BYTES = 96,
        TABLE_BYTES = 4096,
        MODEL_BYTES = 2 * TABLE_BYTES,
    };
    const uint64_t expert_bytes =
        2u * GATE_EXPERT_BYTES + DOWN_EXPERT_BYTES;
    char path[] = "/tmp/ds4-rocm-cpu-moe-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0, "temporary expert file");
    CHECK(ftruncate(fd, MODEL_BYTES) == 0, "size temporary expert file");
    unsigned char *model = mmap(NULL, MODEL_BYTES,
                                PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(model != MAP_FAILED, "map temporary expert file");
    for (uint32_t i = 0; i < MODEL_BYTES; i++) {
        model[i] = model_byte(i);
    }

    ds4_gpu_stream_expert_table table;
    memset(&table, 0, sizeof(table));
    table.model_map = model;
    table.model_size = TABLE_BYTES;
    table.layer = 7;
    table.n_total_expert = N_EXPERT;
    table.gate_offset = 0;
    table.up_offset = N_EXPERT * GATE_EXPERT_BYTES;
    table.down_offset = 2u * N_EXPERT * GATE_EXPERT_BYTES;
    table.gate_expert_bytes = GATE_EXPERT_BYTES;
    table.down_expert_bytes = DOWN_EXPERT_BYTES;
    ds4_gpu_stream_expert_table second_table = table;
    second_table.model_map = model + TABLE_BYTES;

    /* The configured total dynamic-MoE budget includes a 2 GiB transient
     * reserve.  Leave exactly eight persistent slots per tier so the final
     * prepare exercises full-cache eviction. */
    ds4_gpu_set_cpu_moe_offload(
            true, 2ull * 1024ull * 1024ull * 1024ull +
                  8u * expert_bytes);
    CHECK(ds4_gpu_cpu_moe_offload_register_table(&table), "register table");
    CHECK(ds4_gpu_cpu_moe_offload_register_table(&second_table),
          "register same-layer second model table");
    CHECK(ds4_gpu_cpu_moe_offload_finalize(), "finalize locked RAM arena");

    /* Make the original file mapping unreadable before the first cache miss.
     * Any model-map/file-backed hot-path fallback now faults this test. */
    CHECK(mprotect(model, MODEL_BYTES, PROT_NONE) == 0,
          "poison original model mapping");
    CHECK(close(fd) == 0, "close temporary expert file");
    CHECK(unlink(path) == 0, "unlink temporary expert file");

    ds4_gpu_tensor selected;
    memset(&selected, 0, sizeof(selected));
    selected.device_id = -1;
    CHECK(ds4_gpu_tensor_alloc_on(&selected, 0, 8u * sizeof(int32_t)) == 0,
          "selected tensor allocation");
    const int32_t first[8] = {0, 1, 2, 3, 0, 1, 2, 3};
    CHECK(write_selected(&selected, first, devices[0]),
          "upload first selected IDs");
    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1, 8, 0, 1),
          "cold prepare on both tiers");

    uint64_t hits0 = 0, hits1 = 0, misses0 = 0, misses1 = 0;
    uint64_t h2d0 = 0, h2d1 = 0;
    uint32_t resident0 = 0, resident1 = 0;
    CHECK(read_stats(0, &hits0, &misses0, &h2d0, &resident0) &&
          read_stats(1, &hits1, &misses1, &h2d1, &resident1),
          "cold cache stats");
    CHECK(hits0 == 0 && hits1 == 0 && misses0 == 4 && misses1 == 4 &&
          resident0 == 4 && resident1 == 4 &&
          h2d0 == 4u * expert_bytes && h2d1 == 4u * expert_bytes,
          "cold prepare populated four experts per tier");
    CHECK(verify_moe_cache_owner(0, devices[0], expert_bytes) == 0 &&
          verify_moe_cache_owner(1, devices[1], expert_bytes) == 0,
          "RAM expert caches have physical per-tier ownership");

    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &table, &selected, 1, 8, 0, 1),
          "warm prepare on both tiers");
    uint64_t warm_h2d0 = 0, warm_h2d1 = 0;
    CHECK(read_stats(0, &hits0, &misses0, &warm_h2d0, &resident0) &&
          read_stats(1, &hits1, &misses1, &warm_h2d1, &resident1),
          "warm cache stats");
    CHECK(hits0 == 4 && hits1 == 4 && misses0 == 4 && misses1 == 4 &&
          warm_h2d0 == h2d0 && warm_h2d1 == h2d1,
          "warm prepare used cache without RAM-to-VRAM traffic");

    /* A same-layer table from another mapping must not alias the first
     * table's cache keys or execution descriptor. */
    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &second_table, &selected, 1, 8, 0, 1),
          "same-layer second-table misses on both tiers");
    CHECK(read_stats(0, &hits0, &misses0, &warm_h2d0, &resident0) &&
          read_stats(1, &hits1, &misses1, &warm_h2d1, &resident1),
          "same-layer second-table cache stats");
    CHECK(hits0 == 4 && hits1 == 4 && misses0 == 8 && misses1 == 8 &&
          resident0 == 8 && resident1 == 8 &&
          warm_h2d0 == 8u * expert_bytes &&
          warm_h2d1 == 8u * expert_bytes,
          "cache keys include model table identity");

    /* Hit the entry at the vector tail, then evict three older entries.  This
     * catches stale saved indices when swap-removing LRU victims. */
    const int32_t evicting[8] = {3, 4, 5, 6, 3, 4, 5, 6};
    CHECK(write_selected(&selected, evicting, devices[0]),
          "upload eviction selected IDs");
    CHECK(ds4_gpu_cpu_moe_offload_prepare_selected(
                  &second_table, &selected, 1, 8, 0, 1),
          "full-cache eviction prepare on both tiers");
    CHECK(read_stats(0, &hits0, &misses0, &warm_h2d0, &resident0) &&
          read_stats(1, &hits1, &misses1, &warm_h2d1, &resident1),
          "full-cache eviction stats");
    CHECK(hits0 == 5 && hits1 == 5 && misses0 == 11 && misses1 == 11 &&
          resident0 == 8 && resident1 == 8 &&
          warm_h2d0 == 11u * expert_bytes &&
          warm_h2d1 == 11u * expert_bytes,
          "full-cache eviction retained eight valid slots");
    uint64_t compact0 = 0, compact1 = 0;
    CHECK(ds4_rocm_cpu_moe_offload_compact_checksum(0, 0, &compact0) &&
          ds4_rocm_cpu_moe_offload_compact_checksum(1, 0, &compact1),
          "read compact expert checksums");
    CHECK(compact0 == expected_checksum(TABLE_BYTES, 3) &&
          compact1 == expected_checksum(TABLE_BYTES, 3),
          "eviction preserved the saved cache-hit expert");

    ds4_gpu_tensor_free_in_place(&selected);
    CHECK(hipSetDevice(devices[1]) == hipSuccess,
          "activate opposite device before RAM expert-cache release");
    CHECK(ds4_gpu_set_moe_expert_source(
                  DS4_GPU_MOE_EXPERT_SOURCE_NONE, NULL, 0u),
          "release RAM expert source");
    CHECK(verify_moe_caches_empty() == 0,
          "RAM expert-cache ownership cleared on release");
    CHECK(munmap(model, MODEL_BYTES) == 0, "unmap poisoned source");
    CHECK(run_decode_slot_ptr_parity(devices, 10u, 10u, 0) == 0,
          "Q2_K decode slot-pointer parity");
    CHECK(run_decode_slot_ptr_parity(devices, 16u, 10u, 1) == 0,
          "IQ2_XXS/Q2_K decode slot-pointer parity");
    CHECK(run_decode_slot_ptr_parity(devices, 16u, 16u, 0) == 0,
          "IQ2_XXS decode slot-pointer parity");
    CHECK(run_tp_owned_batch_parity(devices, 0) == 0,
          "full-vs-owned CPU MoE batch parity");
    CHECK(run_tp_owned_batch_parity(devices, 1) == 0,
          "full-vs-owned SSD MoE batch parity");
    ds4_gpu_cleanup();
    fprintf(stderr,
            "PASS: dual-tier locked-RAM and explicit-SSD MoE sources, "
            "ownership, last-use-ordered eviction, decode slot-pointer "
            "parity, cleanup/reinit, cold/warm cache, batch parity, and "
            "opt-in cross-tier profile semantics\n");
    return 0;
}
