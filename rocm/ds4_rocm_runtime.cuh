static const void *g_model_host_base;
static const char *g_model_device_base;
static uint64_t g_model_registered_size;
static int g_model_device_owned;
static int g_model_range_mapping_supported = 1;
static int g_model_fd = -1;
static const void *g_model_fd_host_base;
static int g_model_direct_fd = -1;
static uint64_t g_model_direct_align = 1;
static uint64_t g_model_file_size;
static int g_model_cache_full;
static int g_ssd_streaming_mode;
static cudaStream_t g_model_upload_stream;
static cudaStream_t g_stream_selected_upload_stream;
struct rocm_selected_readback_context {
    cudaStream_t stream;
    cudaEvent_t event;
    uint64_t event_value;
    int physical_device;
    int physical_device_valid;
};
static rocm_selected_readback_context
    g_selected_readback[DS4_MAX_GPUS];
static cublasHandle_t g_cublas;
static int g_cublas_ready;
/* Tensor device_id fields are logical tiers; HIP reports physical ordinals.
 * In multi-device mode g_cublas aliases the handle owned by the active tier. */
static int g_current_logical_tier = -1;

/* Implemented by ds4_rocm_compat.cu.  The compatibility layer owns the
 * cross-device copy machinery and per-device selective model caches; the
 * core runtime below owns the g_gpu[] HIP streams, events, BLAS handles and
 * scratch allocations. */
extern "C" int ds4_rocm_cleanup_mgpu_backend(void);
#if DS4_ROCM_HAVE_HIPBLASLT
#include "ds4_rocm_hipblaslt.cuh"
#endif
static int g_quality_mode;
static int g_cublas_quality_mode[DS4_MAX_GPUS];
static int g_cublas_quality_valid[DS4_MAX_GPUS];
static uint64_t g_cublas_quality_generation[DS4_MAX_GPUS];
static uint64_t g_quality_apply_generation;
static int g_glm_model;

enum {
    DS4_ROCM_N_EXPERT = 256u,
    DS4_ROCM_MAX_N_EXPERT = 384u,
    DS4_ROCM_N_EXPERT_USED = 8u,
    DS4_ROCM_CPU_MOE_COORDINATOR_SELECTED_MAX =
        DS4_ROCM_N_EXPERT_USED * 2u,
    DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS = 6u,
    DS4_ROCM_STREAM_READ_WORKERS = DS4_ROCM_N_EXPERT_USED * 3u,
    DS4_ROCM_STREAM_READ_DEFAULT_WORKERS = 16u,
    DS4_ROCM_STREAM_READ_MAX_JOBS = DS4_ROCM_MAX_N_EXPERT * 3u,
    DS4_ROCM_STREAM_CACHE_LAYER_STATS_MAX = 128u,
    DS4_ROCM_COMPRESSOR_MAX_RATIO = 128u
};
#define DS4_ROCM_SELECTED_READBACK_TIER_SHIFT 56u
#define DS4_ROCM_SELECTED_READBACK_VALUE_MASK \
    ((UINT64_C(1) << DS4_ROCM_SELECTED_READBACK_TIER_SHIFT) - UINT64_C(1))
static_assert(DS4_MAX_GPUS <= 256,
              "selected-readback tokens reserve eight bits for the tier");

static uint64_t rocm_selected_readback_token(int logical_tier,
                                             uint64_t event_value) {
    return ((uint64_t)(uint32_t)logical_tier
            << DS4_ROCM_SELECTED_READBACK_TIER_SHIFT) |
           (event_value & DS4_ROCM_SELECTED_READBACK_VALUE_MASK);
}

static int rocm_selected_readback_token_decode(uint64_t token,
                                               int *logical_tier,
                                               uint64_t *event_value) {
    if (!logical_tier || !event_value || token == 0) return 0;
    const uint64_t value = token & DS4_ROCM_SELECTED_READBACK_VALUE_MASK;
    const uint64_t tier = token >> DS4_ROCM_SELECTED_READBACK_TIER_SHIFT;
    if (value == 0 || tier >= (uint64_t)g_n_gpus ||
        tier >= (uint64_t)DS4_MAX_GPUS) {
        return 0;
    }
    *logical_tier = (int)tier;
    *event_value = value;
    return 1;
}

static rocm_selected_readback_context *
rocm_selected_readback_context_for_token(uint64_t token,
                                         int *logical_tier) {
    int tier = -1;
    uint64_t value = 0;
    if (!rocm_selected_readback_token_decode(token, &tier, &value)) {
        return NULL;
    }
    rocm_selected_readback_context &ctx = g_selected_readback[tier];
    if (!ctx.event || !ctx.physical_device_valid ||
        ctx.physical_device != g_gpu[tier].device_id ||
        value > ctx.event_value) {
        return NULL;
    }
    if (logical_tier) *logical_tier = tier;
    return &ctx;
}
#define DS4_ROCM_EXPERT_WEIGHT_SCALE 1.5f
#define DS4_ROCM_EXPERT_WEIGHT_SCALE_TOL 1.0e-6f

struct cuda_model_range {
    const void *host_base;
    uint64_t offset;
    uint64_t bytes;
    char *device_ptr;
    void *registered_base;
    char *registered_device_base;
    uint64_t registered_bytes;
    int host_registered;
    int arena_allocated;
};

struct cuda_model_arena {
    char *device_ptr;
    uint64_t bytes;
    uint64_t used;
};

struct cuda_model_image {
    const void *host_base;
    uint64_t size;
    char *device_ptr;
    uint64_t device_offset;
};

struct cuda_q8_f16_range {
    const void *host_base;
    uint64_t offset;
    uint64_t weight_bytes;
    uint64_t in_dim;
    uint64_t out_dim;
    __half *device_ptr;
    int logical_tier;
    int physical_device;
};

struct cuda_q8_f16_transpose_range {
    const void *host_base;
    uint64_t offset;
    uint64_t weight_bytes;
    uint64_t in_dim;
    uint64_t out_dim;
    __half *device_ptr;
    int logical_tier;
    int physical_device;
};

struct cuda_q8_f16_key {
    const void *host_base;
    uint64_t offset;
    uint64_t weight_bytes;
    uint64_t in_dim;
    uint64_t out_dim;
    int physical_device;

    bool operator==(const cuda_q8_f16_key &other) const {
        return host_base == other.host_base && offset == other.offset &&
               weight_bytes == other.weight_bytes && in_dim == other.in_dim &&
               out_dim == other.out_dim &&
               physical_device == other.physical_device;
    }
};

struct cuda_q8_f16_key_hash {
    size_t operator()(const cuda_q8_f16_key &key) const {
        size_t h = (size_t)(uintptr_t)key.host_base;
        const uint64_t values[] = {
            key.offset,
            key.weight_bytes,
            key.in_dim,
            key.out_dim,
            (uint64_t)(uint32_t)key.physical_device,
        };
        for (uint64_t value : values) {
            h ^= (size_t)(value + UINT64_C(0x9e3779b97f4a7c15) +
                          ((uint64_t)h << 6u) + ((uint64_t)h >> 2u));
        }
        return h;
    }
};

struct cuda_stream_selected_cache {
    int loaded;
    const void *model_map;
    uint32_t layer;
    uint32_t n_total_expert;
    uint32_t n_selected;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    int32_t selected_ids[DS4_ROCM_N_EXPERT_USED];
    char *gate;
    char *up;
    char *down;
    uint64_t gate_capacity;
    uint64_t down_capacity;
    int32_t *slot_ids;
    const char **gate_ptrs;
    const char **up_ptrs;
    const char **down_ptrs;
    const char **gate_ptrs_stage;
    const char **up_ptrs_stage;
    const char **down_ptrs_stage;
    ds4_gpu_tensor slot_tensor;
};

struct cuda_stream_resident_expert {
    const void *model_map;
    uint32_t layer;
    int32_t expert;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    char *base;
    char *gate;
    char *up;
    char *down;
    uint64_t bytes;
    uint64_t last_used;
    int pooled;
};

/* The selected-expert cache is shared by RAM and SSD backing sources.  RAM
 * mode copies the complete routed-expert set into an anonymous arena (locked
 * by default); SSD mode reads cache misses from the duplicated model fd into
 * the tier's pinned staging buffer.  The engine retains its ordinary model
 * mapping/descriptor lifecycle in either mode. */
struct rocm_cpu_moe_host_table {
    ds4_gpu_stream_expert_table table;
    uint64_t arena_offset;
    uint64_t expert_bytes;
    uint32_t cache_id;
};

struct rocm_cpu_moe_device_slab {
    char *base;
    uint64_t bytes;
    uint32_t slots;
    int physical_device;
};

struct rocm_cpu_moe_device_entry {
    uint64_t key;
    char *base;
    uint64_t last_used;
};

struct rocm_cpu_moe_stage {
    void *host;
    cudaStream_t stream;
    cudaEvent_t ready;
    int pending;
    int physical_device;
};

struct rocm_cpu_moe_aux_owner {
    void *ptr;
    uint64_t bytes;
    int physical_device;
};

struct rocm_cpu_moe_tier_cache {
    int physical_device;
    int physical_device_valid;
    int release_pending;
    uint64_t budget_bytes;
    uint64_t slot_bytes;
    uint32_t max_slots;
    uint32_t allocated_slots;
    uint64_t clock;
    std::vector<rocm_cpu_moe_device_slab> slabs;
    std::vector<char *> free_slots;
    std::vector<rocm_cpu_moe_device_entry> entries;
    std::unordered_map<uint64_t, size_t> index;
    rocm_cpu_moe_stage stage[2];
    uint64_t stage_bytes;
    cudaEvent_t last_use;
    int last_use_recorded;
    char *compact_gate;
    char *compact_up;
    char *compact_down;
    uint64_t compact_gate_bytes;
    uint64_t compact_down_bytes;
    const char **slot_ptrs;
    uint64_t slot_ptr_capacity;
    int32_t *selected_ids;
    uint64_t selected_capacity;
    ds4_gpu_tensor selected_tensor;
    int32_t *owned_selected;
    float *owned_weights;
    uint64_t owned_pair_capacity;
    /* Replacement allocations whose rollback free failed.  They are never
     * exposed to kernels but remain owned/accounted until checked teardown. */
    std::vector<rocm_cpu_moe_aux_owner> orphan_aux;
    std::vector<int32_t> source_ids;
    uint32_t exec_layer;
    uint32_t exec_cache_id;
    uint32_t exec_tokens;
    uint32_t exec_selected;
    uint32_t exec_unique;
    std::vector<char *> exec_entry_bases;
    uint32_t exec_original_rank[DS4_ROCM_N_EXPERT_USED];
    uint32_t exec_original_rank_count;
    uint32_t exec_home_rank_mask;
    ds4_gpu_tensor exec_weights_tensor;
    int exec_cache_aware_assignment;
    int exec_slot_ptrs;
    int exec_ready;
    int exec_eager_ready;
};

/*
 * Streamed experts share one size class per model (2*gate + down bytes), so
 * the resident cache carves fixed slots out of large slabs instead of doing a
 * cudaMalloc/cudaFree round trip per cache miss.  Allocator traffic was a
 * large fraction of decode time: hundreds of 11.8 MiB device allocations and
 * frees per generated token, each costing GTT page-table work.
 */
struct cuda_stream_expert_slab {
    char *base;
    uint64_t bytes;
};

struct cuda_stream_resident_key {
    const void *model_map;
    uint32_t layer;
    int32_t expert;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;

    bool operator==(const cuda_stream_resident_key &o) const {
        return model_map == o.model_map &&
               layer == o.layer &&
               expert == o.expert &&
               gate_offset == o.gate_offset &&
               up_offset == o.up_offset &&
               down_offset == o.down_offset &&
               gate_expert_bytes == o.gate_expert_bytes &&
               down_expert_bytes == o.down_expert_bytes;
    }
};

struct cuda_stream_resident_key_hash {
    size_t operator()(const cuda_stream_resident_key &k) const {
        uint64_t h = (uint64_t)(uintptr_t)k.model_map;
        h ^= (uint64_t)k.layer + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (uint64_t)(uint32_t)k.expert + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= k.gate_offset + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= k.up_offset + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= k.down_offset + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= k.gate_expert_bytes + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= k.down_expert_bytes + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return (size_t)h;
    }
};

struct cuda_stream_batch_selected_cache {
    int loaded;
    const void *model_map;
    uint32_t layer;
    uint32_t n_total_expert;
    uint32_t n_selected;
    uint32_t n_tokens;
    uint32_t n_unique;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    int32_t *selected_ids;
    uint64_t selected_capacity;
    uint8_t *pair_missing;
    uint64_t pair_missing_capacity;
    const char **gate_ptrs;
    const char **up_ptrs;
    const char **down_ptrs;
    const char **resident_gate_ptrs;
    const char **resident_up_ptrs;
    const char **missing_gate_ptrs;
    const char **missing_up_ptrs;
    uint32_t ptr_capacity;
    int32_t *selected_stage;
    uint64_t selected_stage_capacity;
    uint8_t *pair_missing_stage;
    uint64_t pair_missing_stage_capacity;
    const char **gate_ptrs_stage;
    const char **up_ptrs_stage;
    const char **down_ptrs_stage;
    const char **resident_gate_ptrs_stage;
    const char **resident_up_ptrs_stage;
    const char **missing_gate_ptrs_stage;
    const char **missing_up_ptrs_stage;
    uint32_t ptr_stage_capacity;
    ds4_gpu_tensor selected_tensor;
};

struct cuda_stream_layer_expert_cache {
    int active;
    const void *model_map;
    uint32_t layer;
    uint32_t n_total_expert;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    uint64_t bytes;
    uint64_t capacity;
    char *base;
    char *gate;
    char *up;
    char *down;
};

struct cuda_stream_cache_stats {
    uint64_t selected_calls;
    uint64_t selected_slots;
    uint64_t selected_hits;
    uint64_t selected_misses;
    uint64_t batch_calls;
    uint64_t batch_unique;
    uint64_t batch_hits;
    uint64_t batch_misses;
    uint64_t seed_calls;
    uint64_t seed_unique;
    uint64_t layer_loads;
    uint64_t layer_load_bytes;
    uint64_t layer_resident_flushes;
    uint64_t allocs;
    uint64_t alloc_bytes;
    uint64_t evictions;
    uint64_t evict_bytes;
    uint64_t max_resident_count;
    uint64_t max_resident_bytes;
};

struct cuda_stream_cache_layer_stats {
    uint64_t selected_calls;
    uint64_t selected_slots;
    uint64_t selected_hits;
    uint64_t selected_misses;
    uint64_t batch_calls;
    uint64_t batch_unique;
    uint64_t batch_hits;
    uint64_t batch_misses;
};

/* Opt-in decode profiling only.  The first three counters partition valid
 * routed positions by whether their assigned tier can execute immediately,
 * the other tier already owns the expert, or neither tier owns it.  The last
 * three expose the same pre-prepare state without folding away which cache
 * owns the sole resident copy; `both` plus those two plus `miss_neither`
 * therefore also partition samples. */
struct rocm_cpu_moe_profile_rank_stats {
    uint64_t samples;
    uint64_t assigned_hits;
    uint64_t assigned_miss_other_hit;
    uint64_t miss_neither;
    uint64_t both;
    uint64_t home_only;
    uint64_t peer_only;
};

struct rocm_cpu_moe_profile_resident_stats {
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
};

/* Read-only cache-placement simulation for the six-expert decode path.  A
 * policy records the score selected by one lexicographic objective and how
 * often that score improves on the fixed original-rank split. */
struct rocm_cpu_moe_profile_assignment_policy_stats {
    uint64_t selected_total_misses;
    uint64_t selected_max_tier_misses;
    uint64_t improved_calls;
    uint64_t primary_misses_saved;
};

struct rocm_cpu_moe_profile_assignment_stats {
    uint64_t samples;
    uint64_t fixed_home_misses;
    uint64_t fixed_peer_misses;
    uint64_t fixed_total_misses;
    uint64_t fixed_max_tier_misses;
    rocm_cpu_moe_profile_assignment_policy_stats whole_total_first;
    rocm_cpu_moe_profile_assignment_policy_stats whole_max_first;
    rocm_cpu_moe_profile_assignment_policy_stats arbitrary_total_first;
    rocm_cpu_moe_profile_assignment_policy_stats arbitrary_max_first;
};

static std::vector<cuda_model_range> g_model_ranges;
static std::vector<cuda_model_arena> g_model_arenas;
static std::vector<cuda_model_image> g_model_images;
static std::unordered_map<uint64_t, size_t> g_model_range_by_offset;
static std::vector<cuda_q8_f16_range> g_q8_f16_ranges[DS4_MAX_GPUS];
static std::unordered_map<cuda_q8_f16_key, size_t,
                          cuda_q8_f16_key_hash>
    g_q8_f16_by_key[DS4_MAX_GPUS];
static std::vector<cuda_q8_f16_transpose_range>
    g_q8_f16_transpose_ranges[DS4_MAX_GPUS];
static std::unordered_map<cuda_q8_f16_key, size_t,
                          cuda_q8_f16_key_hash>
    g_q8_f16_transpose_by_key[DS4_MAX_GPUS];
static uint64_t g_model_range_bytes;
static uint64_t g_q8_f16_bytes[DS4_MAX_GPUS];
static int g_q8_f16_disabled_after_oom[DS4_MAX_GPUS];
static int g_q8_f16_disabled_for_multi_model;
static int g_q8_f16_budget_notice_printed[DS4_MAX_GPUS];
static int g_q8_f16_preload_disabled[DS4_MAX_GPUS];
static uint64_t g_model_load_progress_next;
static double g_model_load_progress_last;
static int g_model_load_progress_started;
static int g_model_load_progress_tty;
static void *g_cuda_tmp;
static uint64_t g_cuda_tmp_bytes;
static void *g_cuda_tmp_pending;
static uint64_t g_cuda_tmp_pending_bytes;
static void *g_model_stage_raw[4];
static void *g_model_stage[4];
static cudaEvent_t g_model_stage_event[4];
static uint64_t g_model_stage_bytes;
static uint32_t g_stream_expert_cache_budget;
static cuda_stream_selected_cache g_stream_selected_cache;
static cuda_stream_batch_selected_cache g_stream_batch_selected_cache;
static cuda_stream_layer_expert_cache g_stream_layer_expert_cache[2];
static std::vector<cuda_stream_resident_expert> g_stream_resident_experts;
static std::unordered_map<cuda_stream_resident_key,
                          size_t,
                          cuda_stream_resident_key_hash> g_stream_resident_index;
static uint64_t g_stream_resident_bytes;
static uint64_t g_stream_resident_clock;
static std::vector<cuda_stream_expert_slab> g_stream_expert_slabs;
static std::vector<char *> g_stream_expert_free_slots;
static uint64_t g_stream_expert_slot_bytes;
static uint32_t g_stream_expert_slot_count;
static int g_cpu_moe_offload_enabled;
static int g_cpu_moe_offload_finalized;
static ds4_gpu_moe_expert_source g_moe_expert_source =
    DS4_GPU_MOE_EXPERT_SOURCE_NONE;
static uint64_t g_moe_cache_budget_per_tier[DS4_MAX_GPUS];
static uint32_t g_moe_cache_budget_tiers;
static uint64_t g_moe_q8_f16_cache_limit_per_tier[DS4_MAX_GPUS];
static uint32_t g_moe_q8_f16_cache_limit_tiers;
static int g_moe_ssd_fd = -1;
static char *g_cpu_moe_host_arena;
static uint64_t g_cpu_moe_host_arena_bytes;
static std::vector<rocm_cpu_moe_host_table> g_cpu_moe_host_tables;
static rocm_cpu_moe_tier_cache g_cpu_moe_tier[DS4_MAX_GPUS];
static pthread_mutex_t g_cpu_moe_mutex = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_cpu_moe_cache_hits[DS4_MAX_GPUS];
static uint64_t g_cpu_moe_cache_misses[DS4_MAX_GPUS];
static uint64_t g_cpu_moe_h2d_bytes[DS4_MAX_GPUS];
static uint64_t g_cpu_moe_profile_calls;
static uint64_t g_cpu_moe_profile_parallel_calls;
static double g_cpu_moe_profile_readback_seconds;
static double g_cpu_moe_profile_prepare_seconds;
static rocm_cpu_moe_profile_rank_stats
    g_cpu_moe_profile_rank[DS4_ROCM_CPU_MOE_COORDINATOR_SELECTED_MAX];
static rocm_cpu_moe_profile_resident_stats g_cpu_moe_profile_resident;
static rocm_cpu_moe_profile_assignment_stats g_cpu_moe_profile_assignment;
static int g_cpu_moe_release_pending;
static cuda_stream_cache_stats g_stream_cache_stats;
static cuda_stream_cache_layer_stats
    g_stream_cache_layer_stats[DS4_ROCM_STREAM_CACHE_LAYER_STATS_MAX];
static int g_stream_cache_stats_enabled = -1;
static int g_stream_cache_layer_stats_enabled = -1;
static int g_stream_evict_past_layers_first_enabled = -1;

struct rocm_deferred_tensor_owner {
    void *ptr;
    uint64_t bytes;
    int logical_tier;
    int physical_device;
};
static std::vector<rocm_deferred_tensor_owner> g_deferred_tensor_owners;
static pthread_mutex_t g_deferred_tensor_mutex = PTHREAD_MUTEX_INITIALIZER;
static int32_t g_routed_moe_selected_override[DS4_ROCM_N_EXPERT_USED];
static uint32_t g_routed_moe_selected_override_n;
static cudaEvent_t g_stream_selected_reuse_event;
static int g_stream_selected_reuse_event_pending;
static cudaEvent_t g_stream_selected_upload_ready_event;
static int g_stream_selected_upload_event_pending;
static cudaEvent_t g_stream_batch_selected_reuse_event;
static int g_stream_batch_selected_reuse_event_pending;
static cudaEvent_t g_stream_batch_selected_upload_ready_event;
static int g_stream_batch_selected_upload_event_pending;
static void *g_stream_read_stage_raw[DS4_ROCM_STREAM_READ_WORKERS];
static uint64_t g_stream_read_stage_bytes[DS4_ROCM_STREAM_READ_WORKERS];
static cudaStream_t g_stream_read_upload_streams[DS4_ROCM_STREAM_READ_WORKERS];
static pthread_t g_stream_read_threads[DS4_ROCM_STREAM_READ_WORKERS];
static uint32_t g_stream_read_thread_ids[DS4_ROCM_STREAM_READ_WORKERS];
static pthread_mutex_t g_stream_read_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_stream_read_work_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_stream_read_done_cond = PTHREAD_COND_INITIALIZER;
static int g_stream_read_pool_started;
static uint32_t g_stream_read_pool_workers;
static int g_stream_read_pool_stop;
static struct cuda_stream_read_job *g_stream_read_active_jobs;
static uint32_t g_stream_read_active_count;
static uint32_t g_stream_read_active_next;
static uint32_t g_stream_read_active_done;
static int g_stream_read_active_ok;
static pthread_t g_stream_read_active_owner;
static int g_stream_read_active_owner_set;
static int g_stream_read_profile_enabled = -1;
static int g_stream_read_direct_disabled = -1;
static int g_stream_read_profile_registered;
static uint64_t g_stream_read_profile_jobs;
static uint64_t g_stream_read_profile_bytes;
static uint64_t g_stream_read_profile_read_us;
static uint64_t g_stream_read_profile_upload_us;
static uint64_t g_stream_read_profile_wait_calls;
static uint64_t g_stream_read_profile_wait_us;
static uint64_t g_stream_read_profile_start_calls;
static uint64_t g_stream_read_profile_exact_groups;
static uint64_t g_stream_read_profile_gap1m_groups;
static uint64_t g_stream_read_profile_gap4m_groups;
static uint64_t g_stream_read_profile_gap1m_extra;
static uint64_t g_stream_read_profile_gap4m_extra;

static int cuda_ok(cudaError_t err, const char *what);
static double cuda_wall_sec(void);
static uint64_t cuda_model_copy_chunk_bytes(void);
static void cuda_model_drop_file_pages(uint64_t offset, uint64_t bytes);
static uint64_t cuda_round_down(uint64_t v, uint64_t align);
static uint64_t cuda_round_up(uint64_t v, uint64_t align);
static int cuda_model_stage_pool_alloc(uint64_t bytes);
static int cuda_pread_full(int fd, void *buf, uint64_t bytes, uint64_t offset);
static int cuda_model_stage_read(void *stage, uint64_t stage_bytes,
                                 uint64_t offset, uint64_t bytes,
                                 const char **payload);
static int cuda_stream_selected_reuse_wait(const char *what);
static int cuda_stream_selected_upload_wait_host(const char *what);
static void cuda_stream_selected_stage_release(void);
static int cuda_stream_batch_selected_reuse_wait(const char *what);
static int cuda_stream_batch_selected_upload_wait_host(const char *what);
static void cuda_stream_batch_selected_stage_release(void);
static void cuda_stream_read_pool_shutdown(void);
extern "C" int ds4_rocm_activate_device_context(int logical_tier);
static int rocm_tensor_tier(const ds4_gpu_tensor *tensor);

static int cuda_u64_mul_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out) return 0;
    if (a != 0u && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int cuda_u64_add_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static int cuda_u64_mul3_checked(uint64_t a, uint64_t b, uint64_t c, uint64_t *out) {
    uint64_t tmp = 0;
    return cuda_u64_mul_checked(a, b, &tmp) && cuda_u64_mul_checked(tmp, c, out);
}

static int rocm_restore_physical_device_checked(int previous,
                                                const char *what) {
    if (previous < 0) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "%s cannot restore an unknown physical device\n",
                what ? what : "ROCm operation");
        g_current_logical_tier = -1;
        g_cublas = NULL;
        g_cublas_ready = 0;
        return 0;
    }
    const cudaError_t err = cudaSetDevice(previous);
    if (err == cudaSuccess) {
        int logical = -1;
        for (int tier = 0; tier < g_n_gpus; tier++) {
            if (g_gpu[tier].device_id == previous) {
                logical = tier;
                break;
            }
        }
        if (logical >= 0 && g_gpu[logical].cublas_ready &&
            g_gpu[logical].cublas) {
            g_current_logical_tier = logical;
            g_cublas = (cublasHandle_t)g_gpu[logical].cublas;
            g_cublas_ready = 1;
        } else {
            g_current_logical_tier = -1;
            g_cublas = NULL;
            g_cublas_ready = 0;
        }
        return 1;
    }
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX
            "%s could not restore physical device %d: %s\n",
            what ? what : "ROCm operation", previous,
            cudaGetErrorString(err));
    (void)cudaGetLastError();
    /* A raw HIP device switch does not update the process-wide BLAS alias.
     * If restoration failed, invalidate that alias rather than letting the
     * next caller use a handle owned by a different physical device. */
    g_current_logical_tier = -1;
    g_cublas = NULL;
    g_cublas_ready = 0;
    return 0;
}

static uint64_t rocm_cpu_moe_align_page(uint64_t value) {
    const long p = sysconf(_SC_PAGESIZE);
    const uint64_t page = p > 0 ? (uint64_t)p : 4096u;
    if (value > UINT64_MAX - (page - 1u)) return 0;
    return (value + page - 1u) & ~(page - 1u);
}

static uint64_t rocm_cpu_moe_mem_available(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char key[64];
    unsigned long long kib = 0;
    char unit[16];
    uint64_t result = 0;
    while (fscanf(f, "%63s %llu %15s", key, &kib, unit) == 3) {
        if (strcmp(key, "MemAvailable:") == 0) {
            result = (uint64_t)kib * 1024u;
            break;
        }
    }
    fclose(f);
    return result;
}

static void rocm_cpu_moe_drop_source_range(const void *model_map,
                                           uint64_t model_size,
                                           uint64_t offset,
                                           uint64_t bytes) {
#ifdef MADV_DONTNEED
    const long p = sysconf(_SC_PAGESIZE);
    const uintptr_t page = p > 0 ? (uintptr_t)p : 4096u;
    const uintptr_t base = (uintptr_t)model_map;
    if (!model_map || offset > model_size || bytes > model_size - offset ||
        base > UINTPTR_MAX - offset ||
        base + (uintptr_t)offset > UINTPTR_MAX - bytes) {
        return;
    }
    const uintptr_t first = base + (uintptr_t)offset;
    const uintptr_t last = first + (uintptr_t)bytes;
    if (first > UINTPTR_MAX - (page - 1u)) return;
    const uintptr_t aligned_first =
        (first + page - 1u) & ~(page - 1u);
    const uintptr_t aligned_last = last & ~(page - 1u);
    if (aligned_last > aligned_first) {
        /* Only advise full pages wholly owned by this routed tensor.  Boundary
         * pages may also contain dense GGUF data and must remain untouched. */
        (void)madvise((void *)aligned_first,
                      (size_t)(aligned_last - aligned_first),
                      MADV_DONTNEED);
    }
#else
    (void)model_map;
    (void)model_size;
    (void)offset;
    (void)bytes;
#endif
}

static const rocm_cpu_moe_host_table *rocm_cpu_moe_find_table(
        const void *model_map,
        uint32_t layer,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    for (const rocm_cpu_moe_host_table &h : g_cpu_moe_host_tables) {
        const ds4_gpu_stream_expert_table &t = h.table;
        if (t.model_map == model_map && t.layer == layer &&
            t.gate_offset == gate_offset && t.up_offset == up_offset &&
            t.down_offset == down_offset &&
            t.gate_expert_bytes == gate_expert_bytes &&
            t.down_expert_bytes == down_expert_bytes) {
            return &h;
        }
    }
    return NULL;
}

static const char *rocm_moe_expert_source_name(void) {
    switch (g_moe_expert_source) {
    case DS4_GPU_MOE_EXPERT_SOURCE_RAM: return "RAM";
    case DS4_GPU_MOE_EXPERT_SOURCE_SSD: return "SSD";
    default: return "disabled";
    }
}

static int rocm_cpu_moe_tier_release(int tier) {
    if (tier < 0 || tier >= DS4_MAX_GPUS) return 0;
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    int has_device_owner = c.last_use || c.compact_gate || c.compact_up ||
        c.compact_down || c.slot_ptrs || c.selected_ids ||
        c.owned_selected || c.owned_weights || !c.slabs.empty() ||
        !c.orphan_aux.empty();
    for (const rocm_cpu_moe_stage &s : c.stage) {
        has_device_owner = has_device_owner || s.host || s.stream || s.ready;
    }
    if (!has_device_owner) {
        c = rocm_cpu_moe_tier_cache();
        return 1;
    }

    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d %s expert cache cannot save the current physical "
                "device for release; retaining ownership records\n",
                tier, rocm_moe_expert_source_name());
        (void)cudaGetLastError();
        return 0;
    }
    auto finish_release = [&](int result) -> int {
        const int restored = rocm_restore_physical_device_checked(
            previous, "dynamic expert-cache release");
        return result && restored;
    };
    if (!c.physical_device_valid || c.physical_device < 0) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d %s expert cache has no physical owner; retaining "
                "ownership records\n",
                tier, rocm_moe_expert_source_name());
        return finish_release(0);
    }

    /* Preflight every recorded owner before releasing anything.  A failed
     * activation must leave a wholly retryable cache, not bookkeeping that
     * still names allocations already freed on another device. */
    for (const rocm_cpu_moe_stage &s : c.stage) {
        if ((s.host || s.stream || s.ready) &&
            s.physical_device != c.physical_device) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d expert staging owner bookkeeping is inconsistent; "
                    "retaining allocations\n", tier);
            return finish_release(0);
        }
    }
    for (const rocm_cpu_moe_device_slab &s : c.slabs) {
        if (s.base && s.physical_device != c.physical_device) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d expert slab owner bookkeeping is inconsistent; "
                    "retaining allocations\n", tier);
            return finish_release(0);
        }
    }
    for (const rocm_cpu_moe_aux_owner &owner : c.orphan_aux) {
        if (!owner.ptr || owner.bytes == 0 ||
            owner.physical_device != c.physical_device) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d expert auxiliary owner bookkeeping is "
                    "inconsistent; retaining allocations\n",
                    tier);
            return finish_release(0);
        }
    }
    if (cudaSetDevice(c.physical_device) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d %s expert cache cannot activate physical device "
                "%d for release; retaining ownership records\n",
                tier, rocm_moe_expert_source_name(), c.physical_device);
        (void)cudaGetLastError();
        return finish_release(0);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d expert cache owner synchronization failed "
                "during release; retaining all owners\n",
                tier);
        (void)cudaGetLastError();
        return finish_release(0);
    }
    c.release_pending = 1;

    /* Synchronize first so a failed async upload leaves every owner record
     * intact and retryable. */
    for (rocm_cpu_moe_stage &s : c.stage) {
        if (s.pending && s.ready &&
            cudaEventSynchronize(s.ready) != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d expert staging synchronization failed during "
                    "release; retaining owners\n",
                    tier);
            (void)cudaGetLastError();
            return finish_release(0);
        }
        s.pending = 0;
    }

    uint64_t slab_accounted_bytes = 0;
    for (const rocm_cpu_moe_device_slab &s : c.slabs) {
        if (s.bytes > UINT64_MAX - slab_accounted_bytes) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d expert slab accounting overflow during "
                    "release; retaining owners\n",
                    tier);
            return finish_release(0);
        }
        slab_accounted_bytes += s.bytes;
    }
    uint64_t aux_accounted_bytes = 0;
#define DS4_ROCM_ADD_AUX_BYTES(field, bytes_) do {                       \
        const uint64_t owner_bytes = (uint64_t)(bytes_);                 \
        if (c.field && owner_bytes >                                    \
                UINT64_MAX - aux_accounted_bytes) {                     \
            return finish_release(0);                                    \
        }                                                                \
        if (c.field) aux_accounted_bytes += owner_bytes;                 \
    } while (0)
    DS4_ROCM_ADD_AUX_BYTES(compact_gate, c.compact_gate_bytes);
    DS4_ROCM_ADD_AUX_BYTES(compact_up, c.compact_gate_bytes);
    DS4_ROCM_ADD_AUX_BYTES(compact_down, c.compact_down_bytes);
    uint64_t slot_ptr_bytes = 0;
    uint64_t owned_selected_bytes = 0;
    uint64_t owned_weights_bytes = 0;
    if (!cuda_u64_mul_checked(c.slot_ptr_capacity,
                              3u * sizeof(char *), &slot_ptr_bytes) ||
        !cuda_u64_mul_checked(c.owned_pair_capacity,
                              sizeof(int32_t), &owned_selected_bytes) ||
        !cuda_u64_mul_checked(c.owned_pair_capacity,
                              sizeof(float), &owned_weights_bytes)) {
        return finish_release(0);
    }
    DS4_ROCM_ADD_AUX_BYTES(slot_ptrs, slot_ptr_bytes);
    DS4_ROCM_ADD_AUX_BYTES(selected_ids, c.selected_capacity);
    DS4_ROCM_ADD_AUX_BYTES(owned_selected, owned_selected_bytes);
    DS4_ROCM_ADD_AUX_BYTES(owned_weights, owned_weights_bytes);
#undef DS4_ROCM_ADD_AUX_BYTES
    for (const rocm_cpu_moe_aux_owner &owner : c.orphan_aux) {
        if (owner.bytes > UINT64_MAX - aux_accounted_bytes) {
            return finish_release(0);
        }
        aux_accounted_bytes += owner.bytes;
    }
    const int owner_sum_ok =
        slab_accounted_bytes <= UINT64_MAX - aux_accounted_bytes;
    const uint64_t total_accounted_bytes = owner_sum_ok
        ? slab_accounted_bytes + aux_accounted_bytes : UINT64_MAX;
    if (!owner_sum_ok ||
        (total_accounted_bytes != 0 &&
         (tier >= g_n_gpus ||
          total_accounted_bytes > g_gpu[tier].used_bytes))) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d expert allocation accounting exceeds recorded "
                "usage; "
                "retaining owners\n",
                tier);
        return finish_release(0);
    }

    int ok = 1;
    for (rocm_cpu_moe_stage &s : c.stage) {
        if (s.ready) {
            const cudaError_t err = cudaEventDestroy(s.ready);
            if (err == cudaSuccess) {
                s.ready = NULL;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d expert staging event free failed: %s; "
                        "retaining owner\n",
                        tier, cudaGetErrorString(err));
                (void)cudaGetLastError();
                ok = 0;
            }
        }
        if (!s.ready && s.stream) {
            const cudaError_t err = cudaStreamDestroy(s.stream);
            if (err == cudaSuccess) {
                s.stream = NULL;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d expert staging stream free failed: %s; "
                        "retaining owner\n",
                        tier, cudaGetErrorString(err));
                (void)cudaGetLastError();
                ok = 0;
            }
        }
        if (!s.ready && !s.stream && s.host) {
            const cudaError_t err = cudaFreeHost(s.host);
            if (err == cudaSuccess) {
                s.host = NULL;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d expert pinned staging free failed: %s; "
                        "retaining owner\n",
                        tier, cudaGetErrorString(err));
                (void)cudaGetLastError();
                ok = 0;
            }
        }
    }
    if (c.last_use) {
        const cudaError_t err = cudaEventDestroy(c.last_use);
        if (err == cudaSuccess) {
            c.last_use = NULL;
            c.last_use_recorded = 0;
        } else {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d expert last-use event free failed: %s; "
                    "retaining owner\n",
                    tier, cudaGetErrorString(err));
            (void)cudaGetLastError();
            ok = 0;
        }
    }

#define DS4_ROCM_RELEASE_MOE_PTR(field, bytes_) do {                      \
        if (c.field) {                                                     \
            const cudaError_t release_err =                               \
                cudaFree((void *)c.field);                                \
            if (release_err == cudaSuccess) {                             \
                g_gpu[tier].used_bytes -= (size_t)(bytes_);               \
                c.field = NULL;                                           \
            } else {                                                      \
                fprintf(stderr,                                           \
                        DS4_GPU_LOG_PREFIX                                \
                        "tier %d expert " #field " free failed: %s; "  \
                        "retaining owner\n",                            \
                        tier, cudaGetErrorString(release_err));            \
                (void)cudaGetLastError();                                 \
                ok = 0;                                                   \
            }                                                             \
        }                                                                 \
    } while (0)
    DS4_ROCM_RELEASE_MOE_PTR(compact_gate, c.compact_gate_bytes);
    DS4_ROCM_RELEASE_MOE_PTR(compact_up, c.compact_gate_bytes);
    DS4_ROCM_RELEASE_MOE_PTR(compact_down, c.compact_down_bytes);
    DS4_ROCM_RELEASE_MOE_PTR(slot_ptrs, slot_ptr_bytes);
    DS4_ROCM_RELEASE_MOE_PTR(selected_ids, c.selected_capacity);
    DS4_ROCM_RELEASE_MOE_PTR(owned_selected, owned_selected_bytes);
    DS4_ROCM_RELEASE_MOE_PTR(owned_weights, owned_weights_bytes);
#undef DS4_ROCM_RELEASE_MOE_PTR

    size_t retained_aux_count = 0;
    for (size_t ai = 0; ai < c.orphan_aux.size(); ai++) {
        const rocm_cpu_moe_aux_owner owner = c.orphan_aux[ai];
        const cudaError_t err = cudaFree(owner.ptr);
        if (err == cudaSuccess) {
            g_gpu[tier].used_bytes -= (size_t)owner.bytes;
        } else {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d unpublished expert auxiliary free failed: %s; "
                    "retaining owner\n",
                    tier, cudaGetErrorString(err));
            (void)cudaGetLastError();
            c.orphan_aux[retained_aux_count++] = owner;
            ok = 0;
        }
    }
    c.orphan_aux.resize(retained_aux_count);

    size_t retained_slab_count = 0;
    for (size_t si = 0; si < c.slabs.size(); si++) {
        const rocm_cpu_moe_device_slab s = c.slabs[si];
        const cudaError_t err = s.base ? cudaFree(s.base) : cudaSuccess;
        if (err == cudaSuccess) {
            if (tier < g_n_gpus) {
                g_gpu[tier].used_bytes -= (size_t)s.bytes;
            }
        } else {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d expert slab free failed on physical device %d: "
                    "%s; retaining owner and accounting\n",
                    tier, s.physical_device, cudaGetErrorString(err));
            (void)cudaGetLastError();
            c.slabs[retained_slab_count++] = s;
            ok = 0;
        }
    }
    c.slabs.resize(retained_slab_count);

    /* Cache lookup state is operational metadata, not ownership.  Once a
     * release starts, discard it so no partially torn-down cache can serve a
     * hit; retained slabs remain reachable through c.slabs for retry. */
    c.free_slots.clear();
    c.entries.clear();
    c.index.clear();
    c.allocated_slots = 0;
    for (const rocm_cpu_moe_device_slab &s : c.slabs) {
        if (UINT32_MAX - c.allocated_slots < s.slots) {
            c.allocated_slots = UINT32_MAX;
        } else {
            c.allocated_slots += s.slots;
        }
    }
    c.exec_entry_bases.clear();
    c.source_ids.clear();
    c.exec_ready = 0;
    c.exec_eager_ready = 0;
    c.exec_slot_ptrs = 0;

    if (ok) c = rocm_cpu_moe_tier_cache();
    return finish_release(ok);
}

static int rocm_cpu_moe_release_all(void) {
    /* Quarantine the source before the first owner is touched.  Individual
     * tiers may release successfully before a later tier or the host arena
     * fails, so only a global flag can prevent the partially torn-down
     * source from matching the unchanged fast path or serving new work. */
    g_cpu_moe_release_pending = 1;
    int ok = 1;
    for (int tier = 0; tier < DS4_MAX_GPUS; tier++) {
        if (!rocm_cpu_moe_tier_release(tier)) ok = 0;
    }
    if (!ok) return 0;
    if (g_cpu_moe_host_arena) {
        if (munlock(g_cpu_moe_host_arena,
                    (size_t)g_cpu_moe_host_arena_bytes) != 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "CPU MoE arena munlock failed during release: %s\n",
                    strerror(errno));
        }
        if (munmap(g_cpu_moe_host_arena,
                   (size_t)g_cpu_moe_host_arena_bytes) != 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "CPU MoE arena unmap failed; retaining ownership: %s\n",
                    strerror(errno));
            return 0;
        }
    }
    g_cpu_moe_host_arena = NULL;
    g_cpu_moe_host_arena_bytes = 0;
    if (g_moe_ssd_fd >= 0 && close(g_moe_ssd_fd) != 0) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "SSD expert descriptor close failed: %s\n",
                strerror(errno));
    }
    g_moe_ssd_fd = -1;
    g_cpu_moe_host_tables.clear();
    g_cpu_moe_offload_finalized = 0;
    memset(g_cpu_moe_cache_hits, 0, sizeof(g_cpu_moe_cache_hits));
    memset(g_cpu_moe_cache_misses, 0, sizeof(g_cpu_moe_cache_misses));
    memset(g_cpu_moe_h2d_bytes, 0, sizeof(g_cpu_moe_h2d_bytes));
    g_cpu_moe_profile_calls = 0;
    g_cpu_moe_profile_parallel_calls = 0;
    g_cpu_moe_profile_readback_seconds = 0.0;
    g_cpu_moe_profile_prepare_seconds = 0.0;
    memset(g_cpu_moe_profile_rank, 0, sizeof(g_cpu_moe_profile_rank));
    g_cpu_moe_profile_resident = rocm_cpu_moe_profile_resident_stats();
    g_cpu_moe_profile_assignment =
        rocm_cpu_moe_profile_assignment_stats();
    memset(g_moe_q8_f16_cache_limit_per_tier, 0,
           sizeof(g_moe_q8_f16_cache_limit_per_tier));
    g_moe_q8_f16_cache_limit_tiers = 0;
    g_cpu_moe_release_pending = 0;
    return 1;
}

extern "C" int ds4_gpu_set_moe_expert_source(
        ds4_gpu_moe_expert_source source,
        const uint64_t *cache_bytes_per_tier,
        uint32_t n_tiers) {
    if (source < DS4_GPU_MOE_EXPERT_SOURCE_NONE ||
        source > DS4_GPU_MOE_EXPERT_SOURCE_SSD ||
        (source != DS4_GPU_MOE_EXPERT_SOURCE_NONE &&
         (!cache_bytes_per_tier || n_tiers == 0 ||
          n_tiers > DS4_MAX_GPUS))) {
        return 0;
    }
    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (source == DS4_GPU_MOE_EXPERT_SOURCE_NONE) {
        const int ok = rocm_cpu_moe_release_all();
        if (ok) {
            g_moe_expert_source = DS4_GPU_MOE_EXPERT_SOURCE_NONE;
            g_moe_cache_budget_tiers = 0;
            memset(g_moe_cache_budget_per_tier, 0,
                   sizeof(g_moe_cache_budget_per_tier));
            g_cpu_moe_offload_enabled = 0;
        }
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return ok;
    }

    int unchanged = !g_cpu_moe_release_pending &&
        g_cpu_moe_offload_enabled &&
        g_moe_expert_source == source &&
        g_moe_cache_budget_tiers == n_tiers;
    for (uint32_t tier = 0; unchanged && tier < n_tiers; tier++) {
        unchanged = !g_cpu_moe_tier[tier].release_pending &&
                    g_moe_cache_budget_per_tier[tier] ==
                        cache_bytes_per_tier[tier];
    }
    if (unchanged) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 1;
    }
    if (!rocm_cpu_moe_release_all()) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    memset(g_moe_cache_budget_per_tier, 0,
           sizeof(g_moe_cache_budget_per_tier));
    memcpy(g_moe_cache_budget_per_tier, cache_bytes_per_tier,
           (size_t)n_tiers * sizeof(cache_bytes_per_tier[0]));
    g_moe_cache_budget_tiers = n_tiers;
    g_moe_expert_source = source;
    g_cpu_moe_offload_enabled = 1;
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" int ds4_gpu_set_moe_q8_f16_cache_limits(
        const uint64_t *cache_bytes_per_tier,
        uint32_t n_tiers) {
    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (g_cpu_moe_release_pending || !g_cpu_moe_offload_enabled ||
        !cache_bytes_per_tier ||
        n_tiers == 0 || n_tiers > DS4_MAX_GPUS ||
        n_tiers != g_moe_cache_budget_tiers) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    memcpy(g_moe_q8_f16_cache_limit_per_tier,
           cache_bytes_per_tier,
           (size_t)n_tiers * sizeof(cache_bytes_per_tier[0]));
    if (n_tiers < DS4_MAX_GPUS) {
        memset(g_moe_q8_f16_cache_limit_per_tier + n_tiers, 0,
               (DS4_MAX_GPUS - n_tiers) *
                   sizeof(g_moe_q8_f16_cache_limit_per_tier[0]));
    }
    g_moe_q8_f16_cache_limit_tiers = n_tiers;
    memset(g_q8_f16_budget_notice_printed, 0,
           sizeof(g_q8_f16_budget_notice_printed));
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" void ds4_gpu_set_cpu_moe_offload(bool enabled,
                                               uint64_t cache_bytes_per_tier) {
    uint64_t budgets[DS4_MAX_GPUS];
    uint32_t n_tiers = g_n_gpus > 0 ? (uint32_t)g_n_gpus : 1u;
    for (uint32_t tier = 0; tier < n_tiers; tier++) {
        budgets[tier] = cache_bytes_per_tier;
    }
    if (!ds4_gpu_set_moe_expert_source(
            enabled ? DS4_GPU_MOE_EXPERT_SOURCE_RAM
                    : DS4_GPU_MOE_EXPERT_SOURCE_NONE,
            enabled ? budgets : NULL,
            enabled ? n_tiers : 0u)) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "failed to %s legacy CPU MoE RAM offload\n",
                enabled ? "configure" : "disable");
    }
}

extern "C" int ds4_gpu_moe_expert_source_register_table(
        const ds4_gpu_stream_expert_table *table) {
    if (!table || !table->model_map ||
        table->n_total_expert == 0 || table->gate_expert_bytes == 0 ||
        table->down_expert_bytes == 0) {
        return 0;
    }
    uint64_t gate_bytes = 0;
    uint64_t down_bytes = 0;
    if (!cuda_u64_mul_checked(table->n_total_expert,
                              table->gate_expert_bytes, &gate_bytes) ||
        !cuda_u64_mul_checked(table->n_total_expert,
                              table->down_expert_bytes, &down_bytes) ||
        table->gate_offset > table->model_size ||
        table->up_offset > table->model_size ||
        table->down_offset > table->model_size ||
        gate_bytes > table->model_size - table->gate_offset ||
        gate_bytes > table->model_size - table->up_offset ||
        down_bytes > table->model_size - table->down_offset) {
        return 0;
    }
    uint64_t pair = 0;
    uint64_t expert_bytes = 0;
    if (!cuda_u64_mul_checked(2u, table->gate_expert_bytes, &pair) ||
        !cuda_u64_add_checked(pair, table->down_expert_bytes,
                              &expert_bytes)) {
        return 0;
    }
    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (g_cpu_moe_release_pending || !g_cpu_moe_offload_enabled ||
        g_cpu_moe_offload_finalized ||
        g_cpu_moe_host_tables.size() >= UINT32_MAX) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    for (const rocm_cpu_moe_host_table &old : g_cpu_moe_host_tables) {
        if (old.table.model_map == table->model_map &&
            old.table.layer == table->layer) {
            const int same = old.table.gate_offset == table->gate_offset &&
                old.table.up_offset == table->up_offset &&
                old.table.down_offset == table->down_offset &&
                old.table.n_total_expert == table->n_total_expert &&
                old.table.gate_expert_bytes == table->gate_expert_bytes &&
                old.table.down_expert_bytes == table->down_expert_bytes;
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return same;
        }
    }
    rocm_cpu_moe_host_table h;
    memset(&h, 0, sizeof(h));
    h.table = *table;
    h.expert_bytes = expert_bytes;
    h.cache_id = (uint32_t)g_cpu_moe_host_tables.size();
    g_cpu_moe_host_tables.push_back(h);
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" int ds4_gpu_cpu_moe_offload_register_table(
        const ds4_gpu_stream_expert_table *table) {
    return ds4_gpu_moe_expert_source_register_table(table);
}

extern "C" int ds4_gpu_moe_expert_source_finalize(void) {
    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (g_cpu_moe_release_pending) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    if (!g_cpu_moe_offload_enabled) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 1;
    }
    if (g_cpu_moe_offload_finalized) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 1;
    }
    if (g_cpu_moe_host_tables.empty()) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "%s expert source has no registered routed-expert tables\n",
                rocm_moe_expert_source_name());
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }

    const uint64_t expected_slot = g_cpu_moe_host_tables[0].expert_bytes;
    for (rocm_cpu_moe_host_table &h : g_cpu_moe_host_tables) {
        if (h.expert_bytes != expected_slot) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "%s expert source requires one expert size class "
                    "(%llu != %llu bytes at layer %u)\n",
                    rocm_moe_expert_source_name(),
                    (unsigned long long)h.expert_bytes,
                    (unsigned long long)expected_slot,
                    h.table.layer);
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
    }

    if (g_moe_expert_source == DS4_GPU_MOE_EXPERT_SOURCE_SSD) {
        struct stat st;
        const int fd_flags = g_model_fd >= 0
            ? fcntl(g_model_fd, F_GETFL) : -1;
        if (g_model_fd < 0 || fstat(g_model_fd, &st) != 0 ||
            st.st_size <= 0 || fd_flags < 0 ||
            (fd_flags & O_ACCMODE) == O_WRONLY) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "SSD expert source requires a valid open model fd\n");
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
        const uint64_t file_bytes = (uint64_t)st.st_size;
        const void *const source_map =
            g_cpu_moe_host_tables[0].table.model_map;
        if (!source_map ||
            (g_model_fd_host_base &&
             source_map != g_model_fd_host_base)) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "SSD expert source model map does not match the model fd\n");
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
        for (rocm_cpu_moe_host_table &h : g_cpu_moe_host_tables) {
            if (h.table.model_map != source_map ||
                h.table.model_size > file_bytes) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "SSD expert source layer %u has a mismatched model "
                        "map or file range\n", h.table.layer);
                pthread_mutex_unlock(&g_cpu_moe_mutex);
                return 0;
            }
            h.arena_offset = 0;
        }
        const int source_fd = dup(g_model_fd);
        if (source_fd < 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "SSD expert source could not retain the model fd: %s\n",
                    strerror(errno));
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
        (void)fcntl(source_fd, F_SETFD, FD_CLOEXEC);
        if (!g_model_fd_host_base) g_model_fd_host_base = source_map;
        g_model_file_size = file_bytes;
        g_moe_ssd_fd = source_fd;
        g_cpu_moe_offload_finalized = 1;
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "SSD expert source ready: %zu routed layers, buffered "
                "cache-miss pread into per-tier pinned staging; no full "
                "RAM expert arena\n",
                g_cpu_moe_host_tables.size());
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 1;
    }
    if (g_moe_expert_source != DS4_GPU_MOE_EXPERT_SOURCE_RAM) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }

    uint64_t total = 0;
    for (rocm_cpu_moe_host_table &h : g_cpu_moe_host_tables) {
        const uint64_t aligned = rocm_cpu_moe_align_page(total);
        uint64_t layer_bytes = 0;
        if (aligned == 0 && total != 0) {
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
        total = aligned;
        h.arena_offset = total;
        if (!cuda_u64_mul_checked(h.table.n_total_expert,
                                  h.expert_bytes, &layer_bytes) ||
            !cuda_u64_add_checked(total, layer_bytes, &total)) {
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
    }
    total = rocm_cpu_moe_align_page(total);
    if (total == 0 || total > SIZE_MAX) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }

    const uint64_t available = rocm_cpu_moe_mem_available();
    const uint64_t reserve = 6ull * 1024ull * 1024ull * 1024ull;
    if (available != 0 &&
        (available <= reserve || total > available - reserve)) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "CPU MoE offload needs %.2f GiB locked RAM plus %.2f GiB "
                "reserve, but only %.2f GiB is available\n",
                (double)total / 1073741824.0,
                (double)reserve / 1073741824.0,
                (double)available / 1073741824.0);
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    struct rlimit lock_limit;
    const int allow_unlocked =
        getenv("DS4_CPU_MOE_ALLOW_UNLOCKED") != NULL;
    if (!allow_unlocked &&
        (getrlimit(RLIMIT_MEMLOCK, &lock_limit) != 0 ||
         (lock_limit.rlim_cur != RLIM_INFINITY &&
          (uint64_t)lock_limit.rlim_cur < total))) {
        const double limit_mib =
            getrlimit(RLIMIT_MEMLOCK, &lock_limit) == 0 &&
            lock_limit.rlim_cur != RLIM_INFINITY
                ? (double)lock_limit.rlim_cur / 1048576.0
                : 0.0;
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "CPU MoE offload refuses an evictable arena: %.2f GiB must "
                "be locked but RLIMIT_MEMLOCK is %.2f MiB. Raise memlock "
                "(for example `ulimit -l unlimited`) before launch.\n",
                (double)total / 1073741824.0,
                limit_mib);
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }

    void *arena = mmap(NULL, (size_t)total, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "CPU MoE anonymous arena allocation failed (%.2f GiB): %s\n",
                (double)total / 1073741824.0, strerror(errno));
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(arena, (size_t)total, MADV_HUGEPAGE);
#endif
#ifdef MADV_DONTDUMP
    (void)madvise(arena, (size_t)total, MADV_DONTDUMP);
#endif
    g_cpu_moe_host_arena = (char *)arena;
    g_cpu_moe_host_arena_bytes = total;

    const double started = cuda_wall_sec();
    for (size_t ti = 0; ti < g_cpu_moe_host_tables.size(); ti++) {
        rocm_cpu_moe_host_table &h = g_cpu_moe_host_tables[ti];
        const ds4_gpu_stream_expert_table &t = h.table;
        char *layer_dst = g_cpu_moe_host_arena + h.arena_offset;
        for (uint32_t expert = 0; expert < t.n_total_expert; expert++) {
            char *dst = layer_dst + (uint64_t)expert * h.expert_bytes;
            const uint64_t gate_rel =
                (uint64_t)expert * t.gate_expert_bytes;
            const uint64_t down_rel =
                (uint64_t)expert * t.down_expert_bytes;
            memcpy(dst,
                   (const char *)t.model_map + t.gate_offset + gate_rel,
                   (size_t)t.gate_expert_bytes);
            memcpy(dst + t.gate_expert_bytes,
                   (const char *)t.model_map + t.up_offset + gate_rel,
                   (size_t)t.gate_expert_bytes);
            memcpy(dst + 2u * t.gate_expert_bytes,
                   (const char *)t.model_map + t.down_offset + down_rel,
                   (size_t)t.down_expert_bytes);
        }
        const uint64_t layer_bytes =
            (uint64_t)t.n_total_expert * h.expert_bytes;
        if (!allow_unlocked &&
            mlock(layer_dst, (size_t)layer_bytes) != 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "locking CPU MoE layer %u failed after %.2f GiB: %s\n",
                    t.layer,
                    (double)h.arena_offset / 1073741824.0,
                    strerror(errno));
            rocm_cpu_moe_release_all();
            g_cpu_moe_offload_enabled = 1;
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
        const uint64_t gate_table_bytes =
            (uint64_t)t.n_total_expert * t.gate_expert_bytes;
        const uint64_t down_table_bytes =
            (uint64_t)t.n_total_expert * t.down_expert_bytes;
        rocm_cpu_moe_drop_source_range(t.model_map, t.model_size,
                                       t.gate_offset, gate_table_bytes);
        rocm_cpu_moe_drop_source_range(t.model_map, t.model_size,
                                       t.up_offset, gate_table_bytes);
        rocm_cpu_moe_drop_source_range(t.model_map, t.model_size,
                                       t.down_offset, down_table_bytes);
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "CPU MoE RAM arena layer %u/%zu resident (%.2f/%.2f GiB)\n",
                t.layer,
                g_cpu_moe_host_tables.size(),
                (double)(h.arena_offset + layer_bytes) / 1073741824.0,
                (double)total / 1073741824.0);
    }
    if (allow_unlocked) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "WARNING: CPU MoE arena is not locked because "
                "DS4_CPU_MOE_ALLOW_UNLOCKED is set; swap I/O is possible\n");
    }
    g_cpu_moe_offload_finalized = 1;
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX
            "CPU MoE arena ready: %.2f GiB anonymous RAM, %zu layers, "
            "startup copy %.2fs; routed-expert cache misses are staged from "
            "anonymous %s RAM (model mapping/descriptor lifecycle unchanged)\n",
            (double)total / 1073741824.0,
            g_cpu_moe_host_tables.size(),
            cuda_wall_sec() - started,
            allow_unlocked ? "unlocked" : "locked");
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" int ds4_gpu_cpu_moe_offload_finalize(void) {
    return ds4_gpu_moe_expert_source_finalize();
}

static int rocm_cpu_moe_key_protected(
        uint64_t key,
        const std::vector<uint64_t> &protected_keys) {
    for (uint64_t k : protected_keys) {
        if (k == key) return 1;
    }
    return 0;
}

/* Expert staging does not use BLAS or generic tensor scratch.  Activate only
 * the calling thread's physical HIP context so the two TP partners can drive
 * their independent copy streams concurrently without racing the legacy
 * process-global current-tier/BLAS aliases.  The graph thread restores its
 * ordinary logical context after the fanout joins. */
static int rocm_cpu_moe_activate_transfer_tier(int tier) {
    if (tier < 0 || tier >= g_n_gpus) return 0;
    return cuda_ok(cudaSetDevice(g_gpu[tier].device_id),
                   "activate expert-transfer device");
}

static int rocm_cpu_moe_tier_init(int tier, uint64_t slot_bytes) {
    if (g_cpu_moe_release_pending || tier < 0 || tier >= g_n_gpus ||
        slot_bytes == 0) return 0;
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (c.release_pending) return 0;
    if (c.slot_bytes != 0) {
        return c.slot_bytes == slot_bytes && c.physical_device_valid &&
               c.physical_device == g_gpu[tier].device_id;
    }
    if (!rocm_cpu_moe_activate_transfer_tier(tier)) return 0;
    int physical = -1;
    if (cudaGetDevice(&physical) != cudaSuccess ||
        physical != g_gpu[tier].device_id) {
        (void)cudaGetLastError();
        return 0;
    }
    c.physical_device = physical;
    c.physical_device_valid = 1;

    if ((uint32_t)tier >= g_moe_cache_budget_tiers) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d has no configured %s expert-cache budget\n",
                tier, rocm_moe_expert_source_name());
        return 0;
    }
    uint64_t budget = g_moe_cache_budget_per_tier[tier];
    if (budget == 0) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        (void)total_bytes;
        const uint64_t reserve = 3ull * 1024ull * 1024ull * 1024ull;
        budget = (uint64_t)free_bytes > reserve
            ? (uint64_t)free_bytes - reserve : 0;
    }
    /* The engine advertises a total dynamic-MoE budget.  Reserve transient
     * compact/kernel workspace within it, and allocate that compact storage
     * before persistent slabs grow toward the remaining bound. */
    const uint64_t transient = DS4_GPU_MOE_TRANSIENT_RESERVE_BYTES;
    const uint64_t persistent = budget > transient ? budget - transient : 0;
    uint64_t slots64 = persistent / slot_bytes;
    uint64_t registered_experts = 0;
    for (const rocm_cpu_moe_host_table &h : g_cpu_moe_host_tables) {
        if (registered_experts > UINT64_MAX - h.table.n_total_expert) {
            return 0;
        }
        registered_experts += h.table.n_total_expert;
    }
    if (slots64 > registered_experts) slots64 = registered_experts;
    if (slots64 > UINT32_MAX) slots64 = UINT32_MAX;
    if (slots64 < DS4_ROCM_N_EXPERT_USED) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d %s expert cache budget %.2f GiB cannot hold %u "
                "%.2f MiB experts after the 2.00 GiB transient reserve\n",
                tier,
                rocm_moe_expert_source_name(),
                (double)budget / 1073741824.0,
                (unsigned)DS4_ROCM_N_EXPERT_USED,
                (double)slot_bytes / 1048576.0);
        return 0;
    }
    c.budget_bytes = budget;
    c.slot_bytes = slot_bytes;
    c.max_slots = (uint32_t)slots64;
    c.entries.reserve(c.max_slots);
    c.index.reserve((size_t)c.max_slots * 2u);

    for (rocm_cpu_moe_stage &s : c.stage) {
        s.physical_device = physical;
        if (cudaMallocHost(&s.host, (size_t)slot_bytes) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) !=
                cudaSuccess ||
            cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming) !=
                cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d %s expert double-buffer staging allocation "
                    "failed\n",
                    tier, rocm_moe_expert_source_name());
            (void)cudaGetLastError();
            if (!rocm_cpu_moe_tier_release(tier)) {
                g_cpu_moe_release_pending = 1;
            }
            return 0;
        }
    }
    c.stage_bytes = slot_bytes;
    if (cudaEventCreateWithFlags(&c.last_use,
                                 cudaEventDisableTiming) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d %s expert last-use event allocation failed\n",
                tier, rocm_moe_expert_source_name());
        (void)cudaGetLastError();
        if (!rocm_cpu_moe_tier_release(tier)) {
            g_cpu_moe_release_pending = 1;
        }
        return 0;
    }
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX
            "tier %d %s expert cache: %.2f GiB budget, up to %u experts, "
            "two %.2f MiB pinned staging buffers\n",
            tier,
            rocm_moe_expert_source_name(),
            (double)budget / 1073741824.0,
            c.max_slots,
            (double)slot_bytes / 1048576.0);
    return 1;
}

static int rocm_cpu_moe_slab_grow(int tier) {
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (c.allocated_slots >= c.max_slots) return 0;
    uint32_t want = c.max_slots - c.allocated_slots;
    if (want > 64u) want = 64u;
    while (want != 0u) {
        uint64_t bytes = 0;
        if (!cuda_u64_mul_checked(want, c.slot_bytes, &bytes)) {
            want >>= 1u;
            continue;
        }
        void *base = NULL;
        cudaError_t err = cudaMalloc(&base, (size_t)bytes);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            want >>= 1u;
            continue;
        }
        c.slabs.push_back({(char *)base, bytes, want,
                           c.physical_device});
        c.free_slots.reserve(c.free_slots.size() + want);
        for (uint32_t i = 0; i < want; i++) {
            c.free_slots.push_back((char *)base + (uint64_t)i * c.slot_bytes);
        }
        c.allocated_slots += want;
        g_gpu[tier].used_bytes += (size_t)bytes;
        return 1;
    }
    return 0;
}

static char *rocm_cpu_moe_slot_acquire(
        int tier,
        const std::vector<uint64_t> &protected_keys,
        int *wait_last_use) {
    if (!wait_last_use) return NULL;
    *wait_last_use = 0;
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (c.free_slots.empty() && c.allocated_slots < c.max_slots) {
        (void)rocm_cpu_moe_slab_grow(tier);
    }
    if (!c.free_slots.empty()) {
        char *slot = c.free_slots.back();
        c.free_slots.pop_back();
        return slot;
    }

    size_t victim = SIZE_MAX;
    uint64_t oldest = UINT64_MAX;
    for (size_t i = 0; i < c.entries.size(); i++) {
        if (rocm_cpu_moe_key_protected(c.entries[i].key,
                                       protected_keys)) {
            continue;
        }
        if (c.entries[i].last_used < oldest) {
            oldest = c.entries[i].last_used;
            victim = i;
        }
    }
    if (victim == SIZE_MAX) return NULL;

    /* The preceding routed kernel may still consume this slot.  The upload
     * stream will wait on the cache's last-use event before overwriting it;
     * do not device-synchronize here, because the current layer's independent
     * shared expert may already be running on the default stream. */
    *wait_last_use = c.last_use_recorded;
    char *slot = c.entries[victim].base;
    c.index.erase(c.entries[victim].key);
    const size_t last = c.entries.size() - 1u;
    if (victim != last) {
        c.entries[victim] = c.entries[last];
        c.index[c.entries[victim].key] = victim;
    }
    c.entries.pop_back();
    return slot;
}

/* A replacement victim is removed from the lookup table before its new bytes
 * are read or uploaded.  On a later failure, return the unpublished slot only
 * after every possible prior consumer/copy is known complete.  Otherwise the
 * slab remains the owner and the slot is deliberately quarantined until
 * checked teardown; it must never silently disappear from both accounting and
 * the reusable free list. */
static int rocm_cpu_moe_recover_acquired_slot(
        int tier,
        rocm_cpu_moe_stage &stage,
        char *slot,
        int wait_last_use,
        int stream_work_enqueued,
        const char *what) {
    if (!slot || tier < 0 || tier >= g_n_gpus) return 0;
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    cudaError_t sync_err = cudaSuccess;
    if (stream_work_enqueued) {
        sync_err = cudaStreamSynchronize(stage.stream);
    } else if (wait_last_use) {
        sync_err = c.last_use
            ? cudaEventSynchronize(c.last_use)
            : cudaErrorInvalidValue;
    }
    if (sync_err == cudaSuccess) {
        c.free_slots.push_back(slot);
        return 1;
    }
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX
            "tier %d %s expert slot recovery after %s failed: %s; "
            "slot quarantined\n",
            tier, rocm_moe_expert_source_name(),
            what ? what : "upload failure", cudaGetErrorString(sync_err));
    (void)cudaGetLastError();
    c.release_pending = 1;
    g_cpu_moe_release_pending = 1;
    return 0;
}

static int rocm_cpu_moe_mark_exec_inflight(int tier) {
    if (tier < 0 || tier >= g_n_gpus) return 0;
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (!c.last_use || !c.physical_device_valid ||
        !ds4_rocm_activate_device_context(tier)) {
        return 0;
    }
    const cudaError_t err = cudaEventRecord(c.last_use, 0);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d expert last-use event record failed: %s\n",
                tier, cudaGetErrorString(err));
        (void)cudaGetLastError();
        c.release_pending = 1;
        g_cpu_moe_release_pending = 1;
        return 0;
    }
    c.last_use_recorded = 1;
    return 1;
}

static int rocm_cpu_moe_aux_reserve_rollback_records(
        rocm_cpu_moe_tier_cache &c, size_t additional) {
    if (additional > SIZE_MAX - c.orphan_aux.size()) return 0;
    try {
        c.orphan_aux.reserve(c.orphan_aux.size() + additional);
    } catch (...) {
        return 0;
    }
    return 1;
}

static int rocm_cpu_moe_aux_alloc(
        int tier, void **ptr, uint64_t bytes) {
    if (!ptr || tier < 0 || tier >= g_n_gpus || bytes == 0 ||
        bytes > SIZE_MAX || bytes > SIZE_MAX - g_gpu[tier].used_bytes) {
        return 0;
    }
    *ptr = NULL;
    const cudaError_t err = cudaMalloc(ptr, (size_t)bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    g_gpu[tier].used_bytes += (size_t)bytes;
    return 1;
}

/* Roll back an unpublished auxiliary allocation.  Callers reserve enough
 * orphan_aux capacity before allocating, so a failed cudaFree can always be
 * recorded without another allocation. */
static void rocm_cpu_moe_aux_rollback(
        int tier, void *ptr, uint64_t bytes) {
    if (!ptr) return;
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    const cudaError_t err = cudaFree(ptr);
    if (err == cudaSuccess) {
        if (bytes > g_gpu[tier].used_bytes) abort();
        g_gpu[tier].used_bytes -= (size_t)bytes;
        return;
    }
    (void)cudaGetLastError();
    try {
        c.orphan_aux.push_back({ptr, bytes, c.physical_device});
    } catch (...) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "FATAL: cannot retain unpublished tier %d expert owner\n",
                tier);
        abort();
    }
    c.release_pending = 1;
    g_cpu_moe_release_pending = 1;
}

static int rocm_cpu_moe_aux_release_active(
        int tier, void *ptr, uint64_t bytes, const char *what) {
    if (!ptr) return 1;
    const cudaError_t err = cudaFree(ptr);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d old expert %s free failed: %s; retaining owner\n",
                tier, what ? what : "auxiliary",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        g_cpu_moe_tier[tier].release_pending = 1;
        g_cpu_moe_release_pending = 1;
        return 0;
    }
    if (bytes > g_gpu[tier].used_bytes) abort();
    g_gpu[tier].used_bytes -= (size_t)bytes;
    return 1;
}

static int rocm_cpu_moe_ensure_compact(
        int tier,
        uint64_t gate_bytes,
        uint64_t down_bytes,
        uint64_t selected_bytes) {
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    const int grow_gate = c.compact_gate_bytes < gate_bytes;
    const int grow_down = c.compact_down_bytes < down_bytes;
    const int grow_selected = c.selected_capacity < selected_bytes;
    if (!grow_gate && !grow_down && !grow_selected) return 1;

    if (!rocm_cpu_moe_aux_reserve_rollback_records(c, 4u)) return 0;
    char *new_gate = NULL;
    char *new_up = NULL;
    char *new_down = NULL;
    int32_t *new_selected = NULL;
    int allocated = 1;
    if (grow_gate) {
        allocated = rocm_cpu_moe_aux_alloc(
                        tier, (void **)&new_gate, gate_bytes) &&
                    rocm_cpu_moe_aux_alloc(
                        tier, (void **)&new_up, gate_bytes);
    }
    if (allocated && grow_down) {
        allocated = rocm_cpu_moe_aux_alloc(
            tier, (void **)&new_down, down_bytes);
    }
    if (allocated && grow_selected) {
        allocated = rocm_cpu_moe_aux_alloc(
            tier, (void **)&new_selected, selected_bytes);
    }
    if (!allocated || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        rocm_cpu_moe_aux_rollback(tier, new_gate, gate_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_up, gate_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_down, down_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_selected, selected_bytes);
        return 0;
    }

    int old_released = 1;
    if (grow_gate && c.compact_gate) {
        if (rocm_cpu_moe_aux_release_active(
                    tier, c.compact_gate, c.compact_gate_bytes,
                    "compact gate")) {
            c.compact_gate = NULL;
        } else {
            old_released = 0;
        }
    }
    if (grow_gate && c.compact_up) {
        if (rocm_cpu_moe_aux_release_active(
                    tier, c.compact_up, c.compact_gate_bytes,
                    "compact up")) {
            c.compact_up = NULL;
        } else {
            old_released = 0;
        }
    }
    if (grow_down && c.compact_down) {
        if (rocm_cpu_moe_aux_release_active(
                    tier, c.compact_down, c.compact_down_bytes,
                    "compact down")) {
            c.compact_down = NULL;
        } else {
            old_released = 0;
        }
    }
    if (grow_selected && c.selected_ids) {
        if (rocm_cpu_moe_aux_release_active(
                    tier, c.selected_ids, c.selected_capacity,
                    "selected IDs")) {
            c.selected_ids = NULL;
        } else {
            old_released = 0;
        }
    }
    if (!old_released) {
        rocm_cpu_moe_aux_rollback(tier, new_gate, gate_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_up, gate_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_down, down_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_selected, selected_bytes);
        return 0;
    }
    if (grow_gate) {
        c.compact_gate = new_gate;
        c.compact_up = new_up;
        c.compact_gate_bytes = gate_bytes;
    }
    if (grow_down) {
        c.compact_down = new_down;
        c.compact_down_bytes = down_bytes;
    }
    if (grow_selected) {
        c.selected_ids = new_selected;
        c.selected_capacity = selected_bytes;
    }
    return 1;
}

/* Decode keeps each selected expert in its persistent LRU slot.  A tiny
 * pointer table lets the routed kernels address those slots directly instead
 * of copying gate/up/down into a contiguous transient image every token.  The
 * explicit =0 rollback is useful for output parity and performance bisects;
 * multi-token execution deliberately retains the contiguous batch path. */
static int rocm_cpu_moe_decode_slot_ptrs_enabled(uint32_t n_tokens) {
    const char *env = getenv("DS4_ROCM_CPU_MOE_SLOT_PTRS");
    return n_tokens == 1u && (!env || strcmp(env, "0") != 0);
}

static int rocm_cpu_moe_ensure_decode_slot_ptrs(
        int tier,
        uint64_t pointer_count,
        uint64_t selected_bytes) {
    if (tier < 0 || tier >= g_n_gpus || pointer_count == 0u ||
        pointer_count > SIZE_MAX / (3u * sizeof(char *)) ||
        selected_bytes > SIZE_MAX) {
        return 0;
    }
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    const int grow_ptrs = c.slot_ptr_capacity < pointer_count;
    const int grow_selected = c.selected_capacity < selected_bytes;
    if (!grow_ptrs && !grow_selected) return 1;

    if (!rocm_cpu_moe_aux_reserve_rollback_records(c, 2u)) return 0;
    const uint64_t ptr_bytes =
        3u * pointer_count * sizeof(char *);
    const char **new_ptrs = NULL;
    int32_t *new_selected = NULL;
    int allocated = 1;
    if (grow_ptrs) {
        allocated = rocm_cpu_moe_aux_alloc(
            tier, (void **)&new_ptrs, ptr_bytes);
    }
    if (allocated && grow_selected) {
        allocated = rocm_cpu_moe_aux_alloc(
            tier, (void **)&new_selected, selected_bytes);
    }
    if (!allocated || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        rocm_cpu_moe_aux_rollback(tier, (void *)new_ptrs, ptr_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_selected, selected_bytes);
        return 0;
    }
    int old_released = 1;
    if (grow_ptrs) {
        if (c.slot_ptrs) {
            const uint64_t old_bytes =
                3u * c.slot_ptr_capacity * sizeof(char *);
            if (rocm_cpu_moe_aux_release_active(
                        tier, (void *)c.slot_ptrs, old_bytes,
                        "decode pointer table")) {
                c.slot_ptrs = NULL;
            } else {
                old_released = 0;
            }
        }
    }
    if (grow_selected && c.selected_ids) {
        if (rocm_cpu_moe_aux_release_active(
                    tier, c.selected_ids, c.selected_capacity,
                    "selected IDs")) {
            c.selected_ids = NULL;
        } else {
            old_released = 0;
        }
    }
    if (!old_released) {
        rocm_cpu_moe_aux_rollback(tier, (void *)new_ptrs, ptr_bytes);
        rocm_cpu_moe_aux_rollback(tier, new_selected, selected_bytes);
        return 0;
    }
    if (grow_ptrs) {
        c.slot_ptrs = new_ptrs;
        c.slot_ptr_capacity = pointer_count;
    }
    if (grow_selected) {
        c.selected_ids = new_selected;
        c.selected_capacity = selected_bytes;
    }
    return 1;
}

/* Batch CPU-MoE TP divides each row's six routing positions 3/3, matching
 * decode.  Keep the packed position halves out of the general kernel scratch:
 * routed_moe_launch reuses that scratch while these tensors remain live. */
static int rocm_cpu_moe_ensure_owned_pairs(
        int tier,
        uint64_t pairs,
        ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights) {
    if (tier < 0 || tier >= g_n_gpus || pairs == 0 ||
        pairs > SIZE_MAX / sizeof(float) || !selected || !weights ||
        !ds4_rocm_activate_device_context(tier)) {
        return 0;
    }
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (c.owned_pair_capacity < pairs) {
        if (!rocm_cpu_moe_aux_reserve_rollback_records(c, 2u)) return 0;
        const uint64_t selected_bytes = pairs * sizeof(int32_t);
        const uint64_t weights_bytes = pairs * sizeof(float);
        int32_t *new_selected = NULL;
        float *new_weights = NULL;
        int allocated = rocm_cpu_moe_aux_alloc(
            tier, (void **)&new_selected, selected_bytes);
        if (allocated) {
            allocated = rocm_cpu_moe_aux_alloc(
                tier, (void **)&new_weights, weights_bytes);
        }
        if (!allocated || cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            rocm_cpu_moe_aux_rollback(
                tier, new_selected, selected_bytes);
            rocm_cpu_moe_aux_rollback(
                tier, new_weights, weights_bytes);
            return 0;
        }
        int old_released = 1;
        const uint64_t old_selected_bytes =
            c.owned_pair_capacity * sizeof(int32_t);
        const uint64_t old_weights_bytes =
            c.owned_pair_capacity * sizeof(float);
        if (c.owned_selected) {
            if (rocm_cpu_moe_aux_release_active(
                        tier, c.owned_selected, old_selected_bytes,
                        "owned selected IDs")) {
                c.owned_selected = NULL;
            } else {
                old_released = 0;
            }
        }
        if (c.owned_weights) {
            if (rocm_cpu_moe_aux_release_active(
                        tier, c.owned_weights, old_weights_bytes,
                        "owned route weights")) {
                c.owned_weights = NULL;
            } else {
                old_released = 0;
            }
        }
        if (!old_released) {
            rocm_cpu_moe_aux_rollback(
                tier, new_selected, selected_bytes);
            rocm_cpu_moe_aux_rollback(
                tier, new_weights, weights_bytes);
            return 0;
        }
        c.owned_selected = new_selected;
        c.owned_weights = new_weights;
        c.owned_pair_capacity = pairs;
    }
    selected->ptr = c.owned_selected;
    selected->bytes = pairs * sizeof(int32_t);
    selected->owner = 0;
    selected->device_id = tier;
    weights->ptr = c.owned_weights;
    weights->bytes = pairs * sizeof(float);
    weights->owner = 0;
    weights->device_id = tier;
    return 1;
}

static int rocm_cpu_moe_prepare_from_ids(
        const rocm_cpu_moe_host_table *host,
        const int32_t *ids,
        uint32_t n_tokens,
        uint32_t n_selected,
        int tier,
        int slot_ptr_decode) {
    if (!host || !ids || n_tokens == 0 || n_selected == 0 ||
        tier < 0 || tier >= g_n_gpus) {
        return 0;
    }
    const uint64_t pair_count = (uint64_t)n_tokens * n_selected;
    if (pair_count > SIZE_MAX / sizeof(int32_t)) return 0;
    if (!rocm_cpu_moe_activate_transfer_tier(tier) ||
        !rocm_cpu_moe_tier_init(tier, host->expert_bytes)) {
        return 0;
    }
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    const ds4_gpu_stream_expert_table &table = host->table;
    /* Compact buffers are reused in place.  A failed refill must never make
     * a previous execution descriptor look valid for partially overwritten
     * weights. */
    c.exec_ready = 0;
    c.exec_eager_ready = 0;
    c.exec_slot_ptrs = 0;
    c.exec_original_rank_count = 0;
    c.exec_home_rank_mask = 0;
    c.exec_cache_aware_assignment = 0;
    memset(&c.exec_weights_tensor, 0, sizeof(c.exec_weights_tensor));
    c.exec_entry_bases.clear();

    std::vector<int32_t> unique;
    std::vector<int32_t> remapped((size_t)pair_count);
    int32_t slot_by_expert[DS4_ROCM_MAX_N_EXPERT];
    for (uint32_t i = 0; i < DS4_ROCM_MAX_N_EXPERT; i++) {
        slot_by_expert[i] = -1;
    }
    for (uint64_t i = 0; i < pair_count; i++) {
        const int32_t expert = ids[i];
        if (expert < 0) {
            remapped[(size_t)i] = -1;
            continue;
        }
        if ((uint32_t)expert >= table.n_total_expert ||
            (uint32_t)expert >= DS4_ROCM_MAX_N_EXPERT) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "%s expert source selected expert %d is outside layer "
                    "%u table\n",
                    rocm_moe_expert_source_name(), expert, table.layer);
            return 0;
        }
        int32_t compact = slot_by_expert[(uint32_t)expert];
        if (compact < 0) {
            compact = (int32_t)unique.size();
            slot_by_expert[(uint32_t)expert] = compact;
            unique.push_back(expert);
        }
        remapped[(size_t)i] = compact;
    }
    if (unique.size() > c.max_slots) return 0;

    /* Reserve execution metadata before persistent expert slabs.  Decode only
     * needs remapped IDs and three pointer banks; batch/prefill retains the
     * contiguous compact image used by its existing kernels. */
    const uint64_t compact_count = unique.empty() ? 1u : unique.size();
    slot_ptr_decode = slot_ptr_decode &&
        rocm_cpu_moe_decode_slot_ptrs_enabled(n_tokens);
    uint64_t compact_gate_bytes = 0;
    uint64_t compact_down_bytes = 0;
    if (slot_ptr_decode) {
        if (!rocm_cpu_moe_ensure_decode_slot_ptrs(
                    tier, compact_count,
                    pair_count * sizeof(int32_t))) {
            return 0;
        }
    } else {
        if (!cuda_u64_mul_checked(compact_count,
                                  table.gate_expert_bytes,
                                  &compact_gate_bytes) ||
            !cuda_u64_mul_checked(compact_count,
                                  table.down_expert_bytes,
                                  &compact_down_bytes) ||
            !rocm_cpu_moe_ensure_compact(
                    tier, compact_gate_bytes, compact_down_bytes,
                    pair_count * sizeof(int32_t))) {
            return 0;
        }
    }

    std::vector<uint64_t> protected_keys;
    protected_keys.reserve(unique.size());
    for (int32_t expert : unique) {
        protected_keys.push_back(((uint64_t)host->cache_id << 32u) |
                                 (uint32_t)expert);
    }
    std::vector<char *> entry_bases(unique.size());
    uint32_t stage_index = 0;
    struct pending_expert_upload {
        int valid;
        rocm_cpu_moe_device_entry entry;
    } pending_upload[2] = {};

    /* An expert becomes a cache hit only after its async H2D copy has
     * completed successfully.  Publishing at enqueue time lets an async
     * copy error leave a partial slot in c.index, so a retry can consume
     * corrupt weights.  Two stages still overlap; each stage is committed
     * when it must be reused and the final pair is committed together. */
    auto complete_stage_upload = [&](uint32_t si) -> int {
        rocm_cpu_moe_stage &stage = c.stage[si];
        if (stage.pending) {
            const cudaError_t err = cudaEventSynchronize(stage.ready);
            if (err != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d %s expert upload completion failed: %s; "
                        "slot quarantined\n",
                        tier, rocm_moe_expert_source_name(),
                        cudaGetErrorString(err));
                (void)cudaGetLastError();
                /* Keep pending set so cleanup/retry will synchronize the
                 * owning stream again.  The unpublished slot remains owned
                 * by its slab but is deliberately not reusable. */
                pending_upload[si].valid = 0;
                return 0;
            }
            stage.pending = 0;
        }
        if (pending_upload[si].valid) {
            const rocm_cpu_moe_device_entry entry =
                pending_upload[si].entry;
            c.entries.push_back(entry);
            c.index[entry.key] = c.entries.size() - 1u;
            g_cpu_moe_cache_misses[tier]++;
            g_cpu_moe_h2d_bytes[tier] += host->expert_bytes;
            pending_upload[si].valid = 0;
        }
        return 1;
    };
    auto complete_all_uploads = [&]() -> int {
        int ok = 1;
        for (uint32_t si = 0; si < 2u; si++) {
            if (!complete_stage_upload(si)) ok = 0;
        }
        return ok;
    };

    for (size_t u = 0; u < unique.size(); u++) {
        const uint64_t key = protected_keys[u];
        auto found = c.index.find(key);
        if (found != c.index.end()) {
            rocm_cpu_moe_device_entry &entry = c.entries[found->second];
            entry_bases[u] = entry.base;
            entry.last_used = ++c.clock;
            g_cpu_moe_cache_hits[tier]++;
            continue;
        }

        int wait_last_use = 0;
        char *slot = rocm_cpu_moe_slot_acquire(
                tier, protected_keys, &wait_last_use);
        if (!slot) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d %s expert cache cannot acquire an expert slot\n",
                    tier, rocm_moe_expert_source_name());
            (void)complete_all_uploads();
            return 0;
        }
        const uint32_t si = stage_index++ & 1u;
        rocm_cpu_moe_stage &stage = c.stage[si];
        if (!complete_stage_upload(si)) {
            (void)rocm_cpu_moe_recover_acquired_slot(
                tier, stage, slot, wait_last_use, 0,
                "prior stage completion failure");
            (void)complete_all_uploads();
            return 0;
        }
        if (wait_last_use) {
#ifdef __HIP_PLATFORM_AMD__
            const cudaError_t wait_err = hipStreamWaitEvent(
                    stage.stream, c.last_use, 0);
#else
            const cudaError_t wait_err = cudaStreamWaitEvent(
                    stage.stream, c.last_use, 0);
#endif
            if (wait_err != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d expert eviction ordering failed: %s\n",
                        tier, cudaGetErrorString(wait_err));
                (void)cudaGetLastError();
                (void)rocm_cpu_moe_recover_acquired_slot(
                    tier, stage, slot, wait_last_use, 0,
                    "last-use wait failure");
                (void)complete_all_uploads();
                return 0;
            }
        }
        const uint64_t expert = (uint32_t)unique[u];
        if (g_moe_expert_source == DS4_GPU_MOE_EXPERT_SOURCE_RAM) {
            if (!g_cpu_moe_host_arena) {
                (void)rocm_cpu_moe_recover_acquired_slot(
                    tier, stage, slot, wait_last_use, wait_last_use,
                    "missing RAM source");
                (void)complete_all_uploads();
                return 0;
            }
            const char *source = g_cpu_moe_host_arena + host->arena_offset +
                expert * host->expert_bytes;
            memcpy(stage.host, source, (size_t)host->expert_bytes);
        } else if (g_moe_expert_source ==
                   DS4_GPU_MOE_EXPERT_SOURCE_SSD) {
            const uint64_t gate_rel = expert * table.gate_expert_bytes;
            const uint64_t down_rel = expert * table.down_expert_bytes;
            char *stage_bytes = (char *)stage.host;
            errno = 0;
            if (g_moe_ssd_fd < 0 ||
                !cuda_pread_full(g_moe_ssd_fd, stage_bytes,
                                 table.gate_expert_bytes,
                                 table.gate_offset + gate_rel) ||
                !cuda_pread_full(g_moe_ssd_fd,
                                 stage_bytes + table.gate_expert_bytes,
                                 table.gate_expert_bytes,
                                 table.up_offset + gate_rel) ||
                !cuda_pread_full(
                    g_moe_ssd_fd,
                    stage_bytes + 2u * table.gate_expert_bytes,
                    table.down_expert_bytes,
                    table.down_offset + down_rel)) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d SSD expert cache pread failed for layer "
                        "%u expert %llu: %s\n",
                        tier, table.layer,
                        (unsigned long long)expert,
                        errno ? strerror(errno) : "unexpected EOF");
                (void)rocm_cpu_moe_recover_acquired_slot(
                    tier, stage, slot, wait_last_use, wait_last_use,
                    "SSD pread failure");
                (void)complete_all_uploads();
                return 0;
            }
        } else {
            (void)rocm_cpu_moe_recover_acquired_slot(
                tier, stage, slot, wait_last_use, wait_last_use,
                "invalid expert source");
            (void)complete_all_uploads();
            return 0;
        }
        cudaError_t err = cudaMemcpyAsync(slot,
                                          stage.host,
                                          (size_t)host->expert_bytes,
                                          cudaMemcpyHostToDevice,
                                          stage.stream);
        if (err == cudaSuccess) err = cudaEventRecord(stage.ready,
                                                       stage.stream);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d %s expert upload failed: %s\n",
                    tier, rocm_moe_expert_source_name(),
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            (void)rocm_cpu_moe_recover_acquired_slot(
                tier, stage, slot, wait_last_use, 1,
                "H2D upload failure");
            (void)complete_all_uploads();
            return 0;
        }
        stage.pending = 1;
        pending_upload[si].valid = 1;
        pending_upload[si].entry = {key, slot, ++c.clock};
        entry_bases[u] = slot;
    }

    if (!complete_all_uploads()) return 0;
    if (slot_ptr_decode) {
        std::vector<const char *> gate_ptrs((size_t)compact_count, NULL);
        std::vector<const char *> up_ptrs((size_t)compact_count, NULL);
        std::vector<const char *> down_ptrs((size_t)compact_count, NULL);
        for (size_t u = 0; u < unique.size(); u++) {
            gate_ptrs[u] = entry_bases[u];
            up_ptrs[u] =
                entry_bases[u] + table.gate_expert_bytes;
            down_ptrs[u] =
                entry_bases[u] + 2u * table.gate_expert_bytes;
        }
        const size_t pointer_bytes =
            (size_t)compact_count * sizeof(const char *);
        cudaError_t err = cudaMemcpyAsync(
                c.slot_ptrs, gate_ptrs.data(), pointer_bytes,
                cudaMemcpyHostToDevice, 0);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                    c.slot_ptrs + c.slot_ptr_capacity,
                    up_ptrs.data(), pointer_bytes,
                    cudaMemcpyHostToDevice, 0);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                    c.slot_ptrs + 2u * c.slot_ptr_capacity,
                    down_ptrs.data(), pointer_bytes,
                    cudaMemcpyHostToDevice, 0);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(
                    c.selected_ids, remapped.data(),
                    (size_t)pair_count * sizeof(int32_t),
                    cudaMemcpyHostToDevice, 0);
        }
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        c.selected_tensor.ptr = c.selected_ids;
    } else {
        for (size_t u = 0; u < unique.size(); u++) {
            const char *base = entry_bases[u];
            cudaError_t err = cudaMemcpyAsync(
                    c.compact_gate + (uint64_t)u * table.gate_expert_bytes,
                    base,
                    (size_t)table.gate_expert_bytes,
                    cudaMemcpyDeviceToDevice,
                    0);
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(
                        c.compact_up + (uint64_t)u * table.gate_expert_bytes,
                        base + table.gate_expert_bytes,
                        (size_t)table.gate_expert_bytes,
                        cudaMemcpyDeviceToDevice,
                        0);
            }
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(
                        c.compact_down + (uint64_t)u * table.down_expert_bytes,
                        base + 2u * table.gate_expert_bytes,
                        (size_t)table.down_expert_bytes,
                        cudaMemcpyDeviceToDevice,
                        0);
            }
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                return 0;
            }
        }
        if (cudaMemcpyAsync(c.selected_ids,
                            remapped.data(),
                            (size_t)pair_count * sizeof(int32_t),
                            cudaMemcpyHostToDevice,
                            0) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        c.selected_tensor.ptr = c.selected_ids;
    }
    c.selected_tensor.bytes = pair_count * sizeof(int32_t);
    c.selected_tensor.owner = 0;
    c.selected_tensor.device_id = tier;
    c.source_ids.assign(ids, ids + pair_count);
    c.exec_layer = table.layer;
    c.exec_cache_id = host->cache_id;
    c.exec_tokens = n_tokens;
    c.exec_selected = n_selected;
    c.exec_unique = (uint32_t)compact_count;
    c.exec_entry_bases = entry_bases;
    c.exec_entry_bases.resize((size_t)compact_count, NULL);
    c.exec_slot_ptrs = slot_ptr_decode;
    c.exec_ready = 1;
    return 1;
}

static int rocm_cpu_moe_ids_have_cache_miss(
        const rocm_cpu_moe_host_table *host,
        const int32_t *ids,
        uint32_t count,
        int tier) {
    if (!host || !ids || tier < 0 || tier >= g_n_gpus) return 1;
    const rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (c.slot_bytes == 0 || c.release_pending) return 1;
    for (uint32_t i = 0; i < count; i++) {
        if (ids[i] < 0) continue;
        const uint64_t key = ((uint64_t)host->cache_id << 32u) |
                             (uint32_t)ids[i];
        if (c.index.find(key) == c.index.end()) return 1;
    }
    return 0;
}

static void rocm_cpu_moe_profile_add(uint64_t *value, uint64_t add) {
    if (!value) return;
    *value = add > UINT64_MAX - *value ? UINT64_MAX : *value + add;
}

/* Called only while g_cpu_moe_mutex is held and before either tier is
 * prepared.  Looking up the already-built cache indices is observational:
 * it neither advances LRU clocks nor changes replacement order. */
static void rocm_cpu_moe_profile_note_ranks(
        const rocm_cpu_moe_host_table *host,
        const int32_t *ids,
        uint32_t n_selected,
        uint32_t home_count,
        int home_tier,
        int peer_tier) {
    if (!host || !ids || home_tier < 0 || home_tier >= g_n_gpus ||
        peer_tier < 0 || peer_tier >= g_n_gpus) {
        return;
    }
    const rocm_cpu_moe_tier_cache &home = g_cpu_moe_tier[home_tier];
    const rocm_cpu_moe_tier_cache &peer = g_cpu_moe_tier[peer_tier];
    const uint32_t ranks =
        n_selected < DS4_ROCM_CPU_MOE_COORDINATOR_SELECTED_MAX
        ? n_selected : DS4_ROCM_CPU_MOE_COORDINATOR_SELECTED_MAX;
    for (uint32_t rank = 0; rank < ranks; rank++) {
        const int32_t expert = ids[rank];
        if (expert < 0 || (uint32_t)expert >= host->table.n_total_expert) {
            continue;
        }
        const uint64_t key = ((uint64_t)host->cache_id << 32u) |
                             (uint32_t)expert;
        const int on_home = home.index.find(key) != home.index.end();
        const int on_peer = peer.index.find(key) != peer.index.end();
        const int assigned_home = rank < home_count;
        const int on_assigned = assigned_home ? on_home : on_peer;
        const int on_other = assigned_home ? on_peer : on_home;
        rocm_cpu_moe_profile_rank_stats &s = g_cpu_moe_profile_rank[rank];
        rocm_cpu_moe_profile_add(&s.samples, 1u);
        if (on_assigned) {
            rocm_cpu_moe_profile_add(&s.assigned_hits, 1u);
        } else if (on_other) {
            rocm_cpu_moe_profile_add(
                    &s.assigned_miss_other_hit, 1u);
        } else {
            rocm_cpu_moe_profile_add(&s.miss_neither, 1u);
        }
        if (on_home && on_peer) {
            rocm_cpu_moe_profile_add(&s.both, 1u);
        } else if (on_home) {
            rocm_cpu_moe_profile_add(&s.home_only, 1u);
        } else if (on_peer) {
            rocm_cpu_moe_profile_add(&s.peer_only, 1u);
        }
    }
}

struct rocm_cpu_moe_profile_assignment_score {
    uint32_t home_misses;
    uint32_t peer_misses;
    uint32_t total_misses;
    uint32_t max_tier_misses;
    uint32_t home_mask;
};

static uint32_t rocm_cpu_moe_profile_mask_popcount(uint32_t mask) {
    uint32_t count = 0;
    while (mask != 0) {
        count += mask & 1u;
        mask >>= 1u;
    }
    return count;
}

/* Score the actual unique expert uploads implied by an original-rank mask.
 * Repeated ranks assigned to one tier share one cache lookup/upload, just as
 * rocm_cpu_moe_prepare_from_ids compacts them before staging. */
static rocm_cpu_moe_profile_assignment_score
rocm_cpu_moe_profile_score_assignment(
        const rocm_cpu_moe_host_table *host,
        const int32_t ids[DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS],
        uint32_t home_mask,
        int home_tier,
        int peer_tier) {
    rocm_cpu_moe_profile_assignment_score score = {};
    score.home_mask = home_mask;
    const rocm_cpu_moe_tier_cache &home = g_cpu_moe_tier[home_tier];
    const rocm_cpu_moe_tier_cache &peer = g_cpu_moe_tier[peer_tier];
    for (uint32_t rank = 0;
         rank < DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS; rank++) {
        const int32_t expert = ids[rank];
        if (expert < 0) continue;
        const int assigned_home = (home_mask & (1u << rank)) != 0;
        int duplicate = 0;
        for (uint32_t previous = 0; previous < rank; previous++) {
            if (ids[previous] != expert) continue;
            const int previous_home =
                (home_mask & (1u << previous)) != 0;
            if (previous_home == assigned_home) {
                duplicate = 1;
                break;
            }
        }
        if (duplicate) continue;
        const uint64_t key = ((uint64_t)host->cache_id << 32u) |
                             (uint32_t)expert;
        const rocm_cpu_moe_tier_cache &assigned =
            assigned_home ? home : peer;
        if (assigned.index.find(key) != assigned.index.end()) continue;
        if (assigned_home) {
            score.home_misses++;
        } else {
            score.peer_misses++;
        }
    }
    score.total_misses = score.home_misses + score.peer_misses;
    score.max_tier_misses = score.home_misses > score.peer_misses
        ? score.home_misses : score.peer_misses;
    return score;
}

static int rocm_cpu_moe_profile_score_better_total_first(
        const rocm_cpu_moe_profile_assignment_score &candidate,
        const rocm_cpu_moe_profile_assignment_score &current) {
    return candidate.total_misses < current.total_misses ||
        (candidate.total_misses == current.total_misses &&
         candidate.max_tier_misses < current.max_tier_misses);
}

static int rocm_cpu_moe_profile_score_better_max_first(
        const rocm_cpu_moe_profile_assignment_score &candidate,
        const rocm_cpu_moe_profile_assignment_score &current) {
    return candidate.max_tier_misses < current.max_tier_misses ||
        (candidate.max_tier_misses == current.max_tier_misses &&
         candidate.total_misses < current.total_misses);
}

static int rocm_cpu_moe_cache_aware_assignment_enabled(void) {
    const char *env = getenv("DS4_ROCM_CPU_MOE_CACHE_AWARE_ASSIGNMENT");
    return !env || strcmp(env, "0") != 0;
}

static rocm_cpu_moe_profile_assignment_score
rocm_cpu_moe_choose_balanced_assignment_max_first(
        const rocm_cpu_moe_host_table *host,
        const int32_t *ids,
        int home_tier,
        int peer_tier) {
    rocm_cpu_moe_profile_assignment_score best =
        rocm_cpu_moe_profile_score_assignment(
                host, ids, 0x07u, home_tier, peer_tier);
    for (uint32_t mask = 0;
         mask < (1u << DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS);
         mask++) {
        if (rocm_cpu_moe_profile_mask_popcount(mask) != 3u) continue;
        const rocm_cpu_moe_profile_assignment_score candidate =
            rocm_cpu_moe_profile_score_assignment(
                    host, ids, mask, home_tier, peer_tier);
        if (rocm_cpu_moe_profile_score_better_max_first(candidate, best)) {
            best = candidate;
        }
    }
    return best;
}

static void rocm_cpu_moe_profile_note_assignment_policy(
        rocm_cpu_moe_profile_assignment_policy_stats *stats,
        const rocm_cpu_moe_profile_assignment_score &fixed,
        const rocm_cpu_moe_profile_assignment_score &selected,
        int total_first) {
    if (!stats) return;
    rocm_cpu_moe_profile_add(
            &stats->selected_total_misses, selected.total_misses);
    rocm_cpu_moe_profile_add(
            &stats->selected_max_tier_misses,
            selected.max_tier_misses);
    const int improved = total_first
        ? rocm_cpu_moe_profile_score_better_total_first(selected, fixed)
        : rocm_cpu_moe_profile_score_better_max_first(selected, fixed);
    if (!improved) return;
    rocm_cpu_moe_profile_add(&stats->improved_calls, 1u);
    const uint32_t fixed_primary = total_first
        ? fixed.total_misses : fixed.max_tier_misses;
    const uint32_t selected_primary = total_first
        ? selected.total_misses : selected.max_tier_misses;
    rocm_cpu_moe_profile_add(
            &stats->primary_misses_saved,
            fixed_primary - selected_primary);
}

/* Simulate cache-aware ownership without touching cache clocks, entries,
 * source reads, or the production fixed 3/3 split.  The two whole-half
 * candidates preserve the current reduction groups.  The arbitrary oracle
 * deterministically enumerates all C(6,3)=20 balanced masks.  Each family
 * keeps independent total-first/max-second and max-first/total-second
 * optima; exact ties retain the fixed 0x07 mask. */
static void rocm_cpu_moe_profile_note_assignments(
        const rocm_cpu_moe_host_table *host,
        const int32_t *ids,
        uint32_t n_selected,
        int home_tier,
        int peer_tier) {
    if (!host || !ids ||
        n_selected != DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS ||
        home_tier < 0 || home_tier >= g_n_gpus ||
        peer_tier < 0 || peer_tier >= g_n_gpus ||
        home_tier == peer_tier) {
        return;
    }
    for (uint32_t rank = 0;
         rank < DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS; rank++) {
        if (ids[rank] >= 0 &&
            (uint32_t)ids[rank] >= host->table.n_total_expert) {
            return;
        }
    }

    const uint32_t fixed_mask = 0x07u;
    const uint32_t swapped_mask = 0x38u;
    const rocm_cpu_moe_profile_assignment_score fixed =
        rocm_cpu_moe_profile_score_assignment(
                host, ids, fixed_mask, home_tier, peer_tier);
    const rocm_cpu_moe_profile_assignment_score swapped =
        rocm_cpu_moe_profile_score_assignment(
                host, ids, swapped_mask, home_tier, peer_tier);
    rocm_cpu_moe_profile_assignment_score whole_total = fixed;
    rocm_cpu_moe_profile_assignment_score whole_max = fixed;
    if (rocm_cpu_moe_profile_score_better_total_first(
                swapped, whole_total)) {
        whole_total = swapped;
    }
    if (rocm_cpu_moe_profile_score_better_max_first(swapped, whole_max)) {
        whole_max = swapped;
    }

    rocm_cpu_moe_profile_assignment_score arbitrary_total = fixed;
    rocm_cpu_moe_profile_assignment_score arbitrary_max = fixed;
    uint32_t candidate_count = 0;
    for (uint32_t mask = 0;
         mask < (1u << DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS);
         mask++) {
        if (rocm_cpu_moe_profile_mask_popcount(mask) != 3u) continue;
        candidate_count++;
        const rocm_cpu_moe_profile_assignment_score candidate =
            rocm_cpu_moe_profile_score_assignment(
                    host, ids, mask, home_tier, peer_tier);
        if (rocm_cpu_moe_profile_score_better_total_first(
                    candidate, arbitrary_total)) {
            arbitrary_total = candidate;
        }
        if (rocm_cpu_moe_profile_score_better_max_first(
                    candidate, arbitrary_max)) {
            arbitrary_max = candidate;
        }
    }
    if (candidate_count != 20u) return;

    rocm_cpu_moe_profile_assignment_stats &stats =
        g_cpu_moe_profile_assignment;
    rocm_cpu_moe_profile_add(&stats.samples, 1u);
    rocm_cpu_moe_profile_add(
            &stats.fixed_home_misses, fixed.home_misses);
    rocm_cpu_moe_profile_add(
            &stats.fixed_peer_misses, fixed.peer_misses);
    rocm_cpu_moe_profile_add(
            &stats.fixed_total_misses, fixed.total_misses);
    rocm_cpu_moe_profile_add(
            &stats.fixed_max_tier_misses, fixed.max_tier_misses);
    rocm_cpu_moe_profile_note_assignment_policy(
            &stats.whole_total_first, fixed, whole_total, 1);
    rocm_cpu_moe_profile_note_assignment_policy(
            &stats.whole_max_first, fixed, whole_max, 0);
    rocm_cpu_moe_profile_note_assignment_policy(
            &stats.arbitrary_total_first, fixed, arbitrary_total, 1);
    rocm_cpu_moe_profile_note_assignment_policy(
            &stats.arbitrary_max_first, fixed, arbitrary_max, 0);
}

static uint64_t rocm_cpu_moe_profile_duplicate_key_bytes(uint64_t key) {
    const uint64_t cache_id = key >> 32u;
    if (cache_id < g_cpu_moe_host_tables.size()) {
        return g_cpu_moe_host_tables[(size_t)cache_id].expert_bytes;
    }
    return 0;
}

/* Sample the post-prepare resident sets while g_cpu_moe_mutex is held.  A
 * duplicate byte is one redundant resident copy, not both physical copies:
 * this is the amount of extra unique-cache capacity duplicate placement
 * consumes. */
static void rocm_cpu_moe_profile_note_resident(
        int home_tier, int peer_tier) {
    if (home_tier < 0 || home_tier >= g_n_gpus ||
        peer_tier < 0 || peer_tier >= g_n_gpus) {
        return;
    }
    const rocm_cpu_moe_tier_cache &home = g_cpu_moe_tier[home_tier];
    const rocm_cpu_moe_tier_cache &peer = g_cpu_moe_tier[peer_tier];
    const std::unordered_map<uint64_t, size_t> *small = &home.index;
    const std::unordered_map<uint64_t, size_t> *large = &peer.index;
    if (small->size() > large->size()) {
        const std::unordered_map<uint64_t, size_t> *tmp = small;
        small = large;
        large = tmp;
    }
    uint64_t intersection = 0;
    uint64_t duplicate_bytes = 0;
    for (const auto &entry : *small) {
        if (large->find(entry.first) == large->end()) continue;
        rocm_cpu_moe_profile_add(&intersection, 1u);
        rocm_cpu_moe_profile_add(
                &duplicate_bytes,
                rocm_cpu_moe_profile_duplicate_key_bytes(entry.first));
    }
    const uint64_t home_count = (uint64_t)home.index.size();
    const uint64_t peer_count = (uint64_t)peer.index.size();
    uint64_t resident_total = home_count;
    rocm_cpu_moe_profile_add(&resident_total, peer_count);
    const uint64_t resident_union = resident_total >= intersection
        ? resident_total - intersection : 0;

    rocm_cpu_moe_profile_resident_stats &s =
        g_cpu_moe_profile_resident;
    rocm_cpu_moe_profile_add(&s.samples, 1u);
    rocm_cpu_moe_profile_add(&s.intersection_sum, intersection);
    rocm_cpu_moe_profile_add(&s.union_sum, resident_union);
    rocm_cpu_moe_profile_add(&s.duplicate_bytes_sum, duplicate_bytes);
    if (intersection > s.intersection_max) {
        s.intersection_max = intersection;
    }
    if (resident_union > s.union_max) s.union_max = resident_union;
    if (duplicate_bytes > s.duplicate_bytes_max) {
        s.duplicate_bytes_max = duplicate_bytes;
    }
    s.intersection_final = intersection;
    s.union_final = resident_union;
    s.duplicate_bytes_final = duplicate_bytes;
}

struct rocm_cpu_moe_prepare_job {
    const rocm_cpu_moe_host_table *host;
    const int32_t *ids;
    uint32_t n_tokens;
    uint32_t n_selected;
    int tier;
    int slot_ptr_decode;
    int result;
};

__global__ static void rocm_cpu_moe_gather_rank_weights3_kernel(
        uint32_t *dst,
        const uint32_t *src,
        uint32_t rank0,
        uint32_t rank1,
        uint32_t rank2) {
    const uint32_t slot = threadIdx.x;
    if (slot >= 3u) return;
    const uint32_t rank = slot == 0u ? rank0
        : (slot == 1u ? rank1 : rank2);
    dst[slot] = src[rank];
}

static void *rocm_cpu_moe_prepare_job_main(void *opaque) {
    rocm_cpu_moe_prepare_job *job =
        (rocm_cpu_moe_prepare_job *)opaque;
    job->result = rocm_cpu_moe_prepare_from_ids(
            job->host, job->ids, job->n_tokens, job->n_selected,
            job->tier, job->slot_ptr_decode);
    return NULL;
}

static int rocm_cpu_moe_prepare_assignment_weights(
        rocm_cpu_moe_tier_cache *cache,
        int tier,
        const ds4_gpu_tensor *source_weights,
        uint32_t n_selected,
        const ds4_gpu_tensor **weights_exec) {
    if (!cache || !source_weights || !weights_exec ||
        cache->exec_original_rank_count != n_selected ||
        n_selected != 3u || !cache->exec_slot_ptrs ||
        rocm_tensor_tier(source_weights) != tier ||
        source_weights->bytes <
            DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS * sizeof(float)) {
        return 0;
    }
    ds4_gpu_tensor ignored_selected;
    ds4_gpu_tensor gathered_weights;
    memset(&ignored_selected, 0, sizeof(ignored_selected));
    memset(&gathered_weights, 0, sizeof(gathered_weights));
    if (!rocm_cpu_moe_ensure_owned_pairs(
                tier, n_selected,
                &ignored_selected, &gathered_weights)) {
        return 0;
    }
    for (uint32_t slot = 0; slot < n_selected; slot++) {
        if (cache->exec_original_rank[slot] >=
            DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS) {
            return 0;
        }
    }
    rocm_cpu_moe_gather_rank_weights3_kernel<<<1, 32>>>(
            (uint32_t *)gathered_weights.ptr,
            (const uint32_t *)source_weights->ptr,
            cache->exec_original_rank[0],
            cache->exec_original_rank[1],
            cache->exec_original_rank[2]);
    if (!cuda_ok(cudaGetLastError(),
                 "CPU MoE assigned route-weight gather")) {
        return 0;
    }
    cache->exec_weights_tensor = gathered_weights;
    *weights_exec = &cache->exec_weights_tensor;
    return 1;
}

/* Returns 0 when CPU offload is disabled, 1 when the override is ready and
 * -1 for a hard offload failure. */
static int rocm_cpu_moe_prepare_exec(
        const void *model_map,
        uint32_t layer,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_tokens,
        uint32_t n_selected,
        int allow_slot_ptrs,
        const ds4_gpu_tensor **selected_exec,
        const ds4_gpu_tensor **weights_exec,
        const char **gate_w,
        const char **up_w,
        const char **down_w,
        const char ***gate_slot_ptrs,
        const char ***up_slot_ptrs,
        const char ***down_slot_ptrs,
        uint32_t *compact_experts,
        int *cache_assigned_slots) {
    if (!g_cpu_moe_offload_enabled) return 0;
    if (g_cpu_moe_release_pending || !g_cpu_moe_offload_finalized ||
        !selected || !weights || !selected_exec || !weights_exec ||
        !gate_w || !up_w || !down_w || !gate_slot_ptrs || !up_slot_ptrs ||
        !down_slot_ptrs || !compact_experts || !cache_assigned_slots) {
        return -1;
    }
    *weights_exec = weights;
    *cache_assigned_slots = 0;
    *gate_w = NULL;
    *up_w = NULL;
    *down_w = NULL;
    *gate_slot_ptrs = NULL;
    *up_slot_ptrs = NULL;
    *down_slot_ptrs = NULL;
    const uint64_t count = (uint64_t)n_tokens * n_selected;
    const int want_slot_ptrs = allow_slot_ptrs &&
        rocm_cpu_moe_decode_slot_ptrs_enabled(n_tokens);
    const int tier = rocm_tensor_tier(selected);
    if (tier < 0 || tier >= g_n_gpus ||
        count > SIZE_MAX / sizeof(int32_t) ||
        selected->bytes < count * sizeof(int32_t) ||
        !ds4_rocm_activate_device_context(tier)) {
        return -1;
    }

    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (g_cpu_moe_release_pending) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return -1;
    }
    const rocm_cpu_moe_host_table *host = rocm_cpu_moe_find_table(
            model_map, layer, gate_offset, up_offset, down_offset,
            gate_expert_bytes, down_expert_bytes);
    if (!host) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "%s expert source layer %u was not registered before "
                "finalization\n",
                rocm_moe_expert_source_name(), layer);
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return -1;
    }
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (c.exec_eager_ready && c.exec_ready &&
        c.exec_layer == layer && c.exec_cache_id == host->cache_id &&
        c.exec_tokens == n_tokens && c.exec_selected == n_selected &&
        c.exec_slot_ptrs == want_slot_ptrs) {
        c.exec_eager_ready = 0;
        *selected_exec = &c.selected_tensor;
        if (c.exec_cache_aware_assignment) {
            if (!rocm_cpu_moe_prepare_assignment_weights(
                        &c, tier, weights, n_selected, weights_exec)) {
                pthread_mutex_unlock(&g_cpu_moe_mutex);
                return -1;
            }
            *cache_assigned_slots = 1;
        }
        if (c.exec_slot_ptrs) {
            *gate_slot_ptrs = c.slot_ptrs;
            *up_slot_ptrs = c.slot_ptrs + c.slot_ptr_capacity;
            *down_slot_ptrs = c.slot_ptrs + 2u * c.slot_ptr_capacity;
        } else {
            *gate_w = c.compact_gate;
            *up_w = c.compact_up;
            *down_w = c.compact_down;
        }
        *compact_experts = c.exec_unique;
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 1;
    }
    if (c.exec_cache_aware_assignment && n_tokens == 1u &&
        n_selected == 3u &&
        selected->bytes >=
            DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS * sizeof(int32_t) &&
        weights->bytes >=
            DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS * sizeof(float)) {
        /* A cache-aware descriptor is single-use.  Falling through would
         * reread the fixed first three caller IDs and silently pair them with
         * the wrong original-rank weights. */
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return -1;
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);

    std::vector<int32_t> ids((size_t)count);
    if (cudaMemcpy(ids.data(), selected->ptr,
                   (size_t)count * sizeof(int32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (g_cpu_moe_release_pending) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return -1;
    }
    host = rocm_cpu_moe_find_table(
            model_map, layer, gate_offset, up_offset, down_offset,
            gate_expert_bytes, down_expert_bytes);
    if (!host) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return -1;
    }
    rocm_cpu_moe_tier_cache &ready = g_cpu_moe_tier[tier];
    const int cached = ready.exec_ready && ready.exec_layer == layer &&
        ready.exec_cache_id == host->cache_id &&
        ready.exec_tokens == n_tokens && ready.exec_selected == n_selected &&
        ready.exec_slot_ptrs == want_slot_ptrs &&
        ready.source_ids == ids;
    const int ok = cached || rocm_cpu_moe_prepare_from_ids(
            host, ids.data(), n_tokens, n_selected, tier, want_slot_ptrs);
    if (ok) {
        ready.exec_eager_ready = 0;
        *selected_exec = &ready.selected_tensor;
        if (ready.exec_slot_ptrs) {
            *gate_slot_ptrs = ready.slot_ptrs;
            *up_slot_ptrs = ready.slot_ptrs + ready.slot_ptr_capacity;
            *down_slot_ptrs = ready.slot_ptrs + 2u * ready.slot_ptr_capacity;
        } else {
            *gate_w = ready.compact_gate;
            *up_w = ready.compact_up;
            *down_w = ready.compact_down;
        }
        *compact_experts = ready.exec_unique;
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return ok ? 1 : -1;
}

static int rocm_cpu_moe_offload_prepare_selected_impl(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_selected,
        int home_tier,
        int partner_tier,
        uint64_t selected_event,
        int request_cache_aware_assignment,
        uint32_t *home_rank_mask_out,
        int *cache_aware_assignment_active_out) {
    if (home_rank_mask_out) *home_rank_mask_out = 0x07u;
    if (cache_aware_assignment_active_out) {
        *cache_aware_assignment_active_out = 0;
    }
    if (!g_cpu_moe_offload_enabled) return 1;
    if (g_cpu_moe_release_pending || !g_cpu_moe_offload_finalized ||
        !table || !selected ||
        n_tokens == 0 || n_selected == 0 ||
        home_tier < 0 || home_tier >= g_n_gpus ||
        partner_tier < 0 || partner_tier >= g_n_gpus) {
        return 0;
    }
    /* Decode uses the graph's top-k position split: first half on the home
     * tier, second half on the partner.  Stage both halves immediately after
     * routing so their RAM/H2D work can overlap the shared expert.  Batch EP
     * has a different ownership contract and prepares inside its owned call. */
    if (n_tokens != 1u || n_selected < 2u) return 1;
    if (n_selected > DS4_ROCM_CPU_MOE_COORDINATOR_SELECTED_MAX) return 0;
    const int profile_prepare =
        getenv("DS4_ROCM_CPU_MOE_PROFILE") != NULL;
    const double profile_started = profile_prepare ? cuda_wall_sec() : 0.0;
    if (!ds4_rocm_activate_device_context(home_tier)) return 0;
    std::vector<int32_t> ids_storage(n_selected);
    int32_t *ids = ids_storage.data();
    if (selected_event != 0) {
        if (!ds4_gpu_tensor_read_after_selected_event(
                    selected, 0, ids,
                    (uint64_t)n_selected * sizeof(int32_t),
                    selected_event, "dynamic MoE selected IDs")) {
            return 0;
        }
    } else {
        if (cudaMemcpy(ids, selected->ptr,
                       (size_t)n_selected * sizeof(int32_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
    }
    const double profile_readback_done =
        profile_prepare ? cuda_wall_sec() : 0.0;
    const uint32_t home_count = n_selected / 2u;
    const uint32_t peer_count = n_selected - home_count;
    if (home_count > DS4_ROCM_N_EXPERT_USED ||
        peer_count > DS4_ROCM_N_EXPERT_USED) {
        return 0;
    }
    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (g_cpu_moe_release_pending) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    const rocm_cpu_moe_host_table *host = rocm_cpu_moe_find_table(
            table->model_map, table->layer, table->gate_offset,
            table->up_offset, table->down_offset,
            table->gate_expert_bytes, table->down_expert_bytes);
    if (!host) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    if (profile_prepare) {
        rocm_cpu_moe_profile_note_ranks(
                host, ids, n_selected, home_count,
                home_tier, partner_tier);
        rocm_cpu_moe_profile_note_assignments(
                host, ids, n_selected, home_tier, partner_tier);
    }
    const int cache_aware_assignment =
        request_cache_aware_assignment &&
        rocm_cpu_moe_cache_aware_assignment_enabled() &&
        rocm_cpu_moe_decode_slot_ptrs_enabled(1u) &&
        n_selected == DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS &&
        home_count == 3u && peer_count == 3u &&
        home_tier != partner_tier;
    uint32_t home_rank_mask = 0x07u;
    int32_t assigned_home_ids[3] = {0, 0, 0};
    int32_t assigned_peer_ids[3] = {0, 0, 0};
    uint32_t assigned_home_ranks[3] = {0, 1, 2};
    uint32_t assigned_peer_ranks[3] = {3, 4, 5};
    const int32_t *home_ids = ids;
    const int32_t *peer_ids = ids + home_count;
    if (cache_aware_assignment) {
        const rocm_cpu_moe_profile_assignment_score selected_assignment =
            rocm_cpu_moe_choose_balanced_assignment_max_first(
                    host, ids, home_tier, partner_tier);
        home_rank_mask = selected_assignment.home_mask;
        uint32_t home_slot = 0;
        uint32_t peer_slot = 0;
        for (uint32_t rank = 0;
             rank < DS4_ROCM_CPU_MOE_PROFILE_ASSIGNMENT_RANKS; rank++) {
            if ((home_rank_mask & (1u << rank)) != 0) {
                assigned_home_ids[home_slot] = ids[rank];
                assigned_home_ranks[home_slot++] = rank;
            } else {
                assigned_peer_ids[peer_slot] = ids[rank];
                assigned_peer_ranks[peer_slot++] = rank;
            }
        }
        if (home_slot != 3u || peer_slot != 3u) {
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
        home_ids = assigned_home_ids;
        peer_ids = assigned_peer_ids;
    }
    const int cache_aware_assignment_applied =
        cache_aware_assignment && home_rank_mask != 0x07u;
    const char *parallel_env =
        getenv("DS4_ROCM_CPU_MOE_PARALLEL_TIERS");
    const int parallel_requested =
        (!parallel_env || strcmp(parallel_env, "0") != 0) &&
        home_tier != partner_tier;
    const int parallel_misses = parallel_requested &&
        rocm_cpu_moe_ids_have_cache_miss(
                host, home_ids, home_count, home_tier) &&
        rocm_cpu_moe_ids_have_cache_miss(
                host, peer_ids,
                peer_count, partner_tier);

    rocm_cpu_moe_prepare_job peer_job = {
        host, peer_ids, 1u, peer_count,
        partner_tier, 1, 0
    };
    pthread_t peer_thread = {};
    int peer_started = 0;
    if (parallel_misses) {
        const int thread_err = pthread_create(
                &peer_thread, NULL,
                rocm_cpu_moe_prepare_job_main, &peer_job);
        if (thread_err == 0) {
            peer_started = 1;
        } else {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "parallel partner expert staging unavailable: %s; "
                    "using serialized staging\n",
                    strerror(thread_err));
        }
    }

    const int home_ok = rocm_cpu_moe_prepare_from_ids(
            host, home_ids, 1u, home_count, home_tier, 1);
    int peer_ok = 0;
    if (peer_started) {
        const int join_err = pthread_join(peer_thread, NULL);
        if (join_err == 0) {
            peer_ok = peer_job.result;
        } else {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "FATAL: parallel partner expert staging join failed: %s\n",
                    strerror(join_err));
            /* A successfully created but unjoinable worker may still own a
             * tier cache and HIP stream.  Continuing into teardown would make
             * that ownership race unrepresentable, so fail closed. */
            abort();
        }
    } else if (home_ok) {
        peer_ok = rocm_cpu_moe_prepare_from_ids(
                host, peer_ids, 1u, peer_count,
                partner_tier, 1);
    }
    int ok = home_ok && peer_ok;
    if (home_ok) {
        rocm_cpu_moe_tier_cache &home_cache =
            g_cpu_moe_tier[home_tier];
        home_cache.exec_cache_aware_assignment =
            cache_aware_assignment_applied;
        home_cache.exec_original_rank_count = home_count;
        home_cache.exec_home_rank_mask = home_rank_mask;
        memcpy(home_cache.exec_original_rank,
               assigned_home_ranks,
               home_count * sizeof(assigned_home_ranks[0]));
        g_cpu_moe_tier[home_tier].exec_eager_ready = 1;
        if (peer_ok) {
            rocm_cpu_moe_tier_cache &peer_cache =
                g_cpu_moe_tier[partner_tier];
            peer_cache.exec_cache_aware_assignment =
                cache_aware_assignment_applied;
            peer_cache.exec_original_rank_count = peer_count;
            peer_cache.exec_home_rank_mask = home_rank_mask;
            memcpy(peer_cache.exec_original_rank,
                   assigned_peer_ranks,
                   peer_count * sizeof(assigned_peer_ranks[0]));
            g_cpu_moe_tier[partner_tier].exec_eager_ready = 1;
        }
    }
    if (!ok) {
        g_cpu_moe_tier[home_tier].exec_eager_ready = 0;
        g_cpu_moe_tier[partner_tier].exec_eager_ready = 0;
    }
    if (profile_prepare) {
        rocm_cpu_moe_profile_note_resident(home_tier, partner_tier);
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    (void)ds4_rocm_activate_device_context(home_tier);
    if (profile_prepare) {
        const double profile_done = cuda_wall_sec();
        g_cpu_moe_profile_calls++;
        if (peer_started) g_cpu_moe_profile_parallel_calls++;
        g_cpu_moe_profile_readback_seconds +=
            profile_readback_done - profile_started;
        g_cpu_moe_profile_prepare_seconds +=
            profile_done - profile_readback_done;
    }
    if (ok && cache_aware_assignment_applied) {
        if (home_rank_mask_out) *home_rank_mask_out = home_rank_mask;
        if (cache_aware_assignment_active_out) {
            *cache_aware_assignment_active_out = 1;
        }
    }
    return ok;
}

extern "C" int ds4_gpu_cpu_moe_offload_prepare_selected(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_selected,
        int home_tier,
        int partner_tier) {
    return rocm_cpu_moe_offload_prepare_selected_impl(
            table, selected, n_tokens, n_selected,
            home_tier, partner_tier, 0, 0, NULL, NULL);
}

extern "C" int ds4_gpu_cpu_moe_offload_prepare_selected_after_event(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_selected,
        int home_tier,
        int partner_tier,
        uint64_t selected_event) {
    if (selected_event == 0) return 0;
    return rocm_cpu_moe_offload_prepare_selected_impl(
            table, selected, n_tokens, n_selected,
            home_tier, partner_tier, selected_event, 0, NULL, NULL);
}

extern "C" int ds4_gpu_cpu_moe_offload_prepare_selected_assigned(
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_selected,
        int home_tier,
        int partner_tier,
        uint64_t selected_event,
        uint32_t *home_rank_mask,
        int *cache_aware_assignment_active) {
    return rocm_cpu_moe_offload_prepare_selected_impl(
            table, selected, n_tokens, n_selected,
            home_tier, partner_tier, selected_event, 1,
            home_rank_mask, cache_aware_assignment_active);
}

/* Internal observability hook used by the live ROCm cache regression test.
 * Keep it out of the backend-neutral API: these counters describe this
 * implementation's expert LRU rather than an engine contract. */
extern "C" int ds4_rocm_cpu_moe_offload_stats(
        int tier,
        uint64_t *hits,
        uint64_t *misses,
        uint64_t *h2d_bytes,
        uint32_t *resident) {
    if (tier < 0 || tier >= g_n_gpus) return 0;
    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (hits) *hits = g_cpu_moe_cache_hits[tier];
    if (misses) *misses = g_cpu_moe_cache_misses[tier];
    if (h2d_bytes) *h2d_bytes = g_cpu_moe_h2d_bytes[tier];
    if (resident) {
        const size_t n = g_cpu_moe_tier[tier].entries.size();
        *resident = n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

/* Backend-local, read-only profile accessors used by the exact dual-GPU
 * regression.  They intentionally remain outside ds4_gpu.h because these
 * states describe one ROCm cache policy rather than an engine contract. */
extern "C" int ds4_rocm_cpu_moe_profile_rank_debug(
        uint32_t rank,
        uint64_t *samples,
        uint64_t *assigned_hits,
        uint64_t *assigned_miss_other_hit,
        uint64_t *miss_neither,
        uint64_t *both,
        uint64_t *home_only,
        uint64_t *peer_only) {
    if (rank >= DS4_ROCM_CPU_MOE_COORDINATOR_SELECTED_MAX) return 0;
    pthread_mutex_lock(&g_cpu_moe_mutex);
    const rocm_cpu_moe_profile_rank_stats &s =
        g_cpu_moe_profile_rank[rank];
    if (samples) *samples = s.samples;
    if (assigned_hits) *assigned_hits = s.assigned_hits;
    if (assigned_miss_other_hit) {
        *assigned_miss_other_hit = s.assigned_miss_other_hit;
    }
    if (miss_neither) *miss_neither = s.miss_neither;
    if (both) *both = s.both;
    if (home_only) *home_only = s.home_only;
    if (peer_only) *peer_only = s.peer_only;
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" int ds4_rocm_cpu_moe_profile_resident_debug(
        uint64_t *samples,
        uint64_t *intersection_sum,
        uint64_t *intersection_max,
        uint64_t *intersection_final,
        uint64_t *union_sum,
        uint64_t *union_max,
        uint64_t *union_final,
        uint64_t *duplicate_bytes_sum,
        uint64_t *duplicate_bytes_max,
        uint64_t *duplicate_bytes_final) {
    pthread_mutex_lock(&g_cpu_moe_mutex);
    const rocm_cpu_moe_profile_resident_stats &s =
        g_cpu_moe_profile_resident;
    if (samples) *samples = s.samples;
    if (intersection_sum) *intersection_sum = s.intersection_sum;
    if (intersection_max) *intersection_max = s.intersection_max;
    if (intersection_final) *intersection_final = s.intersection_final;
    if (union_sum) *union_sum = s.union_sum;
    if (union_max) *union_max = s.union_max;
    if (union_final) *union_final = s.union_final;
    if (duplicate_bytes_sum) {
        *duplicate_bytes_sum = s.duplicate_bytes_sum;
    }
    if (duplicate_bytes_max) {
        *duplicate_bytes_max = s.duplicate_bytes_max;
    }
    if (duplicate_bytes_final) {
        *duplicate_bytes_final = s.duplicate_bytes_final;
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" int ds4_rocm_cpu_moe_profile_assignment_debug(
        rocm_cpu_moe_profile_assignment_stats *stats) {
    if (!stats) return 0;
    pthread_mutex_lock(&g_cpu_moe_mutex);
    *stats = g_cpu_moe_profile_assignment;
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" int ds4_rocm_moe_expert_cache_debug(
        int tier,
        int *physical_device,
        void **device_ptr,
        uint64_t *slot_bytes) {
    if (physical_device) *physical_device = -1;
    if (device_ptr) *device_ptr = NULL;
    if (slot_bytes) *slot_bytes = 0;
    if (tier < 0 || tier >= DS4_MAX_GPUS) return 0;
    pthread_mutex_lock(&g_cpu_moe_mutex);
    const rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    void *ptr = !c.entries.empty() ? c.entries[0].base
              : !c.slabs.empty() ? c.slabs[0].base : NULL;
    const int ok = c.physical_device_valid && ptr != NULL &&
                   c.slot_bytes != 0;
    if (ok) {
        if (physical_device) *physical_device = c.physical_device;
        if (device_ptr) *device_ptr = ptr;
        if (slot_bytes) *slot_bytes = c.slot_bytes;
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return ok;
}

extern "C" int ds4_rocm_cpu_moe_offload_compact_checksum(
        int tier, uint32_t compact_expert, uint64_t *checksum) {
    if (tier < 0 || tier >= g_n_gpus || !checksum) return 0;
    pthread_mutex_lock(&g_cpu_moe_mutex);
    rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (!c.exec_ready || compact_expert >= c.exec_unique ||
        c.exec_cache_id >= g_cpu_moe_host_tables.size() ||
        !ds4_rocm_activate_device_context(tier)) {
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    const rocm_cpu_moe_host_table &host =
        g_cpu_moe_host_tables[c.exec_cache_id];
    const uint64_t gate_bytes = host.table.gate_expert_bytes;
    const uint64_t down_bytes = host.table.down_expert_bytes;
    const char *gate_src = NULL;
    const char *up_src = NULL;
    const char *down_src = NULL;
    if (c.exec_slot_ptrs) {
        if (compact_expert >= c.exec_entry_bases.size() ||
            !c.exec_entry_bases[compact_expert]) {
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return 0;
        }
        gate_src = c.exec_entry_bases[compact_expert];
        up_src = gate_src + gate_bytes;
        down_src = gate_src + 2u * gate_bytes;
    } else {
        gate_src = c.compact_gate + compact_expert * gate_bytes;
        up_src = c.compact_up + compact_expert * gate_bytes;
        down_src = c.compact_down + compact_expert * down_bytes;
    }
    std::vector<unsigned char> bytes((size_t)host.expert_bytes);
    cudaError_t err = cudaMemcpy(
            bytes.data(), gate_src,
            (size_t)gate_bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
        err = cudaMemcpy(bytes.data() + gate_bytes,
                         up_src,
                         (size_t)gate_bytes, cudaMemcpyDeviceToHost);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(bytes.data() + 2u * gate_bytes,
                         down_src,
                         (size_t)down_bytes, cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        return 0;
    }
    uint64_t hash = UINT64_C(1469598103934665603);
    for (unsigned char byte : bytes) {
        hash ^= byte;
        hash *= UINT64_C(1099511628211);
    }
    *checksum = hash;
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

extern "C" int ds4_rocm_cpu_moe_offload_exec_debug(
        int tier, int *uses_slot_ptrs, void **slot_ptr_table) {
    if (uses_slot_ptrs) *uses_slot_ptrs = 0;
    if (slot_ptr_table) *slot_ptr_table = NULL;
    if (tier < 0 || tier >= g_n_gpus) return 0;
    pthread_mutex_lock(&g_cpu_moe_mutex);
    const rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    const int ok = c.exec_ready != 0;
    if (ok) {
        if (uses_slot_ptrs) *uses_slot_ptrs = c.exec_slot_ptrs;
        if (slot_ptr_table && c.exec_slot_ptrs) {
            *slot_ptr_table = (void *)c.slot_ptrs;
        }
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return ok;
}

extern "C" int ds4_rocm_cpu_moe_assignment_debug(
        int tier,
        int *active,
        uint32_t *home_rank_mask,
        uint32_t *rank_count,
        uint32_t ranks[3],
        void **gathered_weights) {
    if (active) *active = 0;
    if (home_rank_mask) *home_rank_mask = 0;
    if (rank_count) *rank_count = 0;
    if (ranks) memset(ranks, 0, 3u * sizeof(ranks[0]));
    if (gathered_weights) *gathered_weights = NULL;
    if (tier < 0 || tier >= g_n_gpus) return 0;
    pthread_mutex_lock(&g_cpu_moe_mutex);
    const rocm_cpu_moe_tier_cache &c = g_cpu_moe_tier[tier];
    if (active) *active = c.exec_cache_aware_assignment;
    if (home_rank_mask) *home_rank_mask = c.exec_home_rank_mask;
    if (rank_count) *rank_count = c.exec_original_rank_count;
    if (ranks) {
        const uint32_t count = c.exec_original_rank_count < 3u
            ? c.exec_original_rank_count : 3u;
        memcpy(ranks, c.exec_original_rank,
               count * sizeof(c.exec_original_rank[0]));
    }
    if (gathered_weights && c.exec_weights_tensor.ptr) {
        *gathered_weights = c.exec_weights_tensor.ptr;
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);
    return 1;
}

static int cuda_stream_cache_layer_stats_on(void) {
    if (g_stream_cache_layer_stats_enabled < 0) {
        g_stream_cache_layer_stats_enabled =
            getenv("DS4_ROCM_STREAM_CACHE_LAYER_STATS") != NULL ? 1 : 0;
    }
    return g_stream_cache_layer_stats_enabled;
}

static int cuda_stream_cache_stats_on(void) {
    if (g_stream_cache_stats_enabled < 0) {
        g_stream_cache_stats_enabled =
            (getenv("DS4_ROCM_STREAM_CACHE_STATS") != NULL ||
             cuda_stream_cache_layer_stats_on()) ? 1 : 0;
    }
    return g_stream_cache_stats_enabled;
}

static int cuda_stream_evict_past_layers_first(void) {
    if (g_stream_evict_past_layers_first_enabled < 0) {
        const char *env = getenv("DS4_ROCM_STREAM_EVICT_PAST_LAYERS_FIRST");
        g_stream_evict_past_layers_first_enabled =
            (env != NULL && env[0] != '\0' && strcmp(env, "0") != 0) ? 1 : 0;
    }
    return g_stream_evict_past_layers_first_enabled;
}

static void cuda_stream_cache_stats_note_resident(void) {
    if (!cuda_stream_cache_stats_on()) return;
    const uint64_t count = (uint64_t)g_stream_resident_experts.size();
    if (count > g_stream_cache_stats.max_resident_count) {
        g_stream_cache_stats.max_resident_count = count;
    }
    if (g_stream_resident_bytes > g_stream_cache_stats.max_resident_bytes) {
        g_stream_cache_stats.max_resident_bytes = g_stream_resident_bytes;
    }
}

static void cuda_stream_cache_stats_print(const char *label) {
    if (!cuda_stream_cache_stats_on()) return;
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX "stream cache stats %s: "
            "selected calls=%llu slots=%llu hits=%llu misses=%llu; "
            "batch calls=%llu unique=%llu hits=%llu misses=%llu; "
            "seed calls=%llu unique=%llu; "
            "full-layer loads=%llu bytes=%.2f GiB resident-flushes=%llu; "
            "allocs=%llu alloc=%.2f GiB evictions=%llu evicted=%.2f GiB; "
            "resident current=%zu/%.2f GiB max=%llu/%.2f GiB budget=%u\n",
            label ? label : "",
            (unsigned long long)g_stream_cache_stats.selected_calls,
            (unsigned long long)g_stream_cache_stats.selected_slots,
            (unsigned long long)g_stream_cache_stats.selected_hits,
            (unsigned long long)g_stream_cache_stats.selected_misses,
            (unsigned long long)g_stream_cache_stats.batch_calls,
            (unsigned long long)g_stream_cache_stats.batch_unique,
            (unsigned long long)g_stream_cache_stats.batch_hits,
            (unsigned long long)g_stream_cache_stats.batch_misses,
            (unsigned long long)g_stream_cache_stats.seed_calls,
            (unsigned long long)g_stream_cache_stats.seed_unique,
            (unsigned long long)g_stream_cache_stats.layer_loads,
            (double)g_stream_cache_stats.layer_load_bytes / 1073741824.0,
            (unsigned long long)g_stream_cache_stats.layer_resident_flushes,
            (unsigned long long)g_stream_cache_stats.allocs,
            (double)g_stream_cache_stats.alloc_bytes / 1073741824.0,
            (unsigned long long)g_stream_cache_stats.evictions,
            (double)g_stream_cache_stats.evict_bytes / 1073741824.0,
            g_stream_resident_experts.size(),
            (double)g_stream_resident_bytes / 1073741824.0,
            (unsigned long long)g_stream_cache_stats.max_resident_count,
            (double)g_stream_cache_stats.max_resident_bytes / 1073741824.0,
            g_stream_expert_cache_budget);
    if (!cuda_stream_cache_layer_stats_on()) return;
    for (uint32_t layer = 0;
         layer < DS4_ROCM_STREAM_CACHE_LAYER_STATS_MAX;
         layer++) {
        const cuda_stream_cache_layer_stats *s =
            &g_stream_cache_layer_stats[layer];
        if (s->selected_calls == 0 && s->batch_calls == 0) continue;
        const double selected_hit_pct =
            s->selected_slots ?
                100.0 * (double)s->selected_hits /
                    (double)s->selected_slots : 0.0;
        const double batch_hit_pct =
            s->batch_unique ?
                100.0 * (double)s->batch_hits /
                    (double)s->batch_unique : 0.0;
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "stream cache layer %u %s: "
                "selected calls=%llu slots=%llu hits=%llu misses=%llu hit=%.1f%%; "
                "batch calls=%llu unique=%llu hits=%llu misses=%llu hit=%.1f%%\n",
                layer,
                label ? label : "",
                (unsigned long long)s->selected_calls,
                (unsigned long long)s->selected_slots,
                (unsigned long long)s->selected_hits,
                (unsigned long long)s->selected_misses,
                selected_hit_pct,
                (unsigned long long)s->batch_calls,
                (unsigned long long)s->batch_unique,
                (unsigned long long)s->batch_hits,
                (unsigned long long)s->batch_misses,
                batch_hit_pct);
    }
}

static int cuda_model_range_fits(uint64_t model_size, uint64_t offset, uint64_t bytes) {
    return offset <= model_size && bytes <= model_size - offset;
}

static int cuda_tensor_has_bytes(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && t->bytes >= bytes;
}

static int cuda_tensor_has_elems(const ds4_gpu_tensor *t, uint64_t elems, uint64_t elem_size) {
    uint64_t bytes = 0;
    return cuda_u64_mul_checked(elems, elem_size, &bytes) && cuda_tensor_has_bytes(t, bytes);
}

static int cuda_tensor_has_elems2(const ds4_gpu_tensor *t, uint64_t a, uint64_t b, uint64_t elem_size) {
    uint64_t bytes = 0;
    return cuda_u64_mul3_checked(a, b, elem_size, &bytes) && cuda_tensor_has_bytes(t, bytes);
}

static int cuda_tensor_has_elems3(const ds4_gpu_tensor *t, uint64_t a, uint64_t b, uint64_t c, uint64_t elem_size) {
    uint64_t ab = 0, elems = 0, bytes = 0;
    return cuda_u64_mul_checked(a, b, &ab) &&
           cuda_u64_mul_checked(ab, c, &elems) &&
           cuda_u64_mul_checked(elems, elem_size, &bytes) &&
           cuda_tensor_has_bytes(t, bytes);
}

static int cuda_tensor_has_f32(const ds4_gpu_tensor *t, uint64_t elems) {
    return cuda_tensor_has_elems(t, elems, sizeof(float));
}

static int cuda_tensor_has_i32(const ds4_gpu_tensor *t, uint64_t elems) {
    return cuda_tensor_has_elems(t, elems, sizeof(int32_t));
}

static int cuda_tensor_has_f16(const ds4_gpu_tensor *t, uint64_t elems) {
    return cuda_tensor_has_elems(t, elems, sizeof(__half));
}

static int cuda_tensor_has_u16(const ds4_gpu_tensor *t, uint64_t elems) {
    return cuda_tensor_has_elems(t, elems, sizeof(uint16_t));
}

static const char *cuda_model_range_ptr_from_fd(
        const void *model_map,
        uint64_t offset,
        uint64_t bytes,
        const char *what);
static const char *cuda_model_range_ptr(
        const void *model_map,
        uint64_t offset,
        uint64_t bytes,
        const char *what);
static int cuda_model_range_is_cached(
        const void *model_map,
        uint64_t offset,
        uint64_t bytes);
__global__ static void dequant_q8_0_to_f16_kernel(
        __half *out,
        const unsigned char *w,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t blocks);
__global__ static void dequant_q8_0_to_f32_kernel(
        float *out,
        const unsigned char *w,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t blocks);
__global__ static void dequant_q8_0_to_f16_transpose_kernel(
        __half *out,
        const unsigned char *w,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t blocks);

static void cuda_shared_gate_up_async_cleanup(void);

static void *cuda_tmp_alloc(uint64_t bytes, const char *what) {
    if (bytes == 0 || bytes > SIZE_MAX) return NULL;
    if (g_n_gpus > 1) {
        int physical = -1;
        if (!cuda_ok(cudaGetDevice(&physical), "get device for scratch")) {
            return NULL;
        }
        int tier = g_current_logical_tier;
        if (tier < 0 || tier >= g_n_gpus ||
            g_gpu[tier].device_id != physical) {
            tier = -1;
            for (int i = 0; i < g_n_gpus; i++) {
                if (g_gpu[i].device_id == physical) {
                    tier = i;
                    break;
                }
            }
        }
        if (tier < 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "cannot resolve active device %d for %s scratch\n",
                    physical, what ? what : "temporary");
            return NULL;
        }
        ds4_gpu_ctx *ctx = &g_gpu[tier];
        if (ctx->scratch_pending) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d scratch growth refused while an unpublished "
                    "replacement owner awaits cleanup\n",
                    tier);
            return NULL;
        }
        if (ctx->scratch_bytes >= bytes) return ctx->scratch;
        void *ptr = NULL;
        cudaError_t err = cudaMalloc(&ptr, (size_t)bytes);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d temp alloc failed for %s (%.2f MiB): %s\n",
                    tier, what ? what : "scratch",
                    (double)bytes / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return NULL;
        }
        if (ctx->scratch &&
            !cuda_ok(cudaDeviceSynchronize(),
                     "synchronize scratch growth")) {
            const cudaError_t free_err = cudaFree(ptr);
            if (free_err != cudaSuccess) {
                ctx->scratch_pending = ptr;
                ctx->scratch_pending_bytes = (size_t)bytes;
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d scratch rollback free failed: %s; "
                        "retaining unpublished owner\n",
                        tier, cudaGetErrorString(free_err));
                (void)cudaGetLastError();
            }
            return NULL;
        }
        if (ctx->scratch) {
            const cudaError_t free_err = cudaFree(ctx->scratch);
            if (free_err != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d old scratch free failed: %s; retaining old "
                        "owner and rejecting growth\n",
                        tier, cudaGetErrorString(free_err));
                (void)cudaGetLastError();
                const cudaError_t rollback_err = cudaFree(ptr);
                if (rollback_err != cudaSuccess) {
                    ctx->scratch_pending = ptr;
                    ctx->scratch_pending_bytes = (size_t)bytes;
                    fprintf(stderr,
                            DS4_GPU_LOG_PREFIX
                            "tier %d new scratch rollback free failed: %s; "
                            "retaining unpublished owner\n",
                            tier, cudaGetErrorString(rollback_err));
                    (void)cudaGetLastError();
                }
                return NULL;
            }
        }
        ctx->scratch = ptr;
        ctx->scratch_bytes = (size_t)bytes;
        return ptr;
    }
    if (g_cuda_tmp_pending) return NULL;
    if (g_cuda_tmp_bytes >= bytes) return g_cuda_tmp;
    void *ptr = NULL;
    cudaError_t err = cudaMalloc(&ptr, (size_t)bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "temp alloc failed for %s (%.2f MiB): %s\n",
                what ? what : "scratch", (double)bytes / 1048576.0, cudaGetErrorString(err));
        (void)cudaGetLastError();
        return NULL;
    }
    if (g_cuda_tmp &&
        !cuda_ok(cudaDeviceSynchronize(),
                 "synchronize scratch growth")) {
        const cudaError_t free_err = cudaFree(ptr);
        if (free_err != cudaSuccess) {
            g_cuda_tmp_pending = ptr;
            g_cuda_tmp_pending_bytes = bytes;
            (void)cudaGetLastError();
        }
        return NULL;
    }
    if (g_cuda_tmp) {
        const cudaError_t free_err = cudaFree(g_cuda_tmp);
        if (free_err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "old singleton scratch free failed: %s; retaining old "
                    "owner and rejecting growth\n",
                    cudaGetErrorString(free_err));
            (void)cudaGetLastError();
            const cudaError_t rollback_err = cudaFree(ptr);
            if (rollback_err != cudaSuccess) {
                g_cuda_tmp_pending = ptr;
                g_cuda_tmp_pending_bytes = bytes;
                (void)cudaGetLastError();
            }
            return NULL;
        }
    }
    g_cuda_tmp = ptr;
    g_cuda_tmp_bytes = bytes;
    return g_cuda_tmp;
}

static int cuda_attention_score_buffer_fits(uint32_t n_comp) {
    return n_comp <= DS4_ROCM_ATTENTION_SCORE_CAP - DS4_ROCM_ATTENTION_RAW_SCORE_CAP;
}

static int cuda_model_image_find(const void *model_map) {
    if (!model_map) return -1;
    for (size_t i = 0; i < g_model_images.size(); i++) {
        if (g_model_images[i].host_base == model_map) return (int)i;
    }
    return -1;
}

static const char *cuda_model_image_ptr(const void *model_map, uint64_t offset) {
    for (const cuda_model_image &img : g_model_images) {
        if (img.host_base != model_map || offset < img.device_offset) continue;
        const uint64_t rel = offset - img.device_offset;
        if (rel >= img.size) continue;
        return img.device_ptr + rel;
    }
    return NULL;
}

static const char *cuda_model_image_range_ptr(
        const void *model_map,
        uint64_t    offset,
        uint64_t    bytes) {
    if (bytes == 0) return cuda_model_image_ptr(model_map, offset);
    for (const cuda_model_image &img : g_model_images) {
        if (img.host_base != model_map || offset < img.device_offset) continue;
        const uint64_t rel = offset - img.device_offset;
        if (rel <= img.size && bytes <= img.size - rel) {
            return img.device_ptr + rel;
        }
    }
    return NULL;
}

static int cuda_model_image_owned(const void *model_map) {
    return cuda_model_image_find(model_map) >= 0;
}

static uint64_t cuda_model_image_bytes(void) {
    uint64_t bytes = 0;
    for (const cuda_model_image &img : g_model_images) bytes += img.size;
    return bytes;
}

static void cuda_model_image_release_all(void) {
    for (const cuda_model_image &img : g_model_images) {
        if (img.device_ptr) (void)cudaFree(img.device_ptr);
    }
    g_model_images.clear();
}

static int cuda_stream_resident_reclaim_wait(const char *what) {
    if (!cuda_stream_selected_reuse_wait(what)) return 0;
    if (!cuda_stream_batch_selected_reuse_wait(what)) return 0;
    return 1;
}

static void cuda_stream_resident_cache_release(void) {
    if (!cuda_stream_resident_reclaim_wait(
                "streaming resident expert cache release")) {
        return;
    }
    for (cuda_stream_resident_expert &e : g_stream_resident_experts) {
        if (e.base && !e.pooled) (void)cudaFree(e.base);
    }
    g_stream_resident_experts.clear();
    g_stream_resident_index.clear();
    g_stream_resident_bytes = 0;
    g_stream_resident_clock = 0;
    for (cuda_stream_expert_slab &slab : g_stream_expert_slabs) {
        if (slab.base) (void)cudaFree(slab.base);
    }
    g_stream_expert_slabs.clear();
    g_stream_expert_free_slots.clear();
    g_stream_expert_slot_bytes = 0;
    g_stream_expert_slot_count = 0;
}

static void cuda_stream_layer_expert_cache_release(void) {
    bool any_active = false;
    for (uint32_t i = 0; i < 2u; i++) {
        if (g_stream_layer_expert_cache[i].base) {
            any_active = true;
            break;
        }
    }
    if (any_active) {
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming full-layer expert cache "
                    "release sync failed: %s\n",
                    cudaGetErrorString(sync_err));
            (void)cudaGetLastError();
        }
    }
    for (uint32_t i = 0; i < 2u; i++) {
        cuda_stream_layer_expert_cache &c = g_stream_layer_expert_cache[i];
        if (c.base) (void)cudaFree(c.base);
        memset(&c, 0, sizeof(c));
    }
}

static void cuda_stream_read_stage_release(void) {
    cuda_stream_read_pool_shutdown();
    for (uint32_t i = 0; i < DS4_ROCM_STREAM_READ_WORKERS; i++) {
        if (g_stream_read_stage_raw[i]) {
            (void)cudaFreeHost(g_stream_read_stage_raw[i]);
            g_stream_read_stage_raw[i] = NULL;
            g_stream_read_stage_bytes[i] = 0;
        }
    }
    for (uint32_t i = 0; i < DS4_ROCM_STREAM_READ_WORKERS; i++) {
        if (g_stream_read_upload_streams[i]) {
            (void)cudaStreamDestroy(g_stream_read_upload_streams[i]);
            g_stream_read_upload_streams[i] = NULL;
        }
    }
}

static void cuda_stream_batch_selected_cache_release(void) {
    (void)cuda_stream_batch_selected_reuse_wait(
            "streaming batch selected cache release");
    (void)cuda_stream_batch_selected_upload_wait_host(
            "streaming batch selected cache release upload");
    if (g_stream_batch_selected_cache.selected_ids) {
        (void)cudaFree(g_stream_batch_selected_cache.selected_ids);
    }
    if (g_stream_batch_selected_cache.pair_missing) {
        (void)cudaFree(g_stream_batch_selected_cache.pair_missing);
    }
    if (g_stream_batch_selected_cache.gate_ptrs) {
        (void)cudaFree(g_stream_batch_selected_cache.gate_ptrs);
    }
    if (g_stream_batch_selected_cache.up_ptrs) {
        (void)cudaFree(g_stream_batch_selected_cache.up_ptrs);
    }
    if (g_stream_batch_selected_cache.down_ptrs) {
        (void)cudaFree(g_stream_batch_selected_cache.down_ptrs);
    }
    if (g_stream_batch_selected_cache.resident_gate_ptrs) {
        (void)cudaFree(g_stream_batch_selected_cache.resident_gate_ptrs);
    }
    if (g_stream_batch_selected_cache.resident_up_ptrs) {
        (void)cudaFree(g_stream_batch_selected_cache.resident_up_ptrs);
    }
    if (g_stream_batch_selected_cache.missing_gate_ptrs) {
        (void)cudaFree(g_stream_batch_selected_cache.missing_gate_ptrs);
    }
    if (g_stream_batch_selected_cache.missing_up_ptrs) {
        (void)cudaFree(g_stream_batch_selected_cache.missing_up_ptrs);
    }
    if (g_stream_batch_selected_reuse_event) {
        (void)cudaEventDestroy(g_stream_batch_selected_reuse_event);
        g_stream_batch_selected_reuse_event = NULL;
    }
    if (g_stream_batch_selected_upload_ready_event) {
        (void)cudaEventDestroy(g_stream_batch_selected_upload_ready_event);
        g_stream_batch_selected_upload_ready_event = NULL;
    }
    g_stream_batch_selected_reuse_event_pending = 0;
    g_stream_batch_selected_upload_event_pending = 0;
    cuda_stream_batch_selected_stage_release();
    memset(&g_stream_batch_selected_cache, 0, sizeof(g_stream_batch_selected_cache));
}

static void cuda_stream_selected_cache_release(void) {
    (void)cuda_stream_selected_reuse_wait("streaming selected cache release");
    (void)cuda_stream_selected_upload_wait_host(
            "streaming selected cache release upload");
    if (g_stream_selected_cache.gate) (void)cudaFree(g_stream_selected_cache.gate);
    if (g_stream_selected_cache.up) (void)cudaFree(g_stream_selected_cache.up);
    if (g_stream_selected_cache.down) (void)cudaFree(g_stream_selected_cache.down);
    if (g_stream_selected_cache.slot_ids) (void)cudaFree(g_stream_selected_cache.slot_ids);
    if (g_stream_selected_cache.gate_ptrs) (void)cudaFree(g_stream_selected_cache.gate_ptrs);
    if (g_stream_selected_cache.up_ptrs) (void)cudaFree(g_stream_selected_cache.up_ptrs);
    if (g_stream_selected_cache.down_ptrs) (void)cudaFree(g_stream_selected_cache.down_ptrs);
    if (g_stream_selected_reuse_event) {
        (void)cudaEventDestroy(g_stream_selected_reuse_event);
        g_stream_selected_reuse_event = NULL;
    }
    if (g_stream_selected_upload_ready_event) {
        (void)cudaEventDestroy(g_stream_selected_upload_ready_event);
        g_stream_selected_upload_ready_event = NULL;
    }
    g_stream_selected_reuse_event_pending = 0;
    g_stream_selected_upload_event_pending = 0;
    cuda_stream_selected_stage_release();
    memset(&g_stream_selected_cache, 0, sizeof(g_stream_selected_cache));
    cuda_stream_batch_selected_cache_release();
    cuda_stream_resident_cache_release();
    cuda_stream_layer_expert_cache_release();
    cuda_stream_read_stage_release();
    g_routed_moe_selected_override_n = 0;
}

static int cuda_stream_selected_ensure_stream(void) {
    if (g_stream_selected_upload_stream) return 1;
    cudaError_t err = cudaStreamCreateWithFlags(&g_stream_selected_upload_stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected upload stream creation failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_selected_reuse_ensure_event(void) {
    if (g_stream_selected_reuse_event) return 1;
    cudaError_t err =
        cudaEventCreateWithFlags(&g_stream_selected_reuse_event,
                                 cudaEventDisableTiming);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming selected reuse event creation failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_selected_reuse_wait(const char *what) {
    if (!g_stream_selected_reuse_event_pending) return 1;
    cudaError_t err = cudaEventSynchronize(g_stream_selected_reuse_event);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "%s wait failed: %s\n",
                what ? what : "streaming selected cache reuse",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_selected_reuse_event_pending = 0;
    return 1;
}

static int cuda_stream_selected_upload_ensure_event(void) {
    if (g_stream_selected_upload_ready_event) return 1;
    cudaError_t err =
        cudaEventCreateWithFlags(&g_stream_selected_upload_ready_event,
                                 cudaEventDisableTiming);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming selected upload event creation failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_selected_upload_wait_host(const char *what) {
    if (!g_stream_selected_upload_event_pending) return 1;
    cudaError_t err = cudaEventSynchronize(g_stream_selected_upload_ready_event);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "%s wait failed: %s\n",
                what ? what : "streaming selected upload",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_selected_upload_event_pending = 0;
    return 1;
}

static int cuda_stream_selected_upload_record_ready(void) {
    if (!cuda_stream_selected_upload_ensure_event()) return 0;
    cudaError_t err = cudaEventRecord(g_stream_selected_upload_ready_event,
                                      g_stream_selected_upload_stream);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming selected upload event record failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_selected_upload_event_pending = 1;
    return 1;
}

static int cuda_stream_selected_wait_upload_ready(void) {
    if (!g_stream_selected_upload_event_pending) return 1;
#ifdef __HIP_PLATFORM_AMD__
    cudaError_t err =
        hipStreamWaitEvent(0, g_stream_selected_upload_ready_event, 0);
#else
    cudaError_t err =
        cudaStreamWaitEvent(0, g_stream_selected_upload_ready_event, 0);
#endif
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming selected upload stream wait failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_selected_mark_inflight(void) {
    if (!g_ssd_streaming_mode) return 1;
    if (!cuda_stream_selected_reuse_ensure_event()) return 0;
    cudaError_t err = cudaEventRecord(g_stream_selected_reuse_event, 0);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming selected reuse event record failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_selected_reuse_event_pending = 1;
    g_stream_selected_upload_event_pending = 0;
    return 1;
}

static int cuda_stream_batch_selected_reuse_ensure_event(void) {
    if (g_stream_batch_selected_reuse_event) return 1;
    cudaError_t err =
        cudaEventCreateWithFlags(&g_stream_batch_selected_reuse_event,
                                 cudaEventDisableTiming);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming batch selected reuse event creation failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_batch_selected_upload_ensure_event(void) {
    if (g_stream_batch_selected_upload_ready_event) return 1;
    cudaError_t err =
        cudaEventCreateWithFlags(&g_stream_batch_selected_upload_ready_event,
                                 cudaEventDisableTiming);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming batch selected upload event creation failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_batch_selected_upload_wait_host(const char *what) {
    if (!g_stream_batch_selected_upload_event_pending) return 1;
    cudaError_t err =
        cudaEventSynchronize(g_stream_batch_selected_upload_ready_event);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "%s wait failed: %s\n",
                what ? what : "streaming batch selected upload",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_batch_selected_upload_event_pending = 0;
    return 1;
}

static int cuda_stream_batch_selected_upload_record_ready(void) {
    if (!cuda_stream_batch_selected_upload_ensure_event()) return 0;
    cudaError_t err = cudaEventRecord(g_stream_batch_selected_upload_ready_event,
                                      g_stream_selected_upload_stream);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming batch selected upload event record failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_batch_selected_upload_event_pending = 1;
    return 1;
}

static int cuda_stream_batch_selected_wait_upload_ready(void) {
    if (!g_stream_batch_selected_upload_event_pending) return 1;
#ifdef __HIP_PLATFORM_AMD__
    cudaError_t err =
        hipStreamWaitEvent(0, g_stream_batch_selected_upload_ready_event, 0);
#else
    cudaError_t err =
        cudaStreamWaitEvent(0, g_stream_batch_selected_upload_ready_event, 0);
#endif
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming batch selected upload stream wait failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_batch_selected_reuse_wait(const char *what) {
    if (!g_stream_batch_selected_reuse_event_pending) return 1;
    cudaError_t err = cudaEventSynchronize(g_stream_batch_selected_reuse_event);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "%s wait failed: %s\n",
                what ? what : "streaming batch selected cache reuse",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_batch_selected_reuse_event_pending = 0;
    return 1;
}

static int cuda_stream_batch_selected_mark_inflight(void) {
    if (!g_ssd_streaming_mode) return 1;
    if (!cuda_stream_batch_selected_reuse_ensure_event()) return 0;
    cudaError_t err = cudaEventRecord(g_stream_batch_selected_reuse_event, 0);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming batch selected reuse event record failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    g_stream_batch_selected_reuse_event_pending = 1;
    g_stream_batch_selected_upload_event_pending = 0;
    return 1;
}

static void cuda_stream_selected_stage_release(void) {
    if (g_stream_selected_cache.gate_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_selected_cache.gate_ptrs_stage);
    }
    if (g_stream_selected_cache.up_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_selected_cache.up_ptrs_stage);
    }
    if (g_stream_selected_cache.down_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_selected_cache.down_ptrs_stage);
    }
    g_stream_selected_cache.gate_ptrs_stage = NULL;
    g_stream_selected_cache.up_ptrs_stage = NULL;
    g_stream_selected_cache.down_ptrs_stage = NULL;
}

static int cuda_stream_selected_ensure_buffers(uint64_t gate_bytes, uint64_t down_bytes) {
    if (gate_bytes == 0 || down_bytes == 0) return 0;
    if (!cuda_stream_selected_upload_wait_host(
                "streaming selected cache upload")) {
        return 0;
    }
    cudaError_t err = cudaSuccess;
    if (g_stream_selected_cache.gate_capacity < gate_bytes) {
        if (g_stream_selected_cache.gate) (void)cudaFree(g_stream_selected_cache.gate);
        if (g_stream_selected_cache.up) (void)cudaFree(g_stream_selected_cache.up);
        g_stream_selected_cache.gate = NULL;
        g_stream_selected_cache.up = NULL;
        g_stream_selected_cache.gate_capacity = 0;
        err = cudaMalloc((void **)&g_stream_selected_cache.gate, (size_t)gate_bytes);
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_selected_cache.up, (size_t)gate_bytes);
        }
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected gate/up alloc failed (%.2f MiB): %s\n",
                    (double)gate_bytes / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        g_stream_selected_cache.gate_capacity = gate_bytes;
    }
    if (g_stream_selected_cache.down_capacity < down_bytes) {
        if (g_stream_selected_cache.down) (void)cudaFree(g_stream_selected_cache.down);
        g_stream_selected_cache.down = NULL;
        g_stream_selected_cache.down_capacity = 0;
        err = cudaMalloc((void **)&g_stream_selected_cache.down, (size_t)down_bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected down alloc failed (%.2f MiB): %s\n",
                    (double)down_bytes / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        g_stream_selected_cache.down_capacity = down_bytes;
    }
    if (!g_stream_selected_cache.slot_ids) {
        err = cudaMalloc((void **)&g_stream_selected_cache.slot_ids,
                         DS4_ROCM_N_EXPERT_USED * sizeof(int32_t));
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected slot-id alloc failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        int32_t slots[DS4_ROCM_N_EXPERT_USED];
        for (uint32_t i = 0; i < DS4_ROCM_N_EXPERT_USED; i++) slots[i] = (int32_t)i;
        err = cudaMemcpy(g_stream_selected_cache.slot_ids,
                         slots,
                         sizeof(slots),
                         cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected slot-id upload failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        g_stream_selected_cache.slot_tensor.ptr = g_stream_selected_cache.slot_ids;
        g_stream_selected_cache.slot_tensor.bytes =
            DS4_ROCM_N_EXPERT_USED * sizeof(int32_t);
        g_stream_selected_cache.slot_tensor.owner = 0;
    }
    if (!g_stream_selected_cache.gate_ptrs) {
        err = cudaMalloc((void **)&g_stream_selected_cache.gate_ptrs,
                         DS4_ROCM_N_EXPERT_USED * sizeof(char *));
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_selected_cache.up_ptrs,
                             DS4_ROCM_N_EXPERT_USED * sizeof(char *));
        }
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_selected_cache.down_ptrs,
                             DS4_ROCM_N_EXPERT_USED * sizeof(char *));
        }
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected pointer table alloc failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
    }
    if (!g_stream_selected_cache.gate_ptrs_stage) {
        void *stage = NULL;
        err = cudaMallocHost(&stage, DS4_ROCM_N_EXPERT_USED * sizeof(char *));
        g_stream_selected_cache.gate_ptrs_stage =
            err == cudaSuccess ? (const char **)stage : NULL;
        stage = NULL;
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, DS4_ROCM_N_EXPERT_USED * sizeof(char *));
            g_stream_selected_cache.up_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
            stage = NULL;
        }
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, DS4_ROCM_N_EXPERT_USED * sizeof(char *));
            g_stream_selected_cache.down_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
        }
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming selected pointer staging alloc failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            cuda_stream_selected_stage_release();
            return 0;
        }
    }
    return 1;
}

static void cuda_stream_batch_selected_stage_release(void) {
    if (g_stream_batch_selected_cache.selected_stage) {
        (void)cudaFreeHost(g_stream_batch_selected_cache.selected_stage);
    }
    if (g_stream_batch_selected_cache.pair_missing_stage) {
        (void)cudaFreeHost(g_stream_batch_selected_cache.pair_missing_stage);
    }
    if (g_stream_batch_selected_cache.gate_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_batch_selected_cache.gate_ptrs_stage);
    }
    if (g_stream_batch_selected_cache.up_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_batch_selected_cache.up_ptrs_stage);
    }
    if (g_stream_batch_selected_cache.down_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_batch_selected_cache.down_ptrs_stage);
    }
    if (g_stream_batch_selected_cache.resident_gate_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_batch_selected_cache.resident_gate_ptrs_stage);
    }
    if (g_stream_batch_selected_cache.resident_up_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_batch_selected_cache.resident_up_ptrs_stage);
    }
    if (g_stream_batch_selected_cache.missing_gate_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_batch_selected_cache.missing_gate_ptrs_stage);
    }
    if (g_stream_batch_selected_cache.missing_up_ptrs_stage) {
        (void)cudaFreeHost((void *)g_stream_batch_selected_cache.missing_up_ptrs_stage);
    }
    g_stream_batch_selected_cache.selected_stage = NULL;
    g_stream_batch_selected_cache.selected_stage_capacity = 0;
    g_stream_batch_selected_cache.pair_missing_stage = NULL;
    g_stream_batch_selected_cache.pair_missing_stage_capacity = 0;
    g_stream_batch_selected_cache.gate_ptrs_stage = NULL;
    g_stream_batch_selected_cache.up_ptrs_stage = NULL;
    g_stream_batch_selected_cache.down_ptrs_stage = NULL;
    g_stream_batch_selected_cache.resident_gate_ptrs_stage = NULL;
    g_stream_batch_selected_cache.resident_up_ptrs_stage = NULL;
    g_stream_batch_selected_cache.missing_gate_ptrs_stage = NULL;
    g_stream_batch_selected_cache.missing_up_ptrs_stage = NULL;
    g_stream_batch_selected_cache.ptr_stage_capacity = 0;
}

static int cuda_stream_batch_selected_ensure_buffers(
        uint64_t n_ids,
        uint32_t n_unique) {
    if (n_ids == 0 || n_unique == 0) return 0;
    if (!cuda_stream_batch_selected_reuse_wait(
                "streaming batch selected cache reuse")) {
        return 0;
    }
    if (!cuda_stream_batch_selected_upload_wait_host(
                "streaming batch selected cache upload")) {
        return 0;
    }
    cudaError_t err = cudaSuccess;
    const uint64_t selected_bytes = n_ids * sizeof(int32_t);
    if (g_stream_batch_selected_cache.selected_capacity < selected_bytes) {
        if (g_stream_batch_selected_cache.selected_ids) {
            (void)cudaFree(g_stream_batch_selected_cache.selected_ids);
            g_stream_batch_selected_cache.selected_ids = NULL;
            g_stream_batch_selected_cache.selected_capacity = 0;
        }
        err = cudaMalloc((void **)&g_stream_batch_selected_cache.selected_ids,
                         (size_t)selected_bytes);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming batch selected-id alloc failed "
                    "(%.2f MiB): %s\n",
                    (double)selected_bytes / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        g_stream_batch_selected_cache.selected_capacity = selected_bytes;
    }
    if (g_stream_batch_selected_cache.pair_missing_capacity < n_ids) {
        if (g_stream_batch_selected_cache.pair_missing) {
            (void)cudaFree(g_stream_batch_selected_cache.pair_missing);
            g_stream_batch_selected_cache.pair_missing = NULL;
            g_stream_batch_selected_cache.pair_missing_capacity = 0;
        }
        err = cudaMalloc((void **)&g_stream_batch_selected_cache.pair_missing,
                         (size_t)n_ids);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming batch selected split-flag alloc failed "
                    "(%.2f MiB): %s\n",
                    (double)n_ids / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        g_stream_batch_selected_cache.pair_missing_capacity = n_ids;
    }
    if (g_stream_batch_selected_cache.ptr_capacity < n_unique) {
        if (g_stream_batch_selected_cache.gate_ptrs) {
            (void)cudaFree(g_stream_batch_selected_cache.gate_ptrs);
            (void)cudaFree(g_stream_batch_selected_cache.up_ptrs);
            (void)cudaFree(g_stream_batch_selected_cache.down_ptrs);
            (void)cudaFree(g_stream_batch_selected_cache.resident_gate_ptrs);
            (void)cudaFree(g_stream_batch_selected_cache.resident_up_ptrs);
            (void)cudaFree(g_stream_batch_selected_cache.missing_gate_ptrs);
            (void)cudaFree(g_stream_batch_selected_cache.missing_up_ptrs);
            g_stream_batch_selected_cache.gate_ptrs = NULL;
            g_stream_batch_selected_cache.up_ptrs = NULL;
            g_stream_batch_selected_cache.down_ptrs = NULL;
            g_stream_batch_selected_cache.resident_gate_ptrs = NULL;
            g_stream_batch_selected_cache.resident_up_ptrs = NULL;
            g_stream_batch_selected_cache.missing_gate_ptrs = NULL;
            g_stream_batch_selected_cache.missing_up_ptrs = NULL;
            g_stream_batch_selected_cache.ptr_capacity = 0;
        }
        err = cudaMalloc((void **)&g_stream_batch_selected_cache.gate_ptrs,
                         (size_t)n_unique * sizeof(char *));
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_batch_selected_cache.up_ptrs,
                             (size_t)n_unique * sizeof(char *));
        }
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_batch_selected_cache.down_ptrs,
                             (size_t)n_unique * sizeof(char *));
        }
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_batch_selected_cache.resident_gate_ptrs,
                             (size_t)n_unique * sizeof(char *));
        }
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_batch_selected_cache.resident_up_ptrs,
                             (size_t)n_unique * sizeof(char *));
        }
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_batch_selected_cache.missing_gate_ptrs,
                             (size_t)n_unique * sizeof(char *));
        }
        if (err == cudaSuccess) {
            err = cudaMalloc((void **)&g_stream_batch_selected_cache.missing_up_ptrs,
                             (size_t)n_unique * sizeof(char *));
        }
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming batch pointer-table alloc failed "
                    "(unique=%u): %s\n",
                    n_unique,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        g_stream_batch_selected_cache.ptr_capacity = n_unique;
    }
    if (g_stream_batch_selected_cache.selected_stage_capacity < selected_bytes ||
        g_stream_batch_selected_cache.pair_missing_stage_capacity < n_ids ||
        g_stream_batch_selected_cache.ptr_stage_capacity < n_unique) {
        cuda_stream_batch_selected_stage_release();
        err = cudaMallocHost((void **)&g_stream_batch_selected_cache.selected_stage,
                             (size_t)selected_bytes);
        if (err == cudaSuccess) {
            err = cudaMallocHost((void **)&g_stream_batch_selected_cache.pair_missing_stage,
                                 (size_t)n_ids);
        }
        void *stage = NULL;
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, (size_t)n_unique * sizeof(char *));
            g_stream_batch_selected_cache.gate_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
            stage = NULL;
        }
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, (size_t)n_unique * sizeof(char *));
            g_stream_batch_selected_cache.up_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
            stage = NULL;
        }
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, (size_t)n_unique * sizeof(char *));
            g_stream_batch_selected_cache.down_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
            stage = NULL;
        }
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, (size_t)n_unique * sizeof(char *));
            g_stream_batch_selected_cache.resident_gate_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
            stage = NULL;
        }
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, (size_t)n_unique * sizeof(char *));
            g_stream_batch_selected_cache.resident_up_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
            stage = NULL;
        }
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, (size_t)n_unique * sizeof(char *));
            g_stream_batch_selected_cache.missing_gate_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
            stage = NULL;
        }
        if (err == cudaSuccess) {
            err = cudaMallocHost(&stage, (size_t)n_unique * sizeof(char *));
            g_stream_batch_selected_cache.missing_up_ptrs_stage =
                err == cudaSuccess ? (const char **)stage : NULL;
        }
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming batch selected staging alloc failed "
                    "(ids=%.2f MiB unique=%u): %s\n",
                    (double)selected_bytes / 1048576.0,
                    n_unique,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            cuda_stream_batch_selected_stage_release();
            return 0;
        }
        g_stream_batch_selected_cache.selected_stage_capacity = selected_bytes;
        g_stream_batch_selected_cache.pair_missing_stage_capacity = n_ids;
        g_stream_batch_selected_cache.ptr_stage_capacity = n_unique;
    }
    g_stream_batch_selected_cache.selected_tensor.ptr =
        g_stream_batch_selected_cache.selected_ids;
    g_stream_batch_selected_cache.selected_tensor.bytes = selected_bytes;
    g_stream_batch_selected_cache.selected_tensor.owner = 0;
    return 1;
}

static int cuda_stream_selected_is_current(
        const cuda_stream_resident_expert &e,
        uint32_t layer,
        const int32_t *selected_ids,
        uint32_t n_selected) {
    if (!selected_ids || e.layer != layer) return 0;
    for (uint32_t i = 0; i < n_selected; i++) {
        if (e.expert == selected_ids[i]) return 1;
    }
    return 0;
}

static cuda_stream_resident_key cuda_stream_resident_make_key(
        const void *model_map,
        uint32_t layer,
        int32_t expert,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    cuda_stream_resident_key k;
    k.model_map = model_map;
    k.layer = layer;
    k.expert = expert;
    k.gate_offset = gate_offset;
    k.up_offset = up_offset;
    k.down_offset = down_offset;
    k.gate_expert_bytes = gate_expert_bytes;
    k.down_expert_bytes = down_expert_bytes;
    return k;
}

static cuda_stream_resident_key cuda_stream_resident_entry_key(
        const cuda_stream_resident_expert &e) {
    return cuda_stream_resident_make_key(e.model_map,
                                         e.layer,
                                         e.expert,
                                         e.gate_offset,
                                         e.up_offset,
                                         e.down_offset,
                                         e.gate_expert_bytes,
                                         e.down_expert_bytes);
}

static int cuda_stream_resident_find(
        const void *model_map,
        uint32_t layer,
        int32_t expert,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    const cuda_stream_resident_key key =
        cuda_stream_resident_make_key(model_map,
                                      layer,
                                      expert,
                                      gate_offset,
                                      up_offset,
                                      down_offset,
                                      gate_expert_bytes,
                                      down_expert_bytes);
    const auto it = g_stream_resident_index.find(key);
    if (it != g_stream_resident_index.end() &&
        it->second < g_stream_resident_experts.size()) {
        return (int)it->second;
    }
    return -1;
}

static int cuda_stream_resident_evict_at(size_t idx) {
    if (idx >= g_stream_resident_experts.size()) return 0;
    if (!cuda_stream_resident_reclaim_wait(
                "streaming resident expert cache eviction")) {
        return 0;
    }
    cuda_stream_resident_expert &e = g_stream_resident_experts[idx];
    const cuda_stream_resident_key evicted_key =
        cuda_stream_resident_entry_key(e);
    if (cuda_stream_cache_stats_on()) {
        g_stream_cache_stats.evictions++;
        g_stream_cache_stats.evict_bytes += e.bytes;
    }
    if (e.base) {
        if (e.pooled) g_stream_expert_free_slots.push_back(e.base);
        else (void)cudaFree(e.base);
    }
    if (g_stream_resident_bytes >= e.bytes) {
        g_stream_resident_bytes -= e.bytes;
    } else {
        g_stream_resident_bytes = 0;
    }
    g_stream_resident_index.erase(evicted_key);
    const size_t last = g_stream_resident_experts.size() - 1u;
    if (idx != last) {
        g_stream_resident_experts[idx] = g_stream_resident_experts[last];
        g_stream_resident_index[cuda_stream_resident_entry_key(
                g_stream_resident_experts[idx])] = idx;
    }
    g_stream_resident_experts.pop_back();
    return 1;
}

static int cuda_stream_resident_evict_one(
        uint32_t layer,
        const int32_t *selected_ids,
        uint32_t n_selected) {
    size_t victim = (size_t)-1;
    uint64_t oldest = UINT64_MAX;
    if (cuda_stream_evict_past_layers_first()) {
        for (size_t i = 0; i < g_stream_resident_experts.size(); i++) {
            const cuda_stream_resident_expert &e =
                g_stream_resident_experts[i];
            if (e.layer > layer ||
                cuda_stream_selected_is_current(e,
                                                layer,
                                                selected_ids,
                                                n_selected)) {
                continue;
            }
            if (e.last_used < oldest) {
                oldest = e.last_used;
                victim = i;
            }
        }
        if (victim != (size_t)-1) {
            return cuda_stream_resident_evict_at(victim);
        }
    }
    oldest = UINT64_MAX;
    for (size_t i = 0; i < g_stream_resident_experts.size(); i++) {
        const cuda_stream_resident_expert &e = g_stream_resident_experts[i];
        if (cuda_stream_selected_is_current(e, layer, selected_ids, n_selected)) {
            continue;
        }
        if (e.last_used < oldest) {
            oldest = e.last_used;
            victim = i;
        }
    }
    if (victim == (size_t)-1) return 0;
    return cuda_stream_resident_evict_at(victim);
}

static uint64_t cuda_stream_resident_free_reserve_bytes(void) {
    /*
     * Headroom kept free on the (unified-memory) device while growing the
     * expert cache.  It must cover decode scratch and transient graph buffers
     * but every reserved GiB is a GiB not spent caching experts, so keep it
     * tight.  Override with DS4_ROCM_STREAM_FREE_RESERVE_GB.
     */
    static int64_t cached = -1;
    if (cached < 0) {
        const char *env = getenv("DS4_ROCM_STREAM_FREE_RESERVE_GB");
        uint64_t gib = 16;
        if (env && env[0]) {
            char *end = NULL;
            errno = 0;
            unsigned long v = strtoul(env, &end, 10);
            if (end != env && *end == '\0' && errno == 0 && v >= 2 && v <= 64) {
                gib = (uint64_t)v;
            }
        }
        cached = (int64_t)(gib * 1024ull * 1024ull * 1024ull);
    }
    return (uint64_t)cached;
}

static int cuda_stream_resident_make_room(
        uint64_t bytes,
        uint32_t layer,
        const int32_t *selected_ids,
        uint32_t n_selected) {
    while (g_stream_resident_experts.size() >= g_stream_expert_cache_budget) {
        if (!cuda_stream_resident_evict_one(layer, selected_ids, n_selected)) {
            break;
        }
    }

    size_t free_b = 0;
    size_t total_b = 0;
    const uint64_t reserve = cuda_stream_resident_free_reserve_bytes();
    while (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        (void)total_b;
        if ((uint64_t)free_b >= reserve &&
            bytes <= (uint64_t)free_b - reserve) {
            return 1;
        }
        if (!cuda_stream_resident_evict_one(layer, selected_ids, n_selected)) {
            return 0;
        }
    }
    (void)cudaGetLastError();
    return 1;
}

static int cuda_stream_expert_slab_grow(uint64_t slot_bytes) {
    const uint64_t slab_target_bytes = 1024ull * 1024ull * 1024ull;
    if (g_stream_expert_slot_count >= g_stream_expert_cache_budget) return 0;
    uint32_t slab_slots =
        slot_bytes >= slab_target_bytes ?
            1u : (uint32_t)(slab_target_bytes / slot_bytes);
    const uint32_t want =
        g_stream_expert_cache_budget - g_stream_expert_slot_count;
    if (slab_slots > want) slab_slots = want;
    while (slab_slots != 0) {
        uint64_t slab_bytes = 0;
        if (!cuda_u64_mul_checked(slab_slots, slot_bytes, &slab_bytes)) {
            slab_slots >>= 1u;
            continue;
        }
        size_t free_b = 0;
        size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            (void)total_b;
            const uint64_t reserve = cuda_stream_resident_free_reserve_bytes();
            if ((uint64_t)free_b < reserve ||
                slab_bytes > (uint64_t)free_b - reserve) {
                slab_slots >>= 1u;
                continue;
            }
        } else {
            (void)cudaGetLastError();
        }
        void *base = NULL;
        cudaError_t err = cudaMalloc(&base, (size_t)slab_bytes);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            slab_slots >>= 1u;
            continue;
        }
        g_stream_expert_slabs.push_back({(char *)base, slab_bytes});
        g_stream_expert_free_slots.reserve(
                g_stream_expert_free_slots.size() + slab_slots);
        for (uint32_t i = 0; i < slab_slots; i++) {
            g_stream_expert_free_slots.push_back(
                    (char *)base + (uint64_t)i * slot_bytes);
        }
        g_stream_expert_slot_count += slab_slots;
        return 1;
    }
    return 0;
}

static char *cuda_stream_expert_slot_acquire(
        uint64_t bytes,
        uint32_t layer,
        const int32_t *selected_ids,
        uint32_t n_selected) {
    if (g_stream_expert_slot_bytes == 0) g_stream_expert_slot_bytes = bytes;
    if (bytes != g_stream_expert_slot_bytes) return NULL;
    for (;;) {
        if (!g_stream_expert_free_slots.empty()) {
            char *slot = g_stream_expert_free_slots.back();
            g_stream_expert_free_slots.pop_back();
            return slot;
        }
        if (g_stream_expert_slot_count < g_stream_expert_cache_budget &&
            cuda_stream_expert_slab_grow(bytes)) {
            continue;
        }
        if (!cuda_stream_resident_evict_one(layer, selected_ids, n_selected)) {
            return NULL;
        }
    }
}

static int cuda_stream_resident_alloc(
        const void *model_map,
        uint32_t layer,
        int32_t expert,
        const int32_t *selected_ids,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (g_stream_expert_cache_budget == 0) return -1;
    if (!cuda_stream_resident_reclaim_wait(
                "streaming resident expert cache allocation")) {
        return -1;
    }
    uint64_t bytes = 0;
    uint64_t gate_pair = 0;
    if (!cuda_u64_mul_checked(2u, gate_expert_bytes, &gate_pair) ||
        gate_pair > UINT64_MAX - down_expert_bytes) {
        return -1;
    }
    bytes = gate_pair + down_expert_bytes;

    void *base = cuda_stream_expert_slot_acquire(bytes,
                                                 layer,
                                                 selected_ids,
                                                 n_selected);
    const int pooled = base != NULL;
    if (!pooled && bytes == g_stream_expert_slot_bytes) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming expert cache cannot reserve a "
                "%.2f MiB slot for layer=%u expert=%d\n",
                (double)bytes / 1048576.0,
                layer,
                expert);
        return -1;
    }
    if (!pooled) {
        /*
         * Mixed-precision layers whose experts do not match the slab size
         * class fall back to dedicated allocations.
         */
        if (!cuda_stream_resident_make_room(bytes, layer, selected_ids, n_selected)) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming expert cache cannot keep %.2f MiB "
                    "for layer=%u expert=%d while preserving %.2f GiB free\n",
                    (double)bytes / 1048576.0,
                    layer,
                    expert,
                    (double)cuda_stream_resident_free_reserve_bytes() / 1073741824.0);
            return -1;
        }

        cudaError_t err = cudaMalloc(&base, (size_t)bytes);
        while (err != cudaSuccess && cuda_stream_resident_evict_one(layer, selected_ids, n_selected)) {
            (void)cudaGetLastError();
            err = cudaMalloc(&base, (size_t)bytes);
        }
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming expert cache allocation failed "
                    "for layer=%u expert=%d (%.2f MiB): %s\n",
                    layer,
                    expert,
                    (double)bytes / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return -1;
        }
    }

    cuda_stream_resident_expert e;
    memset(&e, 0, sizeof(e));
    e.model_map = model_map;
    e.layer = layer;
    e.expert = expert;
    e.gate_expert_bytes = gate_expert_bytes;
    e.down_expert_bytes = down_expert_bytes;
    e.gate_offset = gate_offset;
    e.up_offset = up_offset;
    e.down_offset = down_offset;
    e.base = (char *)base;
    e.gate = e.base;
    e.up = e.base + gate_expert_bytes;
    e.down = e.base + 2u * gate_expert_bytes;
    e.bytes = bytes;
    e.last_used = ++g_stream_resident_clock;
    e.pooled = pooled;
    g_stream_resident_experts.push_back(e);
    g_stream_resident_index[cuda_stream_resident_entry_key(e)] =
        g_stream_resident_experts.size() - 1u;
    g_stream_resident_bytes += bytes;
    if (cuda_stream_cache_stats_on()) {
        g_stream_cache_stats.allocs++;
        g_stream_cache_stats.alloc_bytes += bytes;
    }
    cuda_stream_cache_stats_note_resident();
    return (int)g_stream_resident_experts.size() - 1;
}

typedef struct cuda_stream_read_job {
    char *dst;
    uint64_t offset;
    uint64_t bytes;
    void *host_raw;
    void *host_buf;
    int ok;
    int uploaded;
    int errnum;
    int direct;
} cuda_stream_read_job;

struct cuda_stream_batch_selected_pending {
    int active;
    const void *model_map;
    uint32_t layer;
    uint32_t n_total_expert;
    uint32_t n_selected;
    uint32_t n_tokens;
    uint32_t n_unique;
    uint32_t resident_count;
    uint32_t missing_count;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    cuda_stream_read_job read_jobs[DS4_ROCM_STREAM_READ_MAX_JOBS];
    uint32_t read_job_count;
};

static cuda_stream_batch_selected_pending g_stream_batch_selected_pending;

struct cuda_stream_selected_pending {
    int active;
    const void *model_map;
    uint32_t layer;
    uint32_t n_total_expert;
    uint32_t n_selected;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t gate_expert_bytes;
    uint64_t down_expert_bytes;
    uint32_t resident_mask;
    uint32_t missing_mask;
    int32_t selected_ids[DS4_ROCM_N_EXPERT_USED];
    cuda_stream_read_job read_jobs[DS4_ROCM_N_EXPERT_USED * 3u];
    uint32_t read_job_count;
};

static cuda_stream_selected_pending g_stream_selected_pending;

typedef struct cuda_stream_read_profile_span {
    uint64_t offset;
    uint64_t end;
} cuda_stream_read_profile_span;

static uint64_t cuda_stream_read_profile_us(double seconds) {
    return seconds <= 0.0 ? 0u : (uint64_t)(seconds * 1000000.0 + 0.5);
}

static void cuda_stream_read_profile_coalesce(
        cuda_stream_read_profile_span *spans,
        uint32_t count,
        uint64_t max_gap,
        uint64_t *groups_out,
        uint64_t *extra_out) {
    uint64_t groups = 0;
    uint64_t extra = 0;
    uint64_t cur_end = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (spans[i].end <= spans[i].offset) continue;
        if (groups == 0) {
            groups = 1;
            cur_end = spans[i].end;
            continue;
        }
        if (spans[i].offset <= cur_end) {
            if (spans[i].end > cur_end) cur_end = spans[i].end;
            continue;
        }
        const uint64_t gap = spans[i].offset - cur_end;
        if (gap <= max_gap) {
            extra += gap;
            if (spans[i].end > cur_end) cur_end = spans[i].end;
            continue;
        }
        groups++;
        cur_end = spans[i].end;
    }
    if (groups_out) *groups_out = groups;
    if (extra_out) *extra_out = extra;
}

static void cuda_stream_read_profile_note_jobs(
        const cuda_stream_read_job *jobs,
        uint32_t count) {
    if (g_stream_read_profile_enabled != 1 || !jobs || count == 0) return;
    if (count > DS4_ROCM_STREAM_READ_MAX_JOBS) return;

    cuda_stream_read_profile_span spans[DS4_ROCM_STREAM_READ_MAX_JOBS];
    uint32_t n = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (jobs[i].bytes == 0) continue;
        spans[n].offset = jobs[i].offset;
        spans[n].end = jobs[i].offset > UINT64_MAX - jobs[i].bytes ?
            UINT64_MAX : jobs[i].offset + jobs[i].bytes;
        n++;
    }
    for (uint32_t i = 1; i < n; i++) {
        const cuda_stream_read_profile_span x = spans[i];
        uint32_t j = i;
        while (j != 0 && spans[j - 1].offset > x.offset) {
            spans[j] = spans[j - 1];
            j--;
        }
        spans[j] = x;
    }

    uint64_t exact_groups = 0;
    uint64_t gap1m_groups = 0;
    uint64_t gap4m_groups = 0;
    uint64_t exact_extra = 0;
    uint64_t gap1m_extra = 0;
    uint64_t gap4m_extra = 0;
    cuda_stream_read_profile_coalesce(spans, n, 0,
                                      &exact_groups, &exact_extra);
    cuda_stream_read_profile_coalesce(spans, n, 1ull * 1048576ull,
                                      &gap1m_groups, &gap1m_extra);
    cuda_stream_read_profile_coalesce(spans, n, 4ull * 1048576ull,
                                      &gap4m_groups, &gap4m_extra);

    (void)exact_extra;
    g_stream_read_profile_start_calls++;
    g_stream_read_profile_exact_groups += exact_groups;
    g_stream_read_profile_gap1m_groups += gap1m_groups;
    g_stream_read_profile_gap4m_groups += gap4m_groups;
    g_stream_read_profile_gap1m_extra += gap1m_extra;
    g_stream_read_profile_gap4m_extra += gap4m_extra;
}

static void cuda_stream_read_profile_print(void) {
    if (g_stream_read_profile_jobs == 0u &&
        g_stream_read_profile_wait_calls == 0u) {
        return;
    }
    const double jobs = g_stream_read_profile_jobs ?
        (double)g_stream_read_profile_jobs : 1.0;
    const double waits = g_stream_read_profile_wait_calls ?
        (double)g_stream_read_profile_wait_calls : 1.0;
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX "stream read profile jobs=%llu bytes=%.2f GiB "
            "read=%.3f ms upload=%.3f ms wait=%.3f ms "
            "avg_job=%.3f ms avg_wait=%.3f ms\n",
            (unsigned long long)g_stream_read_profile_jobs,
            (double)g_stream_read_profile_bytes / 1073741824.0,
            (double)g_stream_read_profile_read_us / 1000.0,
            (double)g_stream_read_profile_upload_us / 1000.0,
            (double)g_stream_read_profile_wait_us / 1000.0,
            (double)(g_stream_read_profile_read_us +
                     g_stream_read_profile_upload_us) / 1000.0 / jobs,
            (double)g_stream_read_profile_wait_us / 1000.0 / waits);
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX "stream read locality batches=%llu "
            "exact_jobs=%llu gap1m_jobs=%llu gap1m_extra=%.2f GiB "
            "gap4m_jobs=%llu gap4m_extra=%.2f GiB\n",
            (unsigned long long)g_stream_read_profile_start_calls,
            (unsigned long long)g_stream_read_profile_exact_groups,
            (unsigned long long)g_stream_read_profile_gap1m_groups,
            (double)g_stream_read_profile_gap1m_extra / 1073741824.0,
            (unsigned long long)g_stream_read_profile_gap4m_groups,
            (double)g_stream_read_profile_gap4m_extra / 1073741824.0);
}

static int cuda_stream_read_profile_enabled(void) {
    if (g_stream_read_profile_enabled < 0) {
        const char *env = getenv("DS4_ROCM_STREAM_READ_PROFILE");
        g_stream_read_profile_enabled =
            (env != NULL && env[0] != '\0' && strcmp(env, "0") != 0) ? 1 : 0;
        if (g_stream_read_profile_enabled &&
            !g_stream_read_profile_registered) {
            atexit(cuda_stream_read_profile_print);
            g_stream_read_profile_registered = 1;
        }
    }
    return g_stream_read_profile_enabled;
}

static int cuda_stream_read_direct_disabled(void) {
    if (g_stream_read_direct_disabled < 0) {
        const char *env = getenv("DS4_ROCM_STREAM_NO_DIRECT");
        g_stream_read_direct_disabled =
            (env != NULL && env[0] != '\0' && strcmp(env, "0") != 0) ? 1 : 0;
    }
    return g_stream_read_direct_disabled;
}

static void cuda_stream_read_job_run(cuda_stream_read_job *job,
                                     void *stage,
                                     uint64_t stage_bytes) {
    if (!job) return;
    job->ok = 0;
    job->uploaded = 0;
    job->errnum = 0;
    job->direct = 0;
    if (!stage || job->bytes == 0 || g_model_fd < 0) {
        job->errnum = EINVAL;
        return;
    }
    job->host_raw = stage;
    job->host_buf = stage;
#if defined(__linux__) && defined(O_DIRECT)
    /*
     * Direct reads skip the page cache: no page allocation, no extra copy and
     * no POSIX_FADV_DONTNEED churn per streamed expert.  Alignment slack is
     * pre-reserved in the staging buffers.  On any direct-read failure fall
     * back to the buffered fd for this job only; the shared direct fd is left
     * alone so concurrent workers are unaffected.
     */
    if (!cuda_stream_read_direct_disabled() &&
        g_model_direct_fd >= 0 &&
        g_model_direct_align > 1 &&
        g_model_file_size != 0) {
        const uint64_t aligned_off =
            cuda_round_down(job->offset, g_model_direct_align);
        const uint64_t delta = job->offset - aligned_off;
        const uint64_t read_size =
            cuda_round_up(delta + job->bytes, g_model_direct_align);
        if (read_size <= stage_bytes &&
            aligned_off <= g_model_file_size &&
            read_size <= g_model_file_size - aligned_off &&
            cuda_pread_full(g_model_direct_fd, stage, read_size, aligned_off)) {
            job->host_buf = (char *)stage + delta;
            job->direct = 1;
            job->ok = 1;
            return;
        }
    }
#endif
    if (cuda_pread_full(g_model_fd, job->host_buf, job->bytes, job->offset)) {
        job->ok = 1;
    } else {
        job->errnum = errno ? errno : EIO;
    }
}

static int cuda_stream_read_job_upload(
        cuda_stream_read_job *job,
        cudaStream_t stream) {
    if (!job || !job->ok || !job->dst || !job->host_buf || !stream) {
        if (job) job->errnum = EINVAL;
        return 0;
    }
    cudaError_t err = cudaMemcpyAsync(job->dst,
                                      job->host_buf,
                                      (size_t)job->bytes,
                                      cudaMemcpyHostToDevice,
                                      stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming read-worker upload failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        job->ok = 0;
        job->errnum = EIO;
        return 0;
    }
    job->uploaded = 1;
    if (!job->direct) cuda_model_drop_file_pages(job->offset, job->bytes);
    return 1;
}

static void *cuda_stream_read_worker(void *arg) {
    const uint32_t worker_id = arg ? *(const uint32_t *)arg : 0u;
    (void)cudaSetDevice(0);
    for (;;) {
        pthread_mutex_lock(&g_stream_read_mutex);
        while (!g_stream_read_pool_stop &&
               (!g_stream_read_active_jobs ||
                g_stream_read_active_next >= g_stream_read_active_count)) {
            pthread_cond_wait(&g_stream_read_work_cond, &g_stream_read_mutex);
        }
        if (g_stream_read_pool_stop) {
            pthread_mutex_unlock(&g_stream_read_mutex);
            break;
        }
        const uint32_t idx = g_stream_read_active_next++;
        cuda_stream_read_job *job = &g_stream_read_active_jobs[idx];
        void *stage = NULL;
        uint64_t stage_bytes = 0;
        if (worker_id < DS4_ROCM_STREAM_READ_WORKERS) {
            stage = g_stream_read_stage_raw[worker_id];
            stage_bytes = g_stream_read_stage_bytes[worker_id];
        }
        pthread_mutex_unlock(&g_stream_read_mutex);

        const int profile = g_stream_read_profile_enabled == 1;
        const double read_t0 = profile ? cuda_wall_sec() : 0.0;
        cuda_stream_read_job_run(job, stage, stage_bytes);
        uint64_t read_us = 0;
        uint64_t upload_us = 0;
        if (profile) {
            read_us = cuda_stream_read_profile_us(cuda_wall_sec() - read_t0);
        }
        if (job->ok) {
            const double upload_t0 = profile ? cuda_wall_sec() : 0.0;
            (void)cuda_stream_read_job_upload(
                    job,
                    worker_id < DS4_ROCM_STREAM_READ_WORKERS ?
                        g_stream_read_upload_streams[worker_id] : NULL);
            if (profile) {
                upload_us =
                    cuda_stream_read_profile_us(cuda_wall_sec() - upload_t0);
            }
        }

        pthread_mutex_lock(&g_stream_read_mutex);
        if (profile) {
            g_stream_read_profile_jobs++;
            g_stream_read_profile_bytes += job->bytes;
            g_stream_read_profile_read_us += read_us;
            g_stream_read_profile_upload_us += upload_us;
        }
        if (!job->ok) g_stream_read_active_ok = 0;
        g_stream_read_active_done++;
        if (g_stream_read_active_done >= g_stream_read_active_count) {
            pthread_cond_signal(&g_stream_read_done_cond);
        }
        pthread_mutex_unlock(&g_stream_read_mutex);
    }
    return NULL;
}

static uint32_t cuda_stream_read_worker_count(void) {
    const char *env = getenv("DS4_ROCM_STREAM_READ_WORKERS");
    if (env && env[0]) {
        char *end = NULL;
        errno = 0;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && errno == 0) {
            if (v == 0) return 1u;
            if (v > DS4_ROCM_STREAM_READ_WORKERS) {
                return DS4_ROCM_STREAM_READ_WORKERS;
            }
            return (uint32_t)v;
        }
    }
    return DS4_ROCM_STREAM_READ_DEFAULT_WORKERS;
}

static void cuda_stream_read_upload_streams_destroy(void) {
    for (uint32_t i = 0; i < DS4_ROCM_STREAM_READ_WORKERS; i++) {
        if (g_stream_read_upload_streams[i]) {
            (void)cudaStreamDestroy(g_stream_read_upload_streams[i]);
            g_stream_read_upload_streams[i] = NULL;
        }
    }
}

static int cuda_stream_read_upload_streams_ensure(void) {
    const uint32_t workers = cuda_stream_read_worker_count();
    for (uint32_t i = 0; i < workers; i++) {
        if (g_stream_read_upload_streams[i]) continue;
        cudaError_t err = cudaStreamCreateWithFlags(
                &g_stream_read_upload_streams[i],
                cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming read upload stream creation failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            cuda_stream_read_upload_streams_destroy();
            return 0;
        }
    }
    return 1;
}

static int cuda_stream_read_pool_ensure(void) {
    if (g_stream_read_pool_started) return 1;
    pthread_mutex_lock(&g_stream_read_mutex);
    if (g_stream_read_pool_started) {
        pthread_mutex_unlock(&g_stream_read_mutex);
        return 1;
    }
    g_stream_read_pool_stop = 0;
    g_stream_read_active_jobs = NULL;
    g_stream_read_active_count = 0;
    g_stream_read_active_next = 0;
    g_stream_read_active_done = 0;
    g_stream_read_active_ok = 1;
    g_stream_read_active_owner_set = 0;
    g_stream_read_pool_workers = cuda_stream_read_worker_count();
    (void)cuda_stream_read_profile_enabled();
    if (!cuda_stream_read_upload_streams_ensure()) {
        pthread_mutex_unlock(&g_stream_read_mutex);
        return 0;
    }
    for (uint32_t i = 0; i < g_stream_read_pool_workers; i++) {
        g_stream_read_thread_ids[i] = i;
        const int rc = pthread_create(&g_stream_read_threads[i],
                                      NULL,
                                      cuda_stream_read_worker,
                                      &g_stream_read_thread_ids[i]);
        if (rc != 0) {
            g_stream_read_pool_stop = 1;
            pthread_cond_broadcast(&g_stream_read_work_cond);
            pthread_mutex_unlock(&g_stream_read_mutex);
            for (uint32_t j = 0; j < i; j++) {
                (void)pthread_join(g_stream_read_threads[j], NULL);
            }
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming read worker creation failed: %s\n",
                    strerror(rc));
            cuda_stream_read_upload_streams_destroy();
            return 0;
        }
    }
    g_stream_read_pool_started = 1;
    pthread_mutex_unlock(&g_stream_read_mutex);
    return 1;
}

static void cuda_stream_read_pool_shutdown(void) {
    if (!g_stream_read_pool_started) return;
    pthread_mutex_lock(&g_stream_read_mutex);
    g_stream_read_pool_stop = 1;
    pthread_cond_broadcast(&g_stream_read_work_cond);
    pthread_mutex_unlock(&g_stream_read_mutex);
    for (uint32_t i = 0; i < g_stream_read_pool_workers; i++) {
        (void)pthread_join(g_stream_read_threads[i], NULL);
    }
    pthread_mutex_lock(&g_stream_read_mutex);
    g_stream_read_pool_started = 0;
    g_stream_read_pool_workers = 0;
    g_stream_read_pool_stop = 0;
    g_stream_read_active_jobs = NULL;
    g_stream_read_active_count = 0;
    g_stream_read_active_next = 0;
    g_stream_read_active_done = 0;
    g_stream_read_active_ok = 1;
    g_stream_read_active_owner_set = 0;
    pthread_mutex_unlock(&g_stream_read_mutex);
}

static int cuda_stream_read_jobs_prepare(cuda_stream_read_job *jobs, uint32_t count) {
    if (!jobs || count == 0) return 1;
    if (count > DS4_ROCM_STREAM_READ_MAX_JOBS) return 0;

    uint64_t max_bytes = 0;
    for (uint32_t i = 0; i < count; i++) {
        jobs[i].ok = 0;
        jobs[i].uploaded = 0;
        jobs[i].errnum = 0;
        jobs[i].direct = 0;
        jobs[i].host_raw = NULL;
        jobs[i].host_buf = NULL;
        if (jobs[i].bytes > max_bytes) max_bytes = jobs[i].bytes;
    }
    /* Slack so direct reads can align their offset and length. */
    if (g_model_direct_align > 1u &&
        max_bytes <= UINT64_MAX - 2u * g_model_direct_align) {
        max_bytes += 2u * g_model_direct_align;
    }

    const uint32_t workers = g_stream_read_pool_started ?
        g_stream_read_pool_workers : cuda_stream_read_worker_count();
    for (uint32_t i = 0; i < workers; i++) {
        if (g_stream_read_stage_bytes[i] < max_bytes) {
            if (g_stream_read_stage_raw[i]) {
                (void)cudaFreeHost(g_stream_read_stage_raw[i]);
                g_stream_read_stage_raw[i] = NULL;
                g_stream_read_stage_bytes[i] = 0;
            }
            cudaError_t err = cudaMallocHost(&g_stream_read_stage_raw[i],
                                             (size_t)max_bytes);
            if (err != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX "streaming read pinned allocation failed "
                        "(%.2f MiB): %s\n",
                        (double)max_bytes / 1048576.0,
                        cudaGetErrorString(err));
                (void)cudaGetLastError();
                return 0;
            }
            g_stream_read_stage_bytes[i] = max_bytes;
        }
    }
    return 1;
}

static int cuda_stream_read_jobs_start(cuda_stream_read_job *jobs, uint32_t count) {
    if (!jobs || count == 0) return 1;
    if (!cuda_stream_read_pool_ensure()) return 0;
    const pthread_t self = pthread_self();
    pthread_mutex_lock(&g_stream_read_mutex);
    while (g_stream_read_active_jobs != NULL) {
        if (g_stream_read_active_owner_set &&
            pthread_equal(g_stream_read_active_owner, self)) {
            pthread_mutex_unlock(&g_stream_read_mutex);
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming read pool already has active work for this thread\n");
            return 0;
        }
        pthread_cond_wait(&g_stream_read_done_cond, &g_stream_read_mutex);
    }
    if (!cuda_stream_read_jobs_prepare(jobs, count)) {
        pthread_mutex_unlock(&g_stream_read_mutex);
        return 0;
    }
    cuda_stream_read_profile_note_jobs(jobs, count);
    g_stream_read_active_jobs = jobs;
    g_stream_read_active_count = count;
    g_stream_read_active_next = 0;
    g_stream_read_active_done = 0;
    g_stream_read_active_ok = 1;
    g_stream_read_active_owner = self;
    g_stream_read_active_owner_set = 1;
    pthread_cond_broadcast(&g_stream_read_work_cond);
    pthread_mutex_unlock(&g_stream_read_mutex);
    return 1;
}

static int cuda_stream_read_jobs_wait(cuda_stream_read_job *jobs, uint32_t count) {
    if (!jobs || count == 0) return 1;
    const int profile = g_stream_read_profile_enabled == 1;
    const double wait_t0 = profile ? cuda_wall_sec() : 0.0;
    pthread_mutex_lock(&g_stream_read_mutex);
    if (g_stream_read_active_jobs != jobs) {
        pthread_mutex_unlock(&g_stream_read_mutex);
        fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming read wait received inactive job set\n");
        return 0;
    }
    while (g_stream_read_active_done < g_stream_read_active_count) {
        pthread_cond_wait(&g_stream_read_done_cond, &g_stream_read_mutex);
    }
    const int pool_ok = g_stream_read_active_ok;
    g_stream_read_active_jobs = NULL;
    g_stream_read_active_count = 0;
    g_stream_read_active_next = 0;
    g_stream_read_active_done = 0;
    g_stream_read_active_ok = 1;
    g_stream_read_active_owner_set = 0;
    if (profile) {
        g_stream_read_profile_wait_calls++;
        g_stream_read_profile_wait_us +=
            cuda_stream_read_profile_us(cuda_wall_sec() - wait_t0);
    }
    pthread_cond_broadcast(&g_stream_read_done_cond);
    pthread_mutex_unlock(&g_stream_read_mutex);

    int ok = 1;
    if (!pool_ok) ok = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (!jobs[i].ok) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming read failed at offset %.2f GiB "
                    "size %.2f MiB: %s\n",
                    (double)jobs[i].offset / 1073741824.0,
                    (double)jobs[i].bytes / 1048576.0,
                    strerror(jobs[i].errnum ? jobs[i].errnum : EIO));
            ok = 0;
        }
    }
    return ok;
}

static int cuda_stream_read_jobs_parallel(cuda_stream_read_job *jobs, uint32_t count) {
    if (!jobs || count == 0) return 1;
    return cuda_stream_read_jobs_start(jobs, count) &&
           cuda_stream_read_jobs_wait(jobs, count);
}

static void cuda_stream_read_jobs_free(cuda_stream_read_job *jobs, uint32_t count) {
    if (!jobs) return;
    for (uint32_t i = 0; i < count; i++) {
        jobs[i].host_raw = NULL;
        jobs[i].host_buf = NULL;
        jobs[i].uploaded = 0;
        jobs[i].direct = 0;
    }
}

static int cuda_stream_selected_upload_read_jobs(
        cuda_stream_read_job *jobs,
        uint32_t count);

static int cuda_stream_batch_selected_pending_matches(
        const void *model_map,
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint32_t n_tokens,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    return g_stream_batch_selected_pending.active &&
           g_stream_batch_selected_pending.model_map == model_map &&
           g_stream_batch_selected_pending.layer == layer &&
           g_stream_batch_selected_pending.n_total_expert == n_total_expert &&
           g_stream_batch_selected_pending.n_selected == n_selected &&
           g_stream_batch_selected_pending.n_tokens == n_tokens &&
           g_stream_batch_selected_pending.gate_offset == gate_offset &&
           g_stream_batch_selected_pending.up_offset == up_offset &&
           g_stream_batch_selected_pending.down_offset == down_offset &&
           g_stream_batch_selected_pending.gate_expert_bytes == gate_expert_bytes &&
           g_stream_batch_selected_pending.down_expert_bytes == down_expert_bytes;
}

static int cuda_stream_batch_selected_apply_split(
        const void *model_map,
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint32_t n_tokens,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const ds4_gpu_tensor **selected_exec,
        const char ***resident_gate_ptrs,
        const char ***resident_up_ptrs,
        const char ***missing_gate_ptrs,
        const char ***missing_up_ptrs,
        const char ***down_ptrs,
        const uint8_t **pair_missing,
        uint32_t *resident_count,
        uint32_t *missing_count,
        uint32_t *unique_out) {
    if (!selected_exec || !resident_gate_ptrs || !resident_up_ptrs ||
        !missing_gate_ptrs || !missing_up_ptrs || !down_ptrs ||
        !pair_missing ||
        !resident_count || !missing_count || !unique_out ||
        !cuda_stream_batch_selected_pending_matches(model_map,
                                                    layer,
                                                    n_total_expert,
                                                    n_selected,
                                                    n_tokens,
                                                    gate_offset,
                                                    up_offset,
                                                    down_offset,
                                                    gate_expert_bytes,
                                                    down_expert_bytes) ||
        !g_stream_batch_selected_cache.selected_ids ||
        !g_stream_batch_selected_cache.resident_gate_ptrs ||
        !g_stream_batch_selected_cache.resident_up_ptrs ||
        !g_stream_batch_selected_cache.missing_gate_ptrs ||
        !g_stream_batch_selected_cache.missing_up_ptrs ||
        !g_stream_batch_selected_cache.down_ptrs ||
        !g_stream_batch_selected_cache.pair_missing) {
        return 0;
    }
    *selected_exec = &g_stream_batch_selected_cache.selected_tensor;
    *resident_gate_ptrs = g_stream_batch_selected_cache.resident_gate_ptrs;
    *resident_up_ptrs = g_stream_batch_selected_cache.resident_up_ptrs;
    *missing_gate_ptrs = g_stream_batch_selected_cache.missing_gate_ptrs;
    *missing_up_ptrs = g_stream_batch_selected_cache.missing_up_ptrs;
    *down_ptrs = g_stream_batch_selected_cache.down_ptrs;
    *pair_missing = g_stream_batch_selected_cache.pair_missing;
    *resident_count = g_stream_batch_selected_pending.resident_count;
    *missing_count = g_stream_batch_selected_pending.missing_count;
    *unique_out = g_stream_batch_selected_pending.n_unique;
    return 1;
}

static int cuda_stream_batch_selected_finish_pending_missing(void) {
    if (!g_stream_batch_selected_pending.active) return 1;
    const uint32_t read_job_count =
        g_stream_batch_selected_pending.read_job_count;
    if (!cuda_stream_read_jobs_wait(g_stream_batch_selected_pending.read_jobs,
                                    read_job_count) ||
        !cuda_stream_selected_upload_read_jobs(
                g_stream_batch_selected_pending.read_jobs,
                read_job_count)) {
        cuda_stream_read_jobs_free(g_stream_batch_selected_pending.read_jobs,
                                   read_job_count);
        memset(&g_stream_batch_selected_pending, 0,
               sizeof(g_stream_batch_selected_pending));
        cuda_stream_resident_cache_release();
        return 0;
    }
    cuda_stream_read_jobs_free(g_stream_batch_selected_pending.read_jobs,
                               read_job_count);
    g_stream_batch_selected_cache.loaded = 0;
    memset(&g_stream_batch_selected_pending, 0,
           sizeof(g_stream_batch_selected_pending));
    return 1;
}

static void cuda_stream_batch_selected_abort_pending(void) {
    if (!g_stream_batch_selected_pending.active) return;
    const uint32_t read_job_count =
        g_stream_batch_selected_pending.read_job_count;
    (void)cuda_stream_read_jobs_wait(g_stream_batch_selected_pending.read_jobs,
                                     read_job_count);
    cuda_stream_read_jobs_free(g_stream_batch_selected_pending.read_jobs,
                               read_job_count);
    memset(&g_stream_batch_selected_pending, 0,
           sizeof(g_stream_batch_selected_pending));
}

static void cuda_stream_selected_abort_pending(void) {
    if (!g_stream_selected_pending.active) return;
    const uint32_t read_job_count = g_stream_selected_pending.read_job_count;
    if (read_job_count != 0) {
        (void)cuda_stream_read_jobs_wait(g_stream_selected_pending.read_jobs,
                                         read_job_count);
        cuda_stream_read_jobs_free(g_stream_selected_pending.read_jobs,
                                   read_job_count);
    }
    memset(&g_stream_selected_pending, 0, sizeof(g_stream_selected_pending));
}

static int cuda_stream_selected_upload_read_jobs(
        cuda_stream_read_job *jobs,
        uint32_t count) {
    if (!jobs || count == 0) return 1;
    int need_upload = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (!jobs[i].uploaded) {
            need_upload = 1;
            break;
        }
    }
    if (!need_upload) return 1;
    if (!cuda_stream_selected_ensure_stream()) return 0;
    for (uint32_t i = 0; i < count; i++) {
        if (jobs[i].uploaded) continue;
        cudaError_t err = cudaMemcpyAsync(jobs[i].dst,
                                          jobs[i].host_buf,
                                          (size_t)jobs[i].bytes,
                                          cudaMemcpyHostToDevice,
                                          g_stream_selected_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming selected cached upload failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        if (!jobs[i].direct) {
            cuda_model_drop_file_pages(jobs[i].offset, jobs[i].bytes);
        }
    }
    cudaError_t err = cudaStreamSynchronize(g_stream_selected_upload_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected upload sync failed: %s\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_flush_read_jobs(
        cuda_stream_read_job *jobs,
        uint32_t *count) {
    if (!count || *count == 0) return 1;
    if (!cuda_stream_read_jobs_parallel(jobs, *count) ||
        !cuda_stream_selected_upload_read_jobs(jobs, *count)) {
        cuda_stream_read_jobs_free(jobs, *count);
        *count = 0;
        return 0;
    }
    cuda_stream_read_jobs_free(jobs, *count);
    *count = 0;
    return 1;
}

static int cuda_stream_layer_expert_cache_apply(
        const void *model_map,
        uint32_t layer,
        uint32_t n_total_expert,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const char **gate_w,
        const char **up_w,
        const char **down_w) {
    if (!g_ssd_streaming_mode || !gate_w || !up_w || !down_w) return 0;
    for (uint32_t i = 0; i < 2u; i++) {
        const cuda_stream_layer_expert_cache &c = g_stream_layer_expert_cache[i];
        if (c.active &&
            c.model_map == model_map &&
            c.layer == layer &&
            c.n_total_expert == n_total_expert &&
            c.gate_offset == gate_offset &&
            c.up_offset == up_offset &&
            c.down_offset == down_offset &&
            c.gate_expert_bytes == gate_expert_bytes &&
            c.down_expert_bytes == down_expert_bytes &&
            c.gate && c.up && c.down) {
            *gate_w = c.gate;
            *up_w = c.up;
            *down_w = c.down;
            return 1;
        }
    }
    return 0;
}

static int cuda_stream_layer_expert_cache_load(
        const void *model_map,
        uint64_t model_size,
        uint32_t layer,
        uint32_t n_total_expert,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (!g_ssd_streaming_mode ||
        !model_map ||
        model_size == 0 ||
        n_total_expert == 0 ||
        n_total_expert > DS4_ROCM_STREAM_READ_MAX_JOBS / 3u ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0 ||
        g_model_fd < 0 ||
        (g_model_fd_host_base != NULL && model_map != g_model_fd_host_base)) {
        return 0;
    }

    uint64_t gate_bytes = 0;
    uint64_t down_bytes = 0;
    uint64_t gate_pair_bytes = 0;
    uint64_t total_bytes = 0;
    if (!cuda_u64_mul_checked(n_total_expert, gate_expert_bytes, &gate_bytes) ||
        !cuda_u64_mul_checked(n_total_expert, down_expert_bytes, &down_bytes) ||
        !cuda_u64_mul_checked(2u, gate_bytes, &gate_pair_bytes) ||
        gate_pair_bytes > UINT64_MAX - down_bytes) {
        return 0;
    }
    total_bytes = gate_pair_bytes + down_bytes;
    if (cuda_stream_cache_stats_on()) {
        g_stream_cache_stats.layer_loads++;
        g_stream_cache_stats.layer_load_bytes += total_bytes;
    }

    if (gate_offset > model_size ||
        up_offset > model_size ||
        down_offset > model_size ||
        gate_bytes > model_size - gate_offset ||
        gate_bytes > model_size - up_offset ||
        down_bytes > model_size - down_offset) {
        return 0;
    }

    cuda_stream_layer_expert_cache &slot =
        g_stream_layer_expert_cache[layer & 1u];
    slot.active = 0;
    if (slot.capacity < total_bytes) {
        if (slot.base) {
            (void)cudaFree(slot.base);
            memset(&slot, 0, sizeof(slot));
        }
        if (cuda_stream_cache_stats_on() &&
            !g_stream_resident_experts.empty()) {
            g_stream_cache_stats.layer_resident_flushes++;
        }
        cuda_stream_resident_cache_release();
        void *base = NULL;
        cudaError_t err = cudaMalloc(&base, (size_t)total_bytes);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming full-layer expert cache allocation "
                    "failed for layer=%u (%.2f GiB): %s\n",
                    layer,
                    (double)total_bytes / 1073741824.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        slot.base = (char *)base;
        slot.capacity = total_bytes;
    }

    slot.bytes = total_bytes;
    slot.gate = slot.base;
    slot.up = slot.base + gate_bytes;
    slot.down = slot.base + gate_pair_bytes;

    const uint64_t read_chunk = 32ull * 1048576ull;
    const uint64_t gate_chunks =
        (gate_bytes + read_chunk - 1u) / read_chunk;
    const uint64_t down_chunks =
        (down_bytes + read_chunk - 1u) / read_chunk;
    const uint64_t read_job_count64 = gate_chunks * 2u + down_chunks;
    if (read_job_count64 == 0 ||
        read_job_count64 > DS4_ROCM_STREAM_READ_MAX_JOBS ||
        read_job_count64 > UINT32_MAX) {
        return 0;
    }
    const uint32_t read_job_count = (uint32_t)read_job_count64;
    cuda_stream_read_job *jobs =
        (cuda_stream_read_job *)calloc((size_t)read_job_count, sizeof(jobs[0]));
    if (!jobs) return 0;

    int ok = 1;
    uint32_t j = 0;
    for (uint64_t off = 0; off < gate_bytes; off += read_chunk) {
        const uint64_t n = gate_bytes - off < read_chunk ? gate_bytes - off : read_chunk;
        jobs[j++] = {slot.gate + off, gate_offset + off, n, NULL, NULL, 0, 0};
    }
    for (uint64_t off = 0; off < gate_bytes; off += read_chunk) {
        const uint64_t n = gate_bytes - off < read_chunk ? gate_bytes - off : read_chunk;
        jobs[j++] = {slot.up + off, up_offset + off, n, NULL, NULL, 0, 0};
    }
    for (uint64_t off = 0; off < down_bytes; off += read_chunk) {
        const uint64_t n = down_bytes - off < read_chunk ? down_bytes - off : read_chunk;
        jobs[j++] = {slot.down + off, down_offset + off, n, NULL, NULL, 0, 0};
    }
    if (j != read_job_count ||
        !cuda_stream_read_jobs_parallel(jobs, read_job_count)) {
        ok = 0;
    }
    cuda_stream_read_jobs_free(jobs, read_job_count);
    free(jobs);
    if (!ok) return 0;

    slot.active = 1;
    slot.model_map = model_map;
    slot.layer = layer;
    slot.n_total_expert = n_total_expert;
    slot.gate_offset = gate_offset;
    slot.up_offset = up_offset;
    slot.down_offset = down_offset;
    slot.gate_expert_bytes = gate_expert_bytes;
    slot.down_expert_bytes = down_expert_bytes;
    return 1;
}

static int cuda_stream_resident_seed_experts(
        const void *model_map,
        uint64_t model_size,
        uint32_t layer,
        const int32_t *expert_ids,
        const uint32_t *expert_priorities,
        uint32_t n_experts,
        uint32_t n_total_expert,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (!g_ssd_streaming_mode) return 1;
    if (!model_map || !expert_ids || n_experts == 0 ||
        n_total_expert == 0 ||
        n_total_expert > DS4_ROCM_MAX_N_EXPERT ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0) {
        return 0;
    }
    if (g_stream_expert_cache_budget == 0) return 1;

    uint64_t gate_bytes = 0;
    uint64_t down_bytes = 0;
    if (!cuda_u64_mul_checked(n_total_expert, gate_expert_bytes, &gate_bytes) ||
        !cuda_u64_mul_checked(n_total_expert, down_expert_bytes, &down_bytes) ||
        gate_offset > model_size ||
        up_offset > model_size ||
        down_offset > model_size ||
        gate_bytes > model_size - gate_offset ||
        gate_bytes > model_size - up_offset ||
        down_bytes > model_size - down_offset) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming hotlist seed expert range outside model map\n");
        return 0;
    }

    uint32_t seed_cap = n_experts < g_stream_expert_cache_budget ?
        n_experts : g_stream_expert_cache_budget;
    if (seed_cap > DS4_ROCM_MAX_N_EXPERT) seed_cap = DS4_ROCM_MAX_N_EXPERT;
    if (seed_cap == 0) return 1;

    bool seen[DS4_ROCM_MAX_N_EXPERT] = {0};
    uint32_t best_index[DS4_ROCM_MAX_N_EXPERT];
    uint32_t best_priority[DS4_ROCM_MAX_N_EXPERT];
    for (uint32_t i = 0; i < n_experts; i++) {
        const int32_t expert_i = expert_ids[i];
        if (expert_i < 0 || (uint32_t)expert_i >= n_total_expert) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming hotlist seed expert id %d outside 0..%u "
                    "(layer=%u)\n",
                    expert_i,
                    n_total_expert,
                    layer);
            return 0;
        }
        const uint32_t expert = (uint32_t)expert_i;
        const uint32_t priority =
            expert_priorities ? expert_priorities[i] : (n_experts - i);
        if (!seen[expert] || priority > best_priority[expert]) {
            seen[expert] = true;
            best_index[expert] = i;
            best_priority[expert] = priority;
        }
    }

    uint32_t chosen_indices[DS4_ROCM_MAX_N_EXPERT];
    uint32_t chosen_priorities[DS4_ROCM_MAX_N_EXPERT];
    uint32_t chosen_count = 0;
    for (uint32_t expert = 0; expert < n_total_expert; expert++) {
        if (!seen[expert]) continue;
        const uint32_t priority = best_priority[expert];
        uint32_t pos = 0;
        while (pos < chosen_count && priority <= chosen_priorities[pos]) {
            pos++;
        }
        if (chosen_count < seed_cap) {
            for (uint32_t j = chosen_count; j > pos; j--) {
                chosen_indices[j] = chosen_indices[j - 1u];
                chosen_priorities[j] = chosen_priorities[j - 1u];
            }
            chosen_indices[pos] = best_index[expert];
            chosen_priorities[pos] = priority;
            chosen_count++;
        } else if (pos < chosen_count) {
            for (uint32_t j = chosen_count - 1u; j > pos; j--) {
                chosen_indices[j] = chosen_indices[j - 1u];
                chosen_priorities[j] = chosen_priorities[j - 1u];
            }
            chosen_indices[pos] = best_index[expert];
            chosen_priorities[pos] = priority;
        }
    }
    if (chosen_count == 0) return 1;

    int32_t protected_ids[DS4_ROCM_MAX_N_EXPERT];
    for (uint32_t i = 0; i < chosen_count; i++) {
        protected_ids[i] = expert_ids[chosen_indices[i]];
    }
    if (cuda_stream_cache_stats_on()) {
        g_stream_cache_stats.seed_calls++;
        g_stream_cache_stats.seed_unique += chosen_count;
    }

    const int use_fd =
        g_model_fd >= 0 &&
        (g_model_fd_host_base == NULL || model_map == g_model_fd_host_base);
    if (!use_fd && !cuda_stream_selected_ensure_stream()) return 1;

    cuda_stream_read_job read_jobs[DS4_ROCM_STREAM_READ_MAX_JOBS];
    memset(read_jobs, 0, sizeof(read_jobs));
    uint32_t read_job_count = 0;
    int ok = 1;
    uint32_t loaded = 0;

    for (uint32_t ri = 0; ok && ri < chosen_count; ri++) {
        const uint32_t chosen_i = chosen_indices[chosen_count - 1u - ri];
        const int32_t expert_i = expert_ids[chosen_i];
        int idx = cuda_stream_resident_find(model_map,
                                            layer,
                                            expert_i,
                                            gate_offset,
                                            up_offset,
                                            down_offset,
                                            gate_expert_bytes,
                                            down_expert_bytes);
        if (idx >= 0) {
            g_stream_resident_experts[(size_t)idx].last_used =
                ++g_stream_resident_clock;
            loaded++;
            continue;
        }

        idx = cuda_stream_resident_alloc(model_map,
                                         layer,
                                         expert_i,
                                         protected_ids,
                                         chosen_count,
                                         gate_offset,
                                         up_offset,
                                         down_offset,
                                         gate_expert_bytes,
                                         down_expert_bytes);
        if (idx < 0) {
            ok = 0;
            break;
        }

        const uint64_t expert = (uint64_t)(uint32_t)expert_i;
        uint64_t gate_rel = 0;
        uint64_t down_rel = 0;
        if (!cuda_u64_mul_checked(expert, gate_expert_bytes, &gate_rel) ||
            !cuda_u64_mul_checked(expert, down_expert_bytes, &down_rel)) {
            ok = 0;
            break;
        }

        cuda_stream_resident_expert &entry =
            g_stream_resident_experts[(size_t)idx];
        if (use_fd) {
            if (read_job_count + 3u > DS4_ROCM_STREAM_READ_MAX_JOBS) {
                ok = 0;
                break;
            }
            read_jobs[read_job_count++] =
                {entry.gate, gate_offset + gate_rel, gate_expert_bytes,
                 NULL, NULL, 0, 0};
            read_jobs[read_job_count++] =
                {entry.up, up_offset + gate_rel, gate_expert_bytes,
                 NULL, NULL, 0, 0};
            read_jobs[read_job_count++] =
                {entry.down, down_offset + down_rel, down_expert_bytes,
                 NULL, NULL, 0, 0};
        } else {
            cudaError_t err = cudaMemcpyAsync(entry.gate,
                                              (const char *)model_map + gate_offset + gate_rel,
                                              (size_t)gate_expert_bytes,
                                              cudaMemcpyHostToDevice,
                                              g_stream_selected_upload_stream);
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(entry.up,
                                      (const char *)model_map + up_offset + gate_rel,
                                      (size_t)gate_expert_bytes,
                                      cudaMemcpyHostToDevice,
                                      g_stream_selected_upload_stream);
            }
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(entry.down,
                                      (const char *)model_map + down_offset + down_rel,
                                      (size_t)down_expert_bytes,
                                      cudaMemcpyHostToDevice,
                                      g_stream_selected_upload_stream);
            }
            if (err != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX "streaming hotlist seed upload failed: %s\n",
                        cudaGetErrorString(err));
                (void)cudaGetLastError();
                ok = 0;
                break;
            }
        }
        loaded++;
    }

    if (ok && use_fd && read_job_count != 0) {
        ok = cuda_stream_read_jobs_parallel(read_jobs, read_job_count) &&
             cuda_stream_selected_upload_read_jobs(read_jobs, read_job_count);
        cuda_stream_read_jobs_free(read_jobs, read_job_count);
    } else if (ok && !use_fd) {
        cudaError_t err = cudaStreamSynchronize(g_stream_selected_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming hotlist seed upload sync failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            ok = 0;
        }
    }

    if (!ok) {
        cuda_stream_read_jobs_free(read_jobs, read_job_count);
        cuda_stream_resident_cache_release();
        if (getenv("DS4_ROCM_STREAMING_EXPERT_CACHE_VERBOSE") != NULL) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming hotlist seed skipped after partial load "
                    "(layer=%u requested=%u loaded=%u)\n",
                    layer,
                    n_experts,
                    loaded);
        }
        return 1;
    }

    if (getenv("DS4_ROCM_STREAMING_EXPERT_CACHE_VERBOSE") != NULL) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming hotlist seeded layer=%u requested=%u cached=%u budget=%u\n",
                layer,
                n_experts,
                chosen_count,
                g_stream_expert_cache_budget);
    }
    return 1;
}

static void cuda_stream_selected_cache_header(
        const void *model_map,
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected,
        const int32_t *selected_ids,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    g_stream_selected_cache.model_map = model_map;
    g_stream_selected_cache.layer = layer;
    g_stream_selected_cache.n_total_expert = n_total_expert;
    g_stream_selected_cache.n_selected = n_selected;
    g_stream_selected_cache.gate_expert_bytes = gate_expert_bytes;
    g_stream_selected_cache.down_expert_bytes = down_expert_bytes;
    for (uint32_t i = 0; i < n_selected; i++) {
        g_stream_selected_cache.selected_ids[i] = selected_ids[i];
    }
}

static int cuda_stream_selected_compact_mask(
        const void *model_map,
        uint32_t layer,
        const int32_t *selected_ids,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        uint32_t mask) {
    (void)n_total_expert;
    if (mask == 0) return 1;
    if (!selected_ids || !cuda_stream_selected_ensure_stream()) return 0;
    cudaError_t err = cudaSuccess;
    for (uint32_t i = 0; i < n_selected; i++) {
        if ((mask & (1u << i)) == 0) continue;
        int idx = cuda_stream_resident_find(model_map,
                                            layer,
                                            selected_ids[i],
                                            gate_offset,
                                            up_offset,
                                            down_offset,
                                            gate_expert_bytes,
                                            down_expert_bytes);
        if (idx < 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming selected resident expert missing during compact\n");
            return 0;
        }
        cuda_stream_resident_expert &entry =
            g_stream_resident_experts[(size_t)idx];
        entry.last_used = ++g_stream_resident_clock;
        err = cudaMemcpyAsync(g_stream_selected_cache.gate +
                                  (uint64_t)i * gate_expert_bytes,
                              entry.gate,
                              (size_t)gate_expert_bytes,
                              cudaMemcpyDeviceToDevice,
                              g_stream_selected_upload_stream);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_selected_cache.up +
                                      (uint64_t)i * gate_expert_bytes,
                                  entry.up,
                                  (size_t)gate_expert_bytes,
                                  cudaMemcpyDeviceToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_selected_cache.down +
                                      (uint64_t)i * down_expert_bytes,
                                  entry.down,
                                  (size_t)down_expert_bytes,
                                  cudaMemcpyDeviceToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming selected compact copy failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
    }
    if (!cuda_stream_selected_upload_record_ready()) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming selected compact event record failed\n");
        return 0;
    }
    return 1;
}

static int cuda_stream_selected_prepare_ptrs(
        const void *model_map,
        uint32_t layer,
        const int32_t *selected_ids,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (!selected_ids ||
        n_selected == 0 ||
        n_selected > DS4_ROCM_N_EXPERT_USED ||
        !g_stream_selected_cache.gate_ptrs ||
        !g_stream_selected_cache.up_ptrs ||
        !g_stream_selected_cache.down_ptrs ||
        !cuda_stream_selected_ensure_stream()) {
        return 0;
    }
    const char *gate_ptrs[DS4_ROCM_N_EXPERT_USED] = {0};
    const char *up_ptrs[DS4_ROCM_N_EXPERT_USED] = {0};
    const char *down_ptrs[DS4_ROCM_N_EXPERT_USED] = {0};
    for (uint32_t i = 0; i < n_selected; i++) {
        int idx = cuda_stream_resident_find(model_map,
                                            layer,
                                            selected_ids[i],
                                            gate_offset,
                                            up_offset,
                                            down_offset,
                                            gate_expert_bytes,
                                            down_expert_bytes);
        if (idx < 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming selected pointer expert missing\n");
            return 0;
        }
        cuda_stream_resident_expert &entry =
            g_stream_resident_experts[(size_t)idx];
        entry.last_used = ++g_stream_resident_clock;
        gate_ptrs[i] = entry.gate;
        up_ptrs[i] = entry.up;
        down_ptrs[i] = entry.down;
    }
    if (!g_stream_selected_cache.gate_ptrs_stage ||
        !g_stream_selected_cache.up_ptrs_stage ||
        !g_stream_selected_cache.down_ptrs_stage) {
        return 0;
    }
    const size_t ptr_bytes = n_selected * sizeof(gate_ptrs[0]);
    memcpy((void *)g_stream_selected_cache.gate_ptrs_stage,
           gate_ptrs,
           ptr_bytes);
    memcpy((void *)g_stream_selected_cache.up_ptrs_stage,
           up_ptrs,
           ptr_bytes);
    memcpy((void *)g_stream_selected_cache.down_ptrs_stage,
           down_ptrs,
           ptr_bytes);
    cudaError_t err = cudaMemcpyAsync(g_stream_selected_cache.gate_ptrs,
                                      g_stream_selected_cache.gate_ptrs_stage,
                                      ptr_bytes,
                                      cudaMemcpyHostToDevice,
                                      g_stream_selected_upload_stream);
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(g_stream_selected_cache.up_ptrs,
                              g_stream_selected_cache.up_ptrs_stage,
                              ptr_bytes,
                              cudaMemcpyHostToDevice,
                              g_stream_selected_upload_stream);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(g_stream_selected_cache.down_ptrs,
                              g_stream_selected_cache.down_ptrs_stage,
                              ptr_bytes,
                              cudaMemcpyHostToDevice,
                              g_stream_selected_upload_stream);
    }
    int upload_record_ok = 1;
    if (err == cudaSuccess) {
        upload_record_ok = cuda_stream_selected_upload_record_ready();
    }
    if (err != cudaSuccess || !upload_record_ok) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming selected pointer upload failed%s%s\n",
                err != cudaSuccess ? ": " : "",
                err != cudaSuccess ? cudaGetErrorString(err) : "");
        if (err != cudaSuccess) (void)cudaGetLastError();
        return 0;
    }
    return 1;
}

static int cuda_stream_batch_selected_prepare_from_host(
        const void *model_map,
        uint64_t model_size,
        uint32_t layer,
        const int32_t *ids,
        uint32_t n_tokens,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const ds4_gpu_tensor **selected_exec,
        const char ***gate_ptrs,
        const char ***up_ptrs,
        const char ***down_ptrs,
        uint32_t *unique_out,
        int begin_pending) {
    if (!g_ssd_streaming_mode ||
        !model_map ||
        !ids ||
        !selected_exec ||
        !gate_ptrs ||
        !up_ptrs ||
        !down_ptrs ||
        !unique_out ||
        n_tokens <= 1 ||
        n_total_expert == 0 ||
        n_total_expert > DS4_ROCM_MAX_N_EXPERT ||
        n_selected == 0 ||
        n_selected > DS4_ROCM_N_EXPERT_USED ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0) {
        return 0;
    }
    if (g_stream_batch_selected_pending.active) {
        cuda_stream_batch_selected_abort_pending();
    }
    if (g_stream_selected_pending.active) {
        cuda_stream_selected_abort_pending();
    }
    g_stream_batch_selected_cache.loaded = 0;

    uint64_t n_ids64 = 0;
    if (!cuda_u64_mul_checked(n_tokens, n_selected, &n_ids64) ||
        n_ids64 > SIZE_MAX / sizeof(int32_t)) {
        return 0;
    }
    int32_t *compact_ids = (int32_t *)malloc((size_t)n_ids64 * sizeof(compact_ids[0]));
    if (!compact_ids) {
        free(compact_ids);
        return 0;
    }
    uint8_t *pair_missing = (uint8_t *)malloc((size_t)n_ids64);
    if (!pair_missing) {
        free(compact_ids);
        return 0;
    }

    int ok = 1;
    int32_t map[DS4_ROCM_MAX_N_EXPERT];
    int32_t unique_ids[DS4_ROCM_MAX_N_EXPERT];
    uint8_t unique_missing[DS4_ROCM_MAX_N_EXPERT] = {0};
    for (uint32_t i = 0; i < DS4_ROCM_MAX_N_EXPERT; i++) map[i] = -1;
    uint32_t unique_count = 0;
    if (ok) {
        for (uint64_t i = 0; i < n_ids64; i++) {
            const int32_t expert = ids[i];
            if (expert < 0 || (uint32_t)expert >= n_total_expert) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX "streaming batch selected expert id %d outside 0..%u "
                        "(layer=%u)\n",
                        expert,
                        n_total_expert,
                        layer);
                ok = 0;
                break;
            }
            int32_t slot = map[(uint32_t)expert];
            if (slot < 0) {
                if (unique_count >= DS4_ROCM_MAX_N_EXPERT) {
                    ok = 0;
                    break;
                }
                slot = (int32_t)unique_count;
                map[(uint32_t)expert] = slot;
                unique_ids[unique_count++] = expert;
            }
            compact_ids[i] = slot;
        }
    }
    if (ok && unique_count == 0) ok = 0;
    if (ok && !cuda_stream_batch_selected_ensure_buffers(n_ids64, unique_count)) {
        ok = 0;
    }
    if (ok && !cuda_stream_selected_ensure_stream()) ok = 0;
    const int stats_on = cuda_stream_cache_stats_on();
    const int layer_stats_on =
        cuda_stream_cache_layer_stats_on() &&
        layer < DS4_ROCM_STREAM_CACHE_LAYER_STATS_MAX;
    if (ok && stats_on) {
        g_stream_cache_stats.batch_calls++;
        g_stream_cache_stats.batch_unique += unique_count;
    }
    if (ok && layer_stats_on) {
        cuda_stream_cache_layer_stats *ls = &g_stream_cache_layer_stats[layer];
        ls->batch_calls++;
        ls->batch_unique += unique_count;
    }

    cuda_stream_read_job read_jobs[DS4_ROCM_STREAM_READ_MAX_JOBS];
    memset(read_jobs, 0, sizeof(read_jobs));
    uint32_t read_job_count = 0;
    const int use_fd =
        g_model_fd >= 0 &&
        (g_model_fd_host_base == NULL || model_map == g_model_fd_host_base);

    const char *gate_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *up_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *down_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *resident_gate_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *resident_up_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *missing_gate_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *missing_up_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    uint32_t resident_count = 0;
    uint32_t missing_count = 0;

    for (uint32_t u = 0; ok && u < unique_count; u++) {
        const int32_t expert_i = unique_ids[u];
        const uint64_t expert = (uint64_t)(uint32_t)expert_i;
        uint64_t gate_rel = 0;
        uint64_t down_rel = 0;
        if (!cuda_u64_mul_checked(expert, gate_expert_bytes, &gate_rel) ||
            !cuda_u64_mul_checked(expert, down_expert_bytes, &down_rel) ||
            gate_rel > model_size ||
            down_rel > model_size ||
            gate_offset > model_size ||
            up_offset > model_size ||
            down_offset > model_size ||
            gate_rel > model_size - gate_offset ||
            gate_rel > model_size - up_offset ||
            down_rel > model_size - down_offset ||
            gate_expert_bytes > model_size - gate_offset - gate_rel ||
            gate_expert_bytes > model_size - up_offset - gate_rel ||
            down_expert_bytes > model_size - down_offset - down_rel) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming batch selected expert offset overflow\n");
            ok = 0;
            break;
        }

        int idx = cuda_stream_resident_find(model_map,
                                            layer,
                                            expert_i,
                                            gate_offset,
                                            up_offset,
                                            down_offset,
                                            gate_expert_bytes,
                                            down_expert_bytes);
        const int was_resident = idx >= 0;
        if (stats_on) {
            if (was_resident) {
                g_stream_cache_stats.batch_hits++;
            } else {
                g_stream_cache_stats.batch_misses++;
            }
        }
        if (layer_stats_on) {
            cuda_stream_cache_layer_stats *ls = &g_stream_cache_layer_stats[layer];
            if (was_resident) {
                ls->batch_hits++;
            } else {
                ls->batch_misses++;
            }
        }
        if (idx < 0) {
            idx = cuda_stream_resident_alloc(model_map,
                                             layer,
                                             expert_i,
                                             unique_ids,
                                             unique_count,
                                             gate_offset,
                                             up_offset,
                                             down_offset,
                                             gate_expert_bytes,
                                             down_expert_bytes);
            if (idx < 0) {
                ok = 0;
                break;
            }
            cuda_stream_resident_expert &entry =
                g_stream_resident_experts[(size_t)idx];
            if (use_fd) {
                if (read_job_count + 3u > DS4_ROCM_STREAM_READ_MAX_JOBS) {
                    if (!cuda_stream_flush_read_jobs(read_jobs, &read_job_count)) {
                        ok = 0;
                        break;
                    }
                }
                read_jobs[read_job_count++] =
                    {entry.gate, gate_offset + gate_rel, gate_expert_bytes,
                     NULL, NULL, 0, 0};
                read_jobs[read_job_count++] =
                    {entry.up, up_offset + gate_rel, gate_expert_bytes,
                     NULL, NULL, 0, 0};
                read_jobs[read_job_count++] =
                    {entry.down, down_offset + down_rel, down_expert_bytes,
                     NULL, NULL, 0, 0};
            } else {
                cudaError_t err = cudaMemcpyAsync(entry.gate,
                                                  (const char *)model_map + gate_offset + gate_rel,
                                                  (size_t)gate_expert_bytes,
                                                  cudaMemcpyHostToDevice,
                                                  g_stream_selected_upload_stream);
                if (err == cudaSuccess) {
                    err = cudaMemcpyAsync(entry.up,
                                          (const char *)model_map + up_offset + gate_rel,
                                          (size_t)gate_expert_bytes,
                                          cudaMemcpyHostToDevice,
                                          g_stream_selected_upload_stream);
                }
                if (err == cudaSuccess) {
                    err = cudaMemcpyAsync(entry.down,
                                          (const char *)model_map + down_offset + down_rel,
                                          (size_t)down_expert_bytes,
                                          cudaMemcpyHostToDevice,
                                          g_stream_selected_upload_stream);
                }
                if (err != cudaSuccess) {
                    fprintf(stderr,
                            DS4_GPU_LOG_PREFIX "streaming batch selected cached copy failed: %s\n",
                            cudaGetErrorString(err));
                    (void)cudaGetLastError();
                    ok = 0;
                    break;
                }
            }
        }
        if (idx >= 0) {
            cuda_stream_resident_expert &entry =
                g_stream_resident_experts[(size_t)idx];
            entry.last_used = ++g_stream_resident_clock;
            gate_host[u] = entry.gate;
            up_host[u] = entry.up;
            down_host[u] = entry.down;
            if (was_resident) {
                resident_gate_host[u] = entry.gate;
                resident_up_host[u] = entry.up;
                resident_count++;
            } else {
                unique_missing[u] = 1;
                missing_gate_host[u] = entry.gate;
                missing_up_host[u] = entry.up;
                missing_count++;
            }
        }
    }

    if (ok) {
        for (uint64_t i = 0; i < n_ids64; i++) {
            const int32_t slot = compact_ids[i];
            if (slot < 0 || (uint32_t)slot >= unique_count) {
                ok = 0;
                break;
            }
            pair_missing[i] = unique_missing[(uint32_t)slot];
        }
    }

    if (ok && begin_pending) {
        memset(&g_stream_batch_selected_pending, 0,
               sizeof(g_stream_batch_selected_pending));
        g_stream_batch_selected_pending.active = 1;
        g_stream_batch_selected_pending.model_map = model_map;
        g_stream_batch_selected_pending.layer = layer;
        g_stream_batch_selected_pending.n_total_expert = n_total_expert;
        g_stream_batch_selected_pending.n_selected = n_selected;
        g_stream_batch_selected_pending.n_tokens = n_tokens;
        g_stream_batch_selected_pending.n_unique = unique_count;
        g_stream_batch_selected_pending.resident_count = resident_count;
        g_stream_batch_selected_pending.missing_count = missing_count;
        g_stream_batch_selected_pending.gate_offset = gate_offset;
        g_stream_batch_selected_pending.up_offset = up_offset;
        g_stream_batch_selected_pending.down_offset = down_offset;
        g_stream_batch_selected_pending.gate_expert_bytes = gate_expert_bytes;
        g_stream_batch_selected_pending.down_expert_bytes = down_expert_bytes;
        g_stream_batch_selected_pending.read_job_count = read_job_count;
        memcpy(g_stream_batch_selected_pending.read_jobs,
               read_jobs,
               (size_t)read_job_count * sizeof(read_jobs[0]));
        if (use_fd && read_job_count != 0 &&
            !cuda_stream_read_jobs_start(
                    g_stream_batch_selected_pending.read_jobs,
                    read_job_count)) {
            memset(&g_stream_batch_selected_pending, 0,
                   sizeof(g_stream_batch_selected_pending));
            ok = 0;
        } else if (use_fd && read_job_count != 0) {
            read_job_count = 0;
        }
    }
    if (ok && !cuda_stream_flush_read_jobs(read_jobs, &read_job_count)) {
        ok = 0;
    }
    if (ok && !use_fd) {
        cudaError_t err = cudaStreamSynchronize(g_stream_selected_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming batch selected upload sync failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            ok = 0;
        }
    }
    if (ok) {
        if (!g_stream_batch_selected_cache.selected_stage ||
            !g_stream_batch_selected_cache.pair_missing_stage ||
            !g_stream_batch_selected_cache.gate_ptrs_stage ||
            !g_stream_batch_selected_cache.up_ptrs_stage ||
            !g_stream_batch_selected_cache.down_ptrs_stage ||
            !g_stream_batch_selected_cache.resident_gate_ptrs_stage ||
            !g_stream_batch_selected_cache.resident_up_ptrs_stage ||
            !g_stream_batch_selected_cache.missing_gate_ptrs_stage ||
            !g_stream_batch_selected_cache.missing_up_ptrs_stage) {
            ok = 0;
        }
    }
    if (ok) {
        const size_t selected_bytes =
            (size_t)n_ids64 * sizeof(compact_ids[0]);
        const size_t pair_missing_bytes = (size_t)n_ids64;
        const size_t ptr_bytes = (size_t)unique_count * sizeof(gate_host[0]);
        memcpy(g_stream_batch_selected_cache.selected_stage,
               compact_ids,
               selected_bytes);
        memcpy(g_stream_batch_selected_cache.pair_missing_stage,
               pair_missing,
               pair_missing_bytes);
        memcpy((void *)g_stream_batch_selected_cache.gate_ptrs_stage,
               gate_host,
               ptr_bytes);
        memcpy((void *)g_stream_batch_selected_cache.up_ptrs_stage,
               up_host,
               ptr_bytes);
        memcpy((void *)g_stream_batch_selected_cache.down_ptrs_stage,
               down_host,
               ptr_bytes);
        memcpy((void *)g_stream_batch_selected_cache.resident_gate_ptrs_stage,
               resident_gate_host,
               ptr_bytes);
        memcpy((void *)g_stream_batch_selected_cache.resident_up_ptrs_stage,
               resident_up_host,
               ptr_bytes);
        memcpy((void *)g_stream_batch_selected_cache.missing_gate_ptrs_stage,
               missing_gate_host,
               ptr_bytes);
        memcpy((void *)g_stream_batch_selected_cache.missing_up_ptrs_stage,
               missing_up_host,
               ptr_bytes);

        cudaError_t err = cudaMemcpyAsync(g_stream_batch_selected_cache.selected_ids,
                                          g_stream_batch_selected_cache.selected_stage,
                                          selected_bytes,
                                          cudaMemcpyHostToDevice,
                                          g_stream_selected_upload_stream);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.pair_missing,
                                  g_stream_batch_selected_cache.pair_missing_stage,
                                  pair_missing_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.gate_ptrs,
                                  g_stream_batch_selected_cache.gate_ptrs_stage,
                                  ptr_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.up_ptrs,
                                  g_stream_batch_selected_cache.up_ptrs_stage,
                                  ptr_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.down_ptrs,
                                  g_stream_batch_selected_cache.down_ptrs_stage,
                                  ptr_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.resident_gate_ptrs,
                                  g_stream_batch_selected_cache.resident_gate_ptrs_stage,
                                  ptr_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.resident_up_ptrs,
                                  g_stream_batch_selected_cache.resident_up_ptrs_stage,
                                  ptr_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.missing_gate_ptrs,
                                  g_stream_batch_selected_cache.missing_gate_ptrs_stage,
                                  ptr_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.missing_up_ptrs,
                                  g_stream_batch_selected_cache.missing_up_ptrs_stage,
                                  ptr_bytes,
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        int upload_record_ok = 1;
        if (err == cudaSuccess) {
            upload_record_ok =
                cuda_stream_batch_selected_upload_record_ready();
        }
        if (err != cudaSuccess || !upload_record_ok) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming batch selected table upload failed%s%s\n",
                    err != cudaSuccess ? ": " : "",
                    err != cudaSuccess ? cudaGetErrorString(err) : "");
            if (err != cudaSuccess) (void)cudaGetLastError();
            if (g_stream_batch_selected_pending.active) {
                cuda_stream_batch_selected_abort_pending();
            }
            ok = 0;
        }
    }

    if (ok) {
        g_stream_batch_selected_cache.loaded = 0;
        g_stream_batch_selected_cache.model_map = model_map;
        g_stream_batch_selected_cache.layer = layer;
        g_stream_batch_selected_cache.n_total_expert = n_total_expert;
        g_stream_batch_selected_cache.n_selected = n_selected;
        g_stream_batch_selected_cache.n_tokens = n_tokens;
        g_stream_batch_selected_cache.n_unique = unique_count;
        g_stream_batch_selected_cache.gate_offset = gate_offset;
        g_stream_batch_selected_cache.up_offset = up_offset;
        g_stream_batch_selected_cache.down_offset = down_offset;
        g_stream_batch_selected_cache.gate_expert_bytes = gate_expert_bytes;
        g_stream_batch_selected_cache.down_expert_bytes = down_expert_bytes;
        *selected_exec = &g_stream_batch_selected_cache.selected_tensor;
        *gate_ptrs = g_stream_batch_selected_cache.gate_ptrs;
        *up_ptrs = g_stream_batch_selected_cache.up_ptrs;
        *down_ptrs = g_stream_batch_selected_cache.down_ptrs;
        *unique_out = unique_count;
    } else {
        g_stream_batch_selected_cache.loaded = 0;
        if (g_stream_batch_selected_pending.active) {
            cuda_stream_batch_selected_abort_pending();
        }
        if (read_job_count != 0) cuda_stream_read_jobs_free(read_jobs, read_job_count);
    }

    free(compact_ids);
    free(pair_missing);
    return ok;
}

static int cuda_stream_batch_selected_prepare(
        const void *model_map,
        uint64_t model_size,
        uint32_t layer,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const ds4_gpu_tensor **selected_exec,
        const char ***gate_ptrs,
        const char ***up_ptrs,
        const char ***down_ptrs,
        uint32_t *unique_out) {
    if (!selected ||
        !cuda_tensor_has_elems2(selected, n_tokens, n_selected, sizeof(int32_t))) {
        return 0;
    }
    uint64_t n_ids64 = 0;
    if (!cuda_u64_mul_checked(n_tokens, n_selected, &n_ids64) ||
        n_ids64 > SIZE_MAX / sizeof(int32_t)) {
        return 0;
    }
    int32_t *ids = (int32_t *)malloc((size_t)n_ids64 * sizeof(ids[0]));
    if (!ids) return 0;

    const int copy_ok = cuda_ok(cudaMemcpy(ids,
                                           selected->ptr,
                                           (size_t)n_ids64 * sizeof(ids[0]),
                                           cudaMemcpyDeviceToHost),
                                "streaming batch selected ids copy");
    const int ok = copy_ok &&
        cuda_stream_batch_selected_prepare_from_host(model_map,
                                                     model_size,
                                                     layer,
                                                     ids,
                                                     n_tokens,
                                                     n_total_expert,
                                                     n_selected,
                                                     gate_offset,
                                                     up_offset,
                                                     down_offset,
                                                     gate_expert_bytes,
                                                     down_expert_bytes,
                                                     selected_exec,
                                                     gate_ptrs,
                                                     up_ptrs,
                                                     down_ptrs,
                                                     unique_out,
                                                     0);
    free(ids);
    return ok;
}

static int cuda_stream_layer_expert_cache_prepare_batch(
        const void *model_map,
        uint32_t layer,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const ds4_gpu_tensor **selected_exec,
        const char ***gate_ptrs,
        const char ***up_ptrs,
        const char ***down_ptrs,
        uint32_t *unique_out) {
    if (!selected ||
        !selected_exec ||
        !gate_ptrs ||
        !up_ptrs ||
        !down_ptrs ||
        !unique_out ||
        !cuda_tensor_has_elems2(selected, n_tokens, n_selected, sizeof(int32_t)) ||
        n_tokens <= 1 ||
        n_total_expert == 0 ||
        n_total_expert > DS4_ROCM_MAX_N_EXPERT ||
        n_selected == 0 ||
        n_selected > DS4_ROCM_N_EXPERT_USED ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0) {
        return 0;
    }
    const char *layer_gate = NULL;
    const char *layer_up = NULL;
    const char *layer_down = NULL;
    if (!cuda_stream_layer_expert_cache_apply(model_map,
                                              layer,
                                              n_total_expert,
                                              gate_offset,
                                              up_offset,
                                              down_offset,
                                              gate_expert_bytes,
                                              down_expert_bytes,
                                              &layer_gate,
                                              &layer_up,
                                              &layer_down)) {
        return 0;
    }

    uint64_t n_ids64 = 0;
    if (!cuda_u64_mul_checked(n_tokens, n_selected, &n_ids64) ||
        n_ids64 > SIZE_MAX / sizeof(int32_t)) {
        return 0;
    }
    int32_t *ids = (int32_t *)malloc((size_t)n_ids64 * sizeof(ids[0]));
    int32_t *compact_ids =
        (int32_t *)malloc((size_t)n_ids64 * sizeof(compact_ids[0]));
    if (!ids || !compact_ids) {
        free(ids);
        free(compact_ids);
        return 0;
    }

    int ok = cuda_ok(cudaMemcpy(ids,
                                selected->ptr,
                                (size_t)n_ids64 * sizeof(ids[0]),
                                cudaMemcpyDeviceToHost),
                     "streaming full-layer selected ids copy");

    int32_t map[DS4_ROCM_MAX_N_EXPERT];
    int32_t unique_ids[DS4_ROCM_MAX_N_EXPERT];
    for (uint32_t i = 0; i < DS4_ROCM_MAX_N_EXPERT; i++) map[i] = -1;
    uint32_t unique_count = 0;
    for (uint64_t i = 0; ok && i < n_ids64; i++) {
        const int32_t expert = ids[i];
        if (expert < 0 || (uint32_t)expert >= n_total_expert) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming full-layer selected expert id %d "
                    "outside 0..%u (layer=%u)\n",
                    expert,
                    n_total_expert,
                    layer);
            ok = 0;
            break;
        }
        int32_t slot = map[(uint32_t)expert];
        if (slot < 0) {
            if (unique_count >= DS4_ROCM_MAX_N_EXPERT) {
                ok = 0;
                break;
            }
            slot = (int32_t)unique_count;
            map[(uint32_t)expert] = slot;
            unique_ids[unique_count++] = expert;
        }
        compact_ids[i] = slot;
    }
    if (ok && unique_count == 0) ok = 0;
    if (ok && !cuda_stream_batch_selected_ensure_buffers(n_ids64, unique_count)) {
        ok = 0;
    }
    if (ok && !cuda_stream_selected_ensure_stream()) ok = 0;

    const char *gate_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *up_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    const char *down_host[DS4_ROCM_MAX_N_EXPERT] = {0};
    for (uint32_t u = 0; ok && u < unique_count; u++) {
        const uint64_t expert = (uint64_t)(uint32_t)unique_ids[u];
        uint64_t gate_rel = 0;
        uint64_t down_rel = 0;
        if (!cuda_u64_mul_checked(expert, gate_expert_bytes, &gate_rel) ||
            !cuda_u64_mul_checked(expert, down_expert_bytes, &down_rel)) {
            ok = 0;
            break;
        }
        gate_host[u] = layer_gate + gate_rel;
        up_host[u] = layer_up + gate_rel;
        down_host[u] = layer_down + down_rel;
    }

    if (ok) {
        cudaError_t err = cudaMemcpyAsync(g_stream_batch_selected_cache.selected_ids,
                                          compact_ids,
                                          (size_t)n_ids64 * sizeof(compact_ids[0]),
                                          cudaMemcpyHostToDevice,
                                          g_stream_selected_upload_stream);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.gate_ptrs,
                                  gate_host,
                                  unique_count * sizeof(gate_host[0]),
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.up_ptrs,
                                  up_host,
                                  unique_count * sizeof(up_host[0]),
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(g_stream_batch_selected_cache.down_ptrs,
                                  down_host,
                                  unique_count * sizeof(down_host[0]),
                                  cudaMemcpyHostToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) err = cudaStreamSynchronize(g_stream_selected_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming full-layer selected table upload failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            ok = 0;
        }
    }

    if (ok) {
        g_stream_batch_selected_cache.loaded = 0;
        g_stream_batch_selected_cache.model_map = model_map;
        g_stream_batch_selected_cache.layer = layer;
        g_stream_batch_selected_cache.n_total_expert = n_total_expert;
        g_stream_batch_selected_cache.n_selected = n_selected;
        g_stream_batch_selected_cache.n_tokens = n_tokens;
        g_stream_batch_selected_cache.n_unique = unique_count;
        g_stream_batch_selected_cache.gate_offset = gate_offset;
        g_stream_batch_selected_cache.up_offset = up_offset;
        g_stream_batch_selected_cache.down_offset = down_offset;
        g_stream_batch_selected_cache.gate_expert_bytes = gate_expert_bytes;
        g_stream_batch_selected_cache.down_expert_bytes = down_expert_bytes;
        *selected_exec = &g_stream_batch_selected_cache.selected_tensor;
        *gate_ptrs = g_stream_batch_selected_cache.gate_ptrs;
        *up_ptrs = g_stream_batch_selected_cache.up_ptrs;
        *down_ptrs = g_stream_batch_selected_cache.down_ptrs;
        *unique_out = unique_count;
    } else {
        g_stream_batch_selected_cache.loaded = 0;
    }

    free(ids);
    free(compact_ids);
    return ok;
}

static int cuda_stream_layer_expert_cache_seed_selected(
        const void *model_map,
        uint64_t model_size,
        uint32_t layer,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_seed_tokens,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (!g_ssd_streaming_mode ||
        !model_map ||
        !selected ||
        n_tokens == 0 ||
        n_seed_tokens == 0 ||
        n_total_expert == 0 ||
        n_total_expert > DS4_ROCM_MAX_N_EXPERT ||
        n_selected == 0 ||
        n_selected > DS4_ROCM_N_EXPERT_USED ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0 ||
        !cuda_tensor_has_elems2(selected, n_tokens, n_selected, sizeof(int32_t))) {
        return 0;
    }

    uint64_t gate_bytes = 0;
    uint64_t down_bytes = 0;
    if (!cuda_u64_mul_checked(n_total_expert, gate_expert_bytes, &gate_bytes) ||
        !cuda_u64_mul_checked(n_total_expert, down_expert_bytes, &down_bytes) ||
        gate_offset > model_size ||
        up_offset > model_size ||
        down_offset > model_size ||
        gate_bytes > model_size - gate_offset ||
        gate_bytes > model_size - up_offset ||
        down_bytes > model_size - down_offset) {
        return 0;
    }

    const char *layer_gate = NULL;
    const char *layer_up = NULL;
    const char *layer_down = NULL;
    if (!cuda_stream_layer_expert_cache_apply(model_map,
                                              layer,
                                              n_total_expert,
                                              gate_offset,
                                              up_offset,
                                              down_offset,
                                              gate_expert_bytes,
                                              down_expert_bytes,
                                              &layer_gate,
                                              &layer_up,
                                              &layer_down)) {
        if (!cuda_model_range_is_cached(model_map, gate_offset, gate_bytes) ||
            !cuda_model_range_is_cached(model_map, up_offset, gate_bytes) ||
            !cuda_model_range_is_cached(model_map, down_offset, down_bytes)) {
            return 0;
        }
        layer_gate = cuda_model_range_ptr(model_map,
                                          gate_offset,
                                          gate_bytes,
                                          "streaming full-layer seed gate");
        layer_up = cuda_model_range_ptr(model_map,
                                        up_offset,
                                        gate_bytes,
                                        "streaming full-layer seed up");
        layer_down = cuda_model_range_ptr(model_map,
                                          down_offset,
                                          down_bytes,
                                          "streaming full-layer seed down");
        if (!layer_gate || !layer_up || !layer_down) return 0;
    }

    if (n_seed_tokens > n_tokens) n_seed_tokens = n_tokens;
    const uint64_t n_ids64 = (uint64_t)n_seed_tokens * n_selected;
    if (n_ids64 == 0 || n_ids64 > SIZE_MAX / sizeof(int32_t)) return 0;
    int32_t ids_stack[DS4_ROCM_N_EXPERT_USED * 16u];
    int32_t *ids_heap = NULL;
    int32_t *ids = ids_stack;
    if (n_ids64 > sizeof(ids_stack) / sizeof(ids_stack[0])) {
        ids_heap = (int32_t *)malloc((size_t)n_ids64 * sizeof(ids_heap[0]));
        if (!ids_heap) return 0;
        ids = ids_heap;
    }

    const uint64_t src_off =
        (uint64_t)(n_tokens - n_seed_tokens) * n_selected * sizeof(int32_t);
    int ok = cuda_ok(cudaMemcpy(ids,
                                (const char *)selected->ptr + src_off,
                                (size_t)n_ids64 * sizeof(ids[0]),
                                cudaMemcpyDeviceToHost),
                     "streaming full-layer seed selected ids copy");

    int32_t unique_stack[DS4_ROCM_N_EXPERT_USED * 16u];
    int32_t *unique_heap = NULL;
    int32_t *unique = unique_stack;
    if (n_ids64 > sizeof(unique_stack) / sizeof(unique_stack[0])) {
        unique_heap = (int32_t *)malloc((size_t)n_ids64 * sizeof(unique_heap[0]));
        if (!unique_heap) ok = 0;
        unique = unique_heap;
    }
    uint32_t unique_count = 0;
    bool seen[DS4_ROCM_MAX_N_EXPERT] = {0};
    for (uint64_t i = 0; ok && i < n_ids64; i++) {
        const int32_t expert = ids[i];
        if (expert < 0 || (uint32_t)expert >= n_total_expert) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming full-layer seed expert id %d "
                    "outside 0..%u (layer=%u)\n",
                    expert,
                    n_total_expert,
                    layer);
            ok = 0;
            break;
        }
        if (seen[(uint32_t)expert]) continue;
        seen[(uint32_t)expert] = true;
        unique[unique_count++] = expert;
    }
    if (ok && cuda_stream_cache_stats_on()) {
        g_stream_cache_stats.seed_calls++;
        g_stream_cache_stats.seed_unique += unique_count;
    }

    if (ok && unique_count != 0 && !cuda_stream_selected_ensure_stream()) {
        ok = 0;
    }

    for (uint32_t u = 0; ok && u < unique_count; u++) {
        const int32_t expert_i32 = unique[u];
        int idx = cuda_stream_resident_find(model_map,
                                            layer,
                                            expert_i32,
                                            gate_offset,
                                            up_offset,
                                            down_offset,
                                            gate_expert_bytes,
                                            down_expert_bytes);
        if (idx >= 0) {
            g_stream_resident_experts[(size_t)idx].last_used =
                ++g_stream_resident_clock;
            continue;
        }

        idx = cuda_stream_resident_alloc(model_map,
                                         layer,
                                         expert_i32,
                                         unique,
                                         unique_count,
                                         gate_offset,
                                         up_offset,
                                         down_offset,
                                         gate_expert_bytes,
                                         down_expert_bytes);
        if (idx < 0) {
            ok = 0;
            break;
        }

        const uint64_t expert = (uint64_t)(uint32_t)expert_i32;
        uint64_t gate_rel = 0;
        uint64_t down_rel = 0;
        if (!cuda_u64_mul_checked(expert, gate_expert_bytes, &gate_rel) ||
            !cuda_u64_mul_checked(expert, down_expert_bytes, &down_rel)) {
            ok = 0;
            break;
        }

        cuda_stream_resident_expert &entry =
            g_stream_resident_experts[(size_t)idx];
        cudaError_t err = cudaMemcpyAsync(entry.gate,
                                          layer_gate + gate_rel,
                                          (size_t)gate_expert_bytes,
                                          cudaMemcpyDeviceToDevice,
                                          g_stream_selected_upload_stream);
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(entry.up,
                                  layer_up + gate_rel,
                                  (size_t)gate_expert_bytes,
                                  cudaMemcpyDeviceToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(entry.down,
                                  layer_down + down_rel,
                                  (size_t)down_expert_bytes,
                                  cudaMemcpyDeviceToDevice,
                                  g_stream_selected_upload_stream);
        }
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming full-layer seed D2D copy failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            ok = 0;
            break;
        }
    }

    if (ok && unique_count != 0) {
        cudaError_t err = cudaStreamSynchronize(g_stream_selected_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming full-layer seed sync failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            ok = 0;
        }
    }

    if (!ok) cuda_stream_resident_cache_release();
    free(ids_heap);
    free(unique_heap);
    return ok;
}

static int cuda_stream_selected_load(
        const void *model_map,
        uint64_t model_size,
        uint32_t layer,
        const int32_t *selected_ids,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    g_stream_selected_cache.loaded = 0;
    if (g_stream_selected_pending.active) {
        cuda_stream_selected_abort_pending();
    }
    if (g_stream_batch_selected_pending.active) {
        cuda_stream_batch_selected_abort_pending();
    }
    if (!g_ssd_streaming_mode) return 1;
    if (!model_map || !selected_ids ||
        n_total_expert == 0 ||
        n_total_expert > DS4_ROCM_MAX_N_EXPERT ||
        n_selected == 0 ||
        n_selected > DS4_ROCM_N_EXPERT_USED ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0) {
        return 0;
    }
    uint64_t gate_bytes = 0;
    uint64_t down_bytes = 0;
    if (!cuda_u64_mul_checked(n_selected, gate_expert_bytes, &gate_bytes) ||
        !cuda_u64_mul_checked(n_selected, down_expert_bytes, &down_bytes)) {
        return 0;
    }
    if (!cuda_stream_selected_reuse_wait("streaming selected cache reuse")) {
        return 0;
    }
    if (!cuda_stream_selected_ensure_buffers(gate_bytes, down_bytes)) return 0;
    if (!cuda_stream_selected_ensure_stream()) return 0;
    cuda_stream_selected_cache_header(model_map,
                                      layer,
                                      n_total_expert,
                                      n_selected,
                                      selected_ids,
                                      gate_expert_bytes,
                                      down_expert_bytes);
    const int stats_on = cuda_stream_cache_stats_on();
    const int layer_stats_on =
        cuda_stream_cache_layer_stats_on() &&
        layer < DS4_ROCM_STREAM_CACHE_LAYER_STATS_MAX;
    if (stats_on) {
        g_stream_cache_stats.selected_calls++;
        g_stream_cache_stats.selected_slots += n_selected;
    }
    if (layer_stats_on) {
        cuda_stream_cache_layer_stats *ls = &g_stream_cache_layer_stats[layer];
        ls->selected_calls++;
        ls->selected_slots += n_selected;
    }

    cuda_stream_read_job read_jobs[DS4_ROCM_N_EXPERT_USED * 3u];
    memset(read_jobs, 0, sizeof(read_jobs));
    uint32_t read_job_count = 0;
    uint32_t resident_mask = 0;
    uint32_t missing_mask = 0;
    const int use_fd =
        g_model_fd >= 0 &&
        (g_model_fd_host_base == NULL || model_map == g_model_fd_host_base);

    for (uint32_t i = 0; i < n_selected; i++) {
        if (selected_ids[i] < 0 || (uint32_t)selected_ids[i] >= n_total_expert) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming selected expert id %d outside 0..%u "
                    "(layer=%u slot=%u selected=[%d,%d,%d,%d,%d,%d,%d,%d])\n",
                    selected_ids[i],
                    n_total_expert,
                    layer,
                    i,
                    n_selected > 0 ? selected_ids[0] : -1,
                    n_selected > 1 ? selected_ids[1] : -1,
                    n_selected > 2 ? selected_ids[2] : -1,
                    n_selected > 3 ? selected_ids[3] : -1,
                    n_selected > 4 ? selected_ids[4] : -1,
                    n_selected > 5 ? selected_ids[5] : -1,
                    n_selected > 6 ? selected_ids[6] : -1,
                    n_selected > 7 ? selected_ids[7] : -1);
            return 0;
        }
        const uint64_t expert = (uint64_t)(uint32_t)selected_ids[i];
        uint64_t gate_rel = 0;
        uint64_t down_rel = 0;
        if (!cuda_u64_mul_checked(expert, gate_expert_bytes, &gate_rel) ||
            !cuda_u64_mul_checked(expert, down_expert_bytes, &down_rel) ||
            gate_rel > model_size ||
            down_rel > model_size ||
            gate_offset > model_size ||
            up_offset > model_size ||
            down_offset > model_size ||
            gate_rel > model_size - gate_offset ||
            gate_rel > model_size - up_offset ||
            down_rel > model_size - down_offset ||
            gate_expert_bytes > model_size - gate_offset - gate_rel ||
            gate_expert_bytes > model_size - up_offset - gate_rel ||
            down_expert_bytes > model_size - down_offset - down_rel) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected expert offset overflow\n");
            return 0;
        }

        int idx = cuda_stream_resident_find(model_map,
                                            layer,
                                            selected_ids[i],
                                            gate_offset,
                                            up_offset,
                                            down_offset,
                                            gate_expert_bytes,
                                            down_expert_bytes);
        if (stats_on) {
            if (idx >= 0) {
                g_stream_cache_stats.selected_hits++;
            } else {
                g_stream_cache_stats.selected_misses++;
            }
        }
        if (layer_stats_on) {
            cuda_stream_cache_layer_stats *ls = &g_stream_cache_layer_stats[layer];
            if (idx >= 0) {
                ls->selected_hits++;
            } else {
                ls->selected_misses++;
            }
        }
        if (idx >= 0) {
            g_stream_resident_experts[(size_t)idx].last_used =
                ++g_stream_resident_clock;
            resident_mask |= 1u << i;
            continue;
        }

        idx = cuda_stream_resident_alloc(model_map,
                                         layer,
                                         selected_ids[i],
                                         selected_ids,
                                         n_selected,
                                         gate_offset,
                                         up_offset,
                                         down_offset,
                                         gate_expert_bytes,
                                         down_expert_bytes);
        if (idx < 0) return 0;
        missing_mask |= 1u << i;
        cuda_stream_resident_expert &entry =
            g_stream_resident_experts[(size_t)idx];

        if (use_fd) {
            if (read_job_count + 3u > DS4_ROCM_N_EXPERT_USED * 3u) return 0;
            read_jobs[read_job_count++] =
                {entry.gate, gate_offset + gate_rel, gate_expert_bytes,
                 NULL, NULL, 0, 0};
            read_jobs[read_job_count++] =
                {entry.up, up_offset + gate_rel, gate_expert_bytes,
                 NULL, NULL, 0, 0};
            read_jobs[read_job_count++] =
                {entry.down, down_offset + down_rel, down_expert_bytes,
                 NULL, NULL, 0, 0};
        } else {
            cudaError_t err = cudaMemcpyAsync(entry.gate,
                                              (const char *)model_map + gate_offset + gate_rel,
                                              (size_t)gate_expert_bytes,
                                              cudaMemcpyHostToDevice,
                                              g_stream_selected_upload_stream);
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(entry.up,
                                      (const char *)model_map + up_offset + gate_rel,
                                      (size_t)gate_expert_bytes,
                                      cudaMemcpyHostToDevice,
                                      g_stream_selected_upload_stream);
            }
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(entry.down,
                                      (const char *)model_map + down_offset + down_rel,
                                      (size_t)down_expert_bytes,
                                      cudaMemcpyHostToDevice,
                                      g_stream_selected_upload_stream);
            }
            if (err != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX "streaming selected cached copy failed: %s\n",
                        cudaGetErrorString(err));
                (void)cudaGetLastError();
                cuda_stream_resident_cache_release();
                return 0;
            }
        }
    }

    if (resident_mask != 0 && missing_mask == 0) {
        g_stream_selected_pending.active = 1;
        g_stream_selected_pending.model_map = model_map;
        g_stream_selected_pending.layer = layer;
        g_stream_selected_pending.n_total_expert = n_total_expert;
        g_stream_selected_pending.n_selected = n_selected;
        g_stream_selected_pending.gate_offset = gate_offset;
        g_stream_selected_pending.up_offset = up_offset;
        g_stream_selected_pending.down_offset = down_offset;
        g_stream_selected_pending.gate_expert_bytes = gate_expert_bytes;
        g_stream_selected_pending.down_expert_bytes = down_expert_bytes;
        g_stream_selected_pending.resident_mask = resident_mask;
        g_stream_selected_pending.missing_mask = 0;
        g_stream_selected_pending.read_job_count = 0;
        for (uint32_t i = 0; i < n_selected; i++) {
            g_stream_selected_pending.selected_ids[i] = selected_ids[i];
        }
        if (!cuda_stream_selected_prepare_ptrs(model_map,
                                               layer,
                                               selected_ids,
                                               n_selected,
                                               gate_offset,
                                               up_offset,
                                               down_offset,
                                               gate_expert_bytes,
                                               down_expert_bytes)) {
            memset(&g_stream_selected_pending, 0,
                   sizeof(g_stream_selected_pending));
            cuda_stream_resident_cache_release();
            return 0;
        }
        return 1;
    }

    if (use_fd && read_job_count != 0) {
        g_stream_selected_pending.active = 1;
        g_stream_selected_pending.model_map = model_map;
        g_stream_selected_pending.layer = layer;
        g_stream_selected_pending.n_total_expert = n_total_expert;
        g_stream_selected_pending.n_selected = n_selected;
        g_stream_selected_pending.gate_offset = gate_offset;
        g_stream_selected_pending.up_offset = up_offset;
        g_stream_selected_pending.down_offset = down_offset;
        g_stream_selected_pending.gate_expert_bytes = gate_expert_bytes;
        g_stream_selected_pending.down_expert_bytes = down_expert_bytes;
        g_stream_selected_pending.resident_mask = resident_mask;
        g_stream_selected_pending.missing_mask = missing_mask;
        g_stream_selected_pending.read_job_count = read_job_count;
        for (uint32_t i = 0; i < n_selected; i++) {
            g_stream_selected_pending.selected_ids[i] = selected_ids[i];
        }
        memcpy(g_stream_selected_pending.read_jobs,
               read_jobs,
               (size_t)read_job_count * sizeof(read_jobs[0]));
        if (!cuda_stream_read_jobs_start(g_stream_selected_pending.read_jobs,
                                         read_job_count)) {
            memset(&g_stream_selected_pending, 0, sizeof(g_stream_selected_pending));
            cuda_stream_read_jobs_free(read_jobs, read_job_count);
            cuda_stream_resident_cache_release();
            return 0;
        }
        if (!cuda_stream_selected_prepare_ptrs(model_map,
                                               layer,
                                               selected_ids,
                                               n_selected,
                                               gate_offset,
                                               up_offset,
                                               down_offset,
                                               gate_expert_bytes,
                                               down_expert_bytes)) {
            (void)cuda_stream_read_jobs_wait(g_stream_selected_pending.read_jobs,
                                             read_job_count);
            cuda_stream_read_jobs_free(g_stream_selected_pending.read_jobs,
                                       read_job_count);
            memset(&g_stream_selected_pending, 0, sizeof(g_stream_selected_pending));
            cuda_stream_read_jobs_free(read_jobs, read_job_count);
            cuda_stream_resident_cache_release();
            return 0;
        }
        return 1;
    }

    if (resident_mask != 0 &&
        !cuda_stream_selected_compact_mask(model_map,
                                           layer,
                                           selected_ids,
                                           n_total_expert,
                                           n_selected,
                                           gate_offset,
                                           up_offset,
                                           down_offset,
                                           gate_expert_bytes,
                                           down_expert_bytes,
                                           resident_mask)) {
        cuda_stream_read_jobs_free(read_jobs, read_job_count);
        cuda_stream_resident_cache_release();
        return 0;
    }

    if (read_job_count != 0) {
        if (!cuda_stream_read_jobs_parallel(read_jobs, read_job_count) ||
            !cuda_stream_selected_upload_read_jobs(read_jobs, read_job_count)) {
            cuda_stream_read_jobs_free(read_jobs, read_job_count);
            cuda_stream_resident_cache_release();
            return 0;
        }
    } else {
        cudaError_t err = cudaStreamSynchronize(g_stream_selected_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "streaming selected upload sync failed: %s\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            cuda_stream_read_jobs_free(read_jobs, read_job_count);
            cuda_stream_resident_cache_release();
            return 0;
        }
    }
    cuda_stream_read_jobs_free(read_jobs, read_job_count);

    {
        const uint32_t all_mask =
            n_selected >= 32u ? 0xffffffffu : ((1u << n_selected) - 1u);
        const uint32_t compact_mask = resident_mask != 0 ? missing_mask : all_mask;
        if (!cuda_stream_selected_compact_mask(model_map,
                                               layer,
                                               selected_ids,
                                               n_total_expert,
                                               n_selected,
                                               gate_offset,
                                               up_offset,
                                               down_offset,
                                               gate_expert_bytes,
                                               down_expert_bytes,
                                               compact_mask)) {
            cuda_stream_resident_cache_release();
            return 0;
        }
    }

    g_stream_selected_cache.loaded = 1;
    return 1;
}

static int cuda_stream_selected_pending_matches(
        const void *model_map,
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) {
    if (!g_stream_selected_pending.active ||
        g_routed_moe_selected_override_n != n_selected ||
        g_stream_selected_pending.model_map != model_map ||
        g_stream_selected_pending.layer != layer ||
        g_stream_selected_pending.n_total_expert != n_total_expert ||
        g_stream_selected_pending.n_selected != n_selected ||
        g_stream_selected_pending.gate_expert_bytes != gate_expert_bytes ||
        g_stream_selected_pending.down_expert_bytes != down_expert_bytes) {
        return 0;
    }
    for (uint32_t i = 0; i < n_selected; i++) {
        if (g_stream_selected_pending.selected_ids[i] !=
            g_routed_moe_selected_override[i]) {
            return 0;
        }
    }
    return 1;
}

static int cuda_stream_selected_finish_pending_missing(uint32_t compact_mask);

static int cuda_stream_selected_apply_split(
        const void *model_map,
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const ds4_gpu_tensor **selected_exec,
        const char **gate_w,
        const char **up_w,
        const char **down_w,
        const char ***gate_ptrs,
        const char ***up_ptrs,
        const char ***down_ptrs,
        uint32_t *resident_mask,
        uint32_t *missing_mask) {
    if (!g_ssd_streaming_mode ||
        !selected_exec ||
        !gate_w ||
        !up_w ||
        !down_w ||
        !gate_ptrs ||
        !up_ptrs ||
        !down_ptrs ||
        !resident_mask ||
        !missing_mask ||
        !cuda_stream_selected_pending_matches(model_map,
                                              layer,
                                              n_total_expert,
                                              n_selected,
                                              gate_expert_bytes,
                                              down_expert_bytes)) {
        return 0;
    }
    if ((g_stream_selected_pending.resident_mask |
         g_stream_selected_pending.missing_mask) == 0 ||
        !g_stream_selected_cache.gate_ptrs ||
        !g_stream_selected_cache.up_ptrs ||
        !g_stream_selected_cache.down_ptrs) {
        return 0;
    }
    *selected_exec = &g_stream_selected_cache.slot_tensor;
    *gate_w = g_stream_selected_cache.gate;
    *up_w = g_stream_selected_cache.up;
    *down_w = g_stream_selected_cache.down;
    *gate_ptrs = g_stream_selected_cache.gate_ptrs;
    *up_ptrs = g_stream_selected_cache.up_ptrs;
    *down_ptrs = g_stream_selected_cache.down_ptrs;
    *resident_mask = g_stream_selected_pending.resident_mask;
    *missing_mask = g_stream_selected_pending.missing_mask;
    g_routed_moe_selected_override_n = 0;
    return 1;
}

static int cuda_stream_selected_finish_pending_missing(uint32_t compact_mask) {
    if (!g_stream_selected_pending.active) return 1;
    const uint32_t read_job_count = g_stream_selected_pending.read_job_count;
    if (!cuda_stream_read_jobs_wait(g_stream_selected_pending.read_jobs,
                                    read_job_count) ||
        !cuda_stream_selected_upload_read_jobs(g_stream_selected_pending.read_jobs,
                                              read_job_count)) {
        cuda_stream_read_jobs_free(g_stream_selected_pending.read_jobs,
                                   read_job_count);
        memset(&g_stream_selected_pending, 0,
               sizeof(g_stream_selected_pending));
        cuda_stream_resident_cache_release();
        return 0;
    }
    cuda_stream_read_jobs_free(g_stream_selected_pending.read_jobs,
                               read_job_count);
    if (compact_mask != 0 &&
        !cuda_stream_selected_compact_mask(
                g_stream_selected_pending.model_map,
                g_stream_selected_pending.layer,
                g_stream_selected_pending.selected_ids,
                g_stream_selected_pending.n_total_expert,
                g_stream_selected_pending.n_selected,
                g_stream_selected_pending.gate_offset,
                g_stream_selected_pending.up_offset,
                g_stream_selected_pending.down_offset,
                g_stream_selected_pending.gate_expert_bytes,
                g_stream_selected_pending.down_expert_bytes,
                compact_mask)) {
        memset(&g_stream_selected_pending, 0, sizeof(g_stream_selected_pending));
        cuda_stream_resident_cache_release();
        return 0;
    }
    g_stream_selected_cache.loaded = compact_mask != 0 ? 1 : 0;
    memset(&g_stream_selected_pending, 0, sizeof(g_stream_selected_pending));
    return 1;
}

static int cuda_stream_selected_apply(
        const void *model_map,
        uint32_t layer,
        uint32_t n_total_expert,
        uint32_t n_selected,
        uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes,
        const ds4_gpu_tensor **selected_exec,
        const char **gate_w,
        const char **up_w,
        const char **down_w) {
    const int force_contiguous_selected =
        getenv("DS4_ROCM_DISABLE_STREAMING_SPLIT_SELECTED") != NULL
#if DS4_ROCM_GFX1030
        || getenv("DS4_ROCM_ENABLE_STREAMING_SPLIT_SELECTED") == NULL
#endif
        ;
    if (g_ssd_streaming_mode &&
        !g_stream_selected_cache.loaded &&
        force_contiguous_selected &&
        cuda_stream_selected_pending_matches(model_map,
                                             layer,
                                             n_total_expert,
                                             n_selected,
                                             gate_expert_bytes,
                                             down_expert_bytes)) {
        const uint32_t compact_mask =
            g_stream_selected_pending.resident_mask |
            g_stream_selected_pending.missing_mask;
        if (!cuda_stream_selected_finish_pending_missing(compact_mask)) {
            return 0;
        }
    }
    if (!g_ssd_streaming_mode ||
        !g_stream_selected_cache.loaded ||
        !selected_exec ||
        !gate_w ||
        !up_w ||
        !down_w ||
        g_routed_moe_selected_override_n != n_selected ||
        g_stream_selected_cache.model_map != model_map ||
        g_stream_selected_cache.layer != layer ||
        g_stream_selected_cache.n_total_expert != n_total_expert ||
        g_stream_selected_cache.n_selected != n_selected ||
        g_stream_selected_cache.gate_expert_bytes != gate_expert_bytes ||
        g_stream_selected_cache.down_expert_bytes != down_expert_bytes) {
        return 0;
    }
    for (uint32_t i = 0; i < n_selected; i++) {
        if (g_stream_selected_cache.selected_ids[i] !=
            g_routed_moe_selected_override[i]) {
            return 0;
        }
    }
    *selected_exec = &g_stream_selected_cache.slot_tensor;
    *gate_w = g_stream_selected_cache.gate;
    *up_w = g_stream_selected_cache.up;
    *down_w = g_stream_selected_cache.down;
    g_routed_moe_selected_override_n = 0;
    return 1;
}

static const char *cuda_model_ptr(const void *model_map, uint64_t offset) {
    const char *owned = cuda_model_image_ptr(model_map, offset);
    if (owned) return owned;
    if (model_map == g_model_host_base && g_model_device_base) return g_model_device_base + offset;
    return (const char *)model_map + offset;
}

static const char *cuda_model_range_copy_uncached(
        const void *model_map,
        uint64_t offset,
        uint64_t bytes,
        const char *what) {
    void *dev = NULL;
    cudaError_t err = cudaMalloc(&dev, (size_t)bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "model range alloc failed for %s (%.2f MiB): %s\n",
                what ? what : "weights", (double)bytes / 1048576.0, cudaGetErrorString(err));
        (void)cudaGetLastError();
        return NULL;
    }
    const char *src = (const char *)model_map + offset;
    err = cudaMemcpy(dev, src, (size_t)bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "model range copy failed for %s: %s\n",
                what ? what : "weights", cudaGetErrorString(err));
        (void)cudaFree(dev);
        (void)cudaGetLastError();
        return NULL;
    }
    g_model_ranges.push_back({model_map, offset, bytes, (char *)dev, NULL, NULL, 0, 0, 0});
    g_model_range_bytes += bytes;
    return (const char *)dev;
}

static const char *cuda_model_range_ptr(const void *model_map, uint64_t offset, uint64_t bytes, const char *what) {
    if (bytes == 0) return cuda_model_ptr(model_map, offset);
    if (g_n_gpus > 1) {
        int physical = -1;
        void *ptr = NULL;
        if (!cuda_ok(cudaGetDevice(&physical),
                     "get active device for model cache lookup")) {
            return NULL;
        }
        if (ds4_gpu_lookup_model_cache_strict(model_map, offset, bytes,
                                               physical, &ptr)) {
            return (const char *)ptr;
        }
        /* A pointer cached on another GPU is not valid here, and falling
         * through to the legacy singleton range table would silently make
         * exactly that mistake.  Multi-device callers must install every
         * permanent tensor on each device that executes it.  Routed experts
         * use their own RAM-backed cache and do not enter this resolver. */
        return NULL;
    }
    const char *image_ptr =
        cuda_model_image_range_ptr(model_map, offset, bytes);
    if (image_ptr) return image_ptr;

    const uint64_t end = offset + bytes;
    auto exact = g_model_range_by_offset.find(offset);
    if (exact != g_model_range_by_offset.end()) {
        const cuda_model_range &r = g_model_ranges[exact->second];
        if (r.host_base == model_map && end >= offset && bytes <= r.bytes) return r.device_ptr;
    }
    for (const cuda_model_range &r : g_model_ranges) {
        if (r.host_base == model_map && offset >= r.offset && end >= offset && end <= r.offset + r.bytes) {
            return r.device_ptr + (offset - r.offset);
        }
        if (r.host_base == model_map && r.host_registered && r.registered_base && r.registered_device_base) {
            const uintptr_t h0 = (uintptr_t)((const char *)model_map + offset);
            const uintptr_t h1 = h0 + bytes;
            const uintptr_t r0 = (uintptr_t)r.registered_base;
            const uintptr_t r1 = r0 + r.registered_bytes;
            if (h1 >= h0 && h0 >= r0 && h1 <= r1) return r.registered_device_base + (h0 - r0);
        }
    }

    const char *fd_ptr = cuda_model_range_ptr_from_fd(model_map, offset, bytes, what);
    if (fd_ptr) return fd_ptr;
    if (g_ssd_streaming_mode && model_map == g_model_host_base) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "streaming model range %s at offset %.2f GiB "
                "is not device-cached; refusing host-pointer fallback\n",
                what ? what : "weights",
                (double)offset / 1073741824.0);
        return NULL;
    }

    if (model_map != g_model_host_base) {
        return cuda_model_range_copy_uncached(model_map, offset, bytes, what);
    }

    cudaError_t err = cudaSuccess;
    if (g_model_range_mapping_supported && model_map == g_model_host_base) {
        const long page_sz_l = sysconf(_SC_PAGESIZE);
        const uint64_t page_sz = page_sz_l > 0 ? (uint64_t)page_sz_l : 4096u;
        const uintptr_t host_addr = (uintptr_t)((const char *)model_map + offset);
        const uintptr_t reg_addr = host_addr & ~(uintptr_t)(page_sz - 1u);
        const uint64_t reg_delta = (uint64_t)(host_addr - reg_addr);
        const uint64_t reg_bytes = (reg_delta + bytes + page_sz - 1u) & ~(page_sz - 1u);
        void *reg_dev = NULL;
        err = cudaHostRegister((void *)reg_addr,
                               (size_t)reg_bytes,
                               cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (err == cudaSuccess) {
            err = cudaHostGetDevicePointer(&reg_dev, (void *)reg_addr, 0);
            if (err == cudaSuccess && reg_dev) {
                char *dev_ptr = (char *)reg_dev + reg_delta;
                g_model_ranges.push_back({model_map, offset, bytes, dev_ptr, (void *)reg_addr, (char *)reg_dev, reg_bytes, 1, 0});
                g_model_range_by_offset[offset] = g_model_ranges.size() - 1u;
                return dev_ptr;
            }
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model range map pointer failed for %s: %s\n",
                    what ? what : "weights", cudaGetErrorString(err));
            (void)cudaHostUnregister((void *)reg_addr);
            (void)cudaGetLastError();
        } else {
            if (err == cudaErrorNotSupported || err == cudaErrorInvalidValue) g_model_range_mapping_supported = 0;
            (void)cudaGetLastError();
        }
    }

    void *dev = NULL;
    err = cudaMalloc(&dev, (size_t)bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, DS4_GPU_LOG_PREFIX "model range alloc failed for %s (%.2f MiB): %s\n",
                what ? what : "weights", (double)bytes / 1048576.0, cudaGetErrorString(err));
        return NULL;
    }

    const char *src = (const char *)model_map + offset;
    const uint64_t chunk = 64ull * 1024ull * 1024ull;
    for (uint64_t done = 0; done < bytes; done += chunk) {
        uint64_t n = bytes - done < chunk ? bytes - done : chunk;
        err = cudaMemcpy((char *)dev + done, src + done, (size_t)n, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model range copy failed for %s at %.2f/%.2f MiB: %s\n",
                    what ? what : "weights",
                    (double)done / 1048576.0,
                    (double)bytes / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaFree(dev);
            (void)cudaGetLastError();
            return NULL;
        }
    }
    g_model_ranges.push_back({model_map, offset, bytes, (char *)dev, NULL, NULL, 0, 0, 0});
    g_model_range_by_offset[offset] = g_model_ranges.size() - 1u;
    g_model_range_bytes += bytes;
    return (const char *)dev;
}

static int cuda_model_range_is_cached(const void *model_map, uint64_t offset, uint64_t bytes) {
    if (bytes == 0) return 1;
    if (g_n_gpus > 1) {
        int physical = -1;
        void *ptr = NULL;
        if (cudaGetDevice(&physical) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        return ds4_gpu_lookup_model_cache_strict(model_map, offset, bytes,
                                                  physical, &ptr);
    }
    if (cuda_model_image_range_ptr(model_map, offset, bytes)) return 1;

    const uint64_t end = offset + bytes;
    if (end < offset) return 0;
    for (const cuda_model_range &r : g_model_ranges) {
        if (r.host_base == model_map &&
            offset >= r.offset &&
            end <= r.offset + r.bytes) {
            return 1;
        }
        if (r.host_base == model_map &&
            r.host_registered &&
            r.registered_base &&
            r.registered_device_base) {
            const uintptr_t h0 = (uintptr_t)((const char *)model_map + offset);
            const uintptr_t h1 = h0 + bytes;
            const uintptr_t r0 = (uintptr_t)r.registered_base;
            const uintptr_t r1 = r0 + r.registered_bytes;
            if (h1 >= h0 && h0 >= r0 && h1 <= r1) return 1;
        }
    }
    return 0;
}

static int cuda_q8_f16_active_device(int *logical_tier,
                                      int *physical_device,
                                      const char *what) {
    int physical = -1;
    if (cudaGetDevice(&physical) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "cannot resolve the active device for %s\n",
                what ? what : "q8 fp16 cache");
        (void)cudaGetLastError();
        return 0;
    }
    int tier = g_current_logical_tier;
    if (tier < 0 || tier >= g_n_gpus ||
        g_gpu[tier].device_id != physical) {
        tier = -1;
        for (int i = 0; i < g_n_gpus; i++) {
            if (g_gpu[i].device_id == physical) {
                tier = i;
                break;
            }
        }
    }
    if (tier < 0 || tier >= DS4_MAX_GPUS) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "active HIP device %d is not a configured tier for %s\n",
                physical, what ? what : "q8 fp16 cache");
        return 0;
    }
    *logical_tier = tier;
    *physical_device = physical;
    return 1;
}

static uint64_t cuda_q8_f16_range_bytes(uint64_t in_dim, uint64_t out_dim) {
    uint64_t elements = 0;
    uint64_t bytes = 0;
    if (!cuda_u64_mul_checked(in_dim, out_dim, &elements) ||
        !cuda_u64_mul_checked(elements, sizeof(__half), &bytes)) {
        return UINT64_MAX;
    }
    return bytes;
}

static int cuda_q8_f16_cache_release_tier(int logical_tier) {
    if (logical_tier < 0 || logical_tier >= DS4_MAX_GPUS) return 0;
    int owner = -1;
    for (const cuda_q8_f16_transpose_range &r :
         g_q8_f16_transpose_ranges[logical_tier]) {
        if (!r.device_ptr) continue;
        if (r.logical_tier != logical_tier || r.physical_device < 0 ||
            (owner >= 0 && owner != r.physical_device)) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d q8 transpose cache has inconsistent physical "
                    "ownership; retaining records\n", logical_tier);
            return 0;
        }
        owner = r.physical_device;
    }
    for (const cuda_q8_f16_range &r : g_q8_f16_ranges[logical_tier]) {
        if (!r.device_ptr) continue;
        if (r.logical_tier != logical_tier || r.physical_device < 0 ||
            (owner >= 0 && owner != r.physical_device)) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d q8 cache has inconsistent physical ownership; "
                    "retaining records\n", logical_tier);
            return 0;
        }
        owner = r.physical_device;
    }
    if (owner >= 0 && logical_tier < g_n_gpus &&
        g_gpu[logical_tier].device_id != owner) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d q8 cache owner device %d does not match configured "
                "physical device %d; retaining records\n",
                logical_tier, owner, g_gpu[logical_tier].device_id);
        return 0;
    }

    int previous = -1;
    if (owner >= 0 && cudaGetDevice(&previous) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d q8 cache cannot save the current physical device "
                "for release; retaining records\n",
                logical_tier);
        (void)cudaGetLastError();
        return 0;
    }
    auto finish_release = [&](int result) -> int {
        if (owner < 0) return result;
        const int restored = rocm_restore_physical_device_checked(
            previous, "q8 fp16 cache release");
        return result && restored;
    };
    if (owner >= 0 && cudaSetDevice(owner) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d q8 cache cannot activate physical device %d for "
                "release; retaining records\n", logical_tier, owner);
        (void)cudaGetLastError();
        return finish_release(0);
    }
    if (owner >= 0 && cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d q8 cache release synchronization failed on "
                "physical device %d; retaining records\n",
                logical_tier, owner);
        (void)cudaGetLastError();
        return finish_release(0);
    }

    uint64_t retained_bytes = 0;
    int all_released = 1;
    std::vector<cuda_q8_f16_transpose_range> retained_transpose;
    retained_transpose.reserve(
            g_q8_f16_transpose_ranges[logical_tier].size());
    for (const cuda_q8_f16_transpose_range &r :
         g_q8_f16_transpose_ranges[logical_tier]) {
        const cudaError_t err = r.device_ptr
            ? cudaFree(r.device_ptr) : cudaSuccess;
        if (err == cudaSuccess) continue;
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d q8 transpose cache free failed on physical device "
                "%d: %s; retaining ownership record\n",
                logical_tier, r.physical_device, cudaGetErrorString(err));
        (void)cudaGetLastError();
        retained_transpose.push_back(r);
        retained_bytes += cuda_q8_f16_range_bytes(r.in_dim, r.out_dim);
        all_released = 0;
    }
    std::vector<cuda_q8_f16_range> retained;
    retained.reserve(g_q8_f16_ranges[logical_tier].size());
    for (const cuda_q8_f16_range &r : g_q8_f16_ranges[logical_tier]) {
        const cudaError_t err = r.device_ptr
            ? cudaFree(r.device_ptr) : cudaSuccess;
        if (err == cudaSuccess) continue;
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d q8 cache free failed on physical device %d: %s; "
                "retaining ownership record\n",
                logical_tier, r.physical_device, cudaGetErrorString(err));
        (void)cudaGetLastError();
        retained.push_back(r);
        retained_bytes += cuda_q8_f16_range_bytes(r.in_dim, r.out_dim);
        all_released = 0;
    }

    g_q8_f16_transpose_ranges[logical_tier].swap(retained_transpose);
    g_q8_f16_transpose_by_key[logical_tier].clear();
    for (size_t i = 0;
         i < g_q8_f16_transpose_ranges[logical_tier].size(); i++) {
        const cuda_q8_f16_transpose_range &r =
            g_q8_f16_transpose_ranges[logical_tier][i];
        const cuda_q8_f16_key key = {
            r.host_base, r.offset, r.weight_bytes, r.in_dim, r.out_dim,
            r.physical_device};
        g_q8_f16_transpose_by_key[logical_tier][key] = i;
    }
    g_q8_f16_ranges[logical_tier].swap(retained);
    g_q8_f16_by_key[logical_tier].clear();
    for (size_t i = 0; i < g_q8_f16_ranges[logical_tier].size(); i++) {
        const cuda_q8_f16_range &r = g_q8_f16_ranges[logical_tier][i];
        const cuda_q8_f16_key key = {
            r.host_base, r.offset, r.weight_bytes, r.in_dim, r.out_dim,
            r.physical_device};
        g_q8_f16_by_key[logical_tier][key] = i;
    }
    g_q8_f16_bytes[logical_tier] = retained_bytes;
    return finish_release(all_released);
}

static int cuda_q8_f16_cache_release_all(void) {
    int ok = 1;
    for (int tier = 0; tier < DS4_MAX_GPUS; tier++) {
        if (!cuda_q8_f16_cache_release_tier(tier)) ok = 0;
    }
    return ok;
}

static int cuda_env_present(const char *env) {
    if (env != NULL) return env[0] != '\0' && strcmp(env, "0") != 0;
    return 0;
}

static uint32_t cuda_rows_per_block_or_default(uint32_t v, uint32_t def) {
    return (v == 1u || v == 2u || v == 4u || v == 8u || v == 16u || v == 32u) ? v : def;
}

static uint32_t cuda_rows_per_block_env_or_default(const char *name, uint32_t def) {
    const char *env = name ? getenv(name) : NULL;
    if (!env || !env[0]) return def;
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(env, &end, 10);
    if (end == env || errno != 0) return def;
    return cuda_rows_per_block_or_default((uint32_t)v, def);
}

struct ds4_rocm_runtime_config {
    int initialized;
    int q8_prequant_decode;
    int disable_splitk_attn_out_low;
    int disable_shared_gate_up_fused_w32;
    int attention_output_cublas_all;
    int shared_down_cublas;
    int glm_grouped_value_project;
    int glm_grouped_qk_low;
    int q8_decode_sharedx_64k;
    int graph_dump;
    uint32_t q8_decode_rpb;
    uint32_t q8_hc_decode_rpb;
    uint32_t attn_out_low_decode_rpb;
    uint32_t moe_decode_rpb;
    uint32_t moe_decode_gate_rpb;
    uint32_t moe_decode_down_rpb;
    int oldhip_attention_decode;
};

static ds4_rocm_runtime_config g_rocm_cfg;

static const ds4_rocm_runtime_config *cuda_runtime_config(void) {
    if (!g_rocm_cfg.initialized) {
        const char *dsv4_prequant_env =
            getenv("DS4_ROCM_DSV4_PREQUANT_DECODE");
        /*
         * DeepSeek V4 used the prequantized Q8 decode kernels before ROCm
         * GLM support landed.  They are substantially faster on gfx1151.
         * Keep GLM and --quality on the current full-F32 activation path.
         * An explicit =0 remains available as a diagnostic rollback.
         */
        g_rocm_cfg.q8_prequant_decode =
            !g_quality_mode &&
            (dsv4_prequant_env == NULL ||
             cuda_env_present(dsv4_prequant_env));
        g_rocm_cfg.disable_splitk_attn_out_low = !g_quality_mode;
        const char *shared_gate_up_fused_env =
            getenv("DS4_ROCM_SHARED_GATE_UP_FUSED_W32");
        g_rocm_cfg.disable_shared_gate_up_fused_w32 =
            shared_gate_up_fused_env == NULL
                ? !g_quality_mode
                : !cuda_env_present(shared_gate_up_fused_env);
        g_rocm_cfg.attention_output_cublas_all = !g_quality_mode;
        g_rocm_cfg.shared_down_cublas = !g_quality_mode;
        const char *glm_grouped_value_project_env =
            getenv("DS4_ROCM_GLM_GROUPED_VALUE_PROJECT");
        /*
         * The grouped batch kernel is the validated production path.  Keep
         * the environment variable as an explicit =0 correctness fallback.
         */
        g_rocm_cfg.glm_grouped_value_project =
            glm_grouped_value_project_env == NULL ||
            cuda_env_present(glm_grouped_value_project_env);
        const char *glm_grouped_qk_low_env =
            getenv("DS4_ROCM_GLM_GROUPED_QK_LOW");
        g_rocm_cfg.glm_grouped_qk_low =
            glm_grouped_qk_low_env == NULL ||
            cuda_env_present(glm_grouped_qk_low_env);
        const char *q8_decode_sharedx_64k_env =
            getenv("DS4_ROCM_Q8_DECODE_SHAREDX_64K");
        /*
         * The 64 KiB shared-input path is bit-exact on gfx1151 and falls back
         * automatically when a device cannot launch that much dynamic LDS.
         * Keep an explicit =0 diagnostic rollback.
         */
        g_rocm_cfg.q8_decode_sharedx_64k =
            q8_decode_sharedx_64k_env == NULL ||
            cuda_env_present(q8_decode_sharedx_64k_env);
        const int graph_dump_requested =
            cuda_env_present(getenv("DS4_ROCM_GRAPH_DUMP_PREFIX")) ||
            cuda_env_present(getenv("DS4_METAL_GRAPH_DUMP_PREFIX"));
        /* Graph dumps traditionally select conservative kernels so their
         * intermediate tensors are easier to inspect.  Correctness bisects
         * sometimes need the opposite: observe the exact production kernel
         * path without the diagnostic changing it. */
        const int graph_dump_noninvasive =
            cuda_env_present(getenv("DS4_ROCM_GRAPH_DUMP_NONINVASIVE"));
        g_rocm_cfg.graph_dump =
            graph_dump_requested && !graph_dump_noninvasive;
        g_rocm_cfg.q8_decode_rpb =
            cuda_rows_per_block_env_or_default(
                "DS4_ROCM_Q8_DECODE_RPB", 1u);
        g_rocm_cfg.q8_hc_decode_rpb =
            cuda_rows_per_block_env_or_default(
                "DS4_ROCM_Q8_HC_DECODE_RPB", 16u);
        g_rocm_cfg.attn_out_low_decode_rpb =
            cuda_rows_per_block_env_or_default(
                "DS4_ROCM_ATTN_OUT_LOW_DECODE_RPB", 32u);
        const char *moe_decode_rpb_env = getenv("DS4_ROCM_MOE_DECODE_RPB");
        const int moe_decode_rpb_env_present =
            moe_decode_rpb_env != NULL && moe_decode_rpb_env[0] != '\0';
        g_rocm_cfg.moe_decode_rpb =
            cuda_rows_per_block_env_or_default("DS4_ROCM_MOE_DECODE_RPB",
                                               g_quality_mode ? 8u :
                                               (g_ssd_streaming_mode ? 2u : 1u));
        g_rocm_cfg.moe_decode_gate_rpb =
            cuda_rows_per_block_env_or_default("DS4_ROCM_MOE_DECODE_GATE_RPB",
                                               (!g_quality_mode &&
                                                g_ssd_streaming_mode &&
                                                !moe_decode_rpb_env_present) ?
                                                    1u : g_rocm_cfg.moe_decode_rpb);
        g_rocm_cfg.moe_decode_down_rpb =
            cuda_rows_per_block_env_or_default("DS4_ROCM_MOE_DECODE_DOWN_RPB",
                                               (!g_quality_mode &&
                                                g_ssd_streaming_mode &&
                                                !moe_decode_rpb_env_present) ?
                                                    2u : g_rocm_cfg.moe_decode_rpb);
        g_rocm_cfg.oldhip_attention_decode = !g_quality_mode;
        g_rocm_cfg.initialized = 1;
    }
    return &g_rocm_cfg;
}

static bool cuda_q8_prequant_decode_enabled(void) {
    return !g_glm_model && cuda_runtime_config()->q8_prequant_decode;
}

static uint64_t cuda_q8_f16_cache_limit_bytes(int logical_tier) {
    if (g_cpu_moe_offload_enabled) {
        return logical_tier >= 0 &&
                       (uint32_t)logical_tier <
                           g_moe_q8_f16_cache_limit_tiers
            ? g_moe_q8_f16_cache_limit_per_tier[logical_tier]
            : 0;
    }
    if (!g_ssd_streaming_mode) return UINT64_MAX;
    const char *env = getenv("DS4_ROCM_STREAM_Q8_F16_CACHE_GB");
    if (env && env[0]) {
        char *end = NULL;
        errno = 0;
        unsigned long long gib = strtoull(env, &end, 10);
        if (end != env && *end == '\0' && errno == 0 &&
            gib <= UINT64_MAX / 1073741824ull) {
            return (uint64_t)gib * 1073741824ull;
        }
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "invalid DS4_ROCM_STREAM_Q8_F16_CACHE_GB=%s; "
                "using automatic q8 fp16 streaming cache limit\n",
                env);
    }

    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b == 0) {
        (void)cudaGetLastError();
        return 8ull * 1073741824ull;
    }
    (void)free_b;
    uint64_t limit = (uint64_t)total_b / 8ull;
    const uint64_t min_limit = 2ull * 1073741824ull;
    const uint64_t max_limit = 16ull * 1073741824ull;
    if (limit < min_limit) limit = min_limit;
    if (limit > max_limit) limit = max_limit;
    return limit;
}

static uint64_t cuda_q8_f16_cache_reserve_bytes(uint64_t total_bytes) {
    if (g_ssd_streaming_mode) {
        return cuda_stream_resident_free_reserve_bytes();
    }
    if (total_bytes >= 112ull * 1024ull * 1024ull * 1024ull) {
        return 512ull * 1048576ull;
    }

    /* The expanded Q8->F16 cache is only an acceleration path.  Keep enough
     * device memory free for cuBLAS workspaces, transient graph buffers, and
     * driver bookkeeping instead of letting optional cached weights consume the
     * last few GiB on 96 GiB cards. */
    const uint64_t min_reserve = 4096ull * 1048576ull;
    const uint64_t pct_reserve = total_bytes / 20u; /* 5% */
    return pct_reserve > min_reserve ? pct_reserve : min_reserve;
}

static void cuda_q8_f16_cache_budget_notice(
        int logical_tier,
        int physical_device,
        const char *reason,
        uint64_t request_bytes,
        uint64_t free_bytes,
        uint64_t total_bytes,
        uint64_t reserve_bytes,
        uint64_t limit_bytes) {
    if (logical_tier < 0 || logical_tier >= DS4_MAX_GPUS ||
        g_q8_f16_budget_notice_printed[logical_tier]) return;
    g_q8_f16_budget_notice_printed[logical_tier] = 1;
    if (limit_bytes != UINT64_MAX && free_bytes == 0 && total_bytes == 0 && reserve_bytes == 0) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d/device %d q8 fp16 cache %s; using q8 kernels "
                "(request=%.2f MiB cached=%.2f GiB limit=%.2f GiB)\n",
                logical_tier,
                physical_device,
                reason,
                (double)request_bytes / 1048576.0,
                (double)g_q8_f16_bytes[logical_tier] / 1073741824.0,
                (double)limit_bytes / 1073741824.0);
    } else if (limit_bytes == UINT64_MAX) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d/device %d q8 fp16 cache %s; using q8 kernels "
                "(request=%.2f MiB cached=%.2f GiB free=%.2f GiB reserve=%.2f GiB total=%.2f GiB)\n",
                logical_tier,
                physical_device,
                reason,
                (double)request_bytes / 1048576.0,
                (double)g_q8_f16_bytes[logical_tier] / 1073741824.0,
                (double)free_bytes / 1073741824.0,
                (double)reserve_bytes / 1073741824.0,
                (double)total_bytes / 1073741824.0);
    } else {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d/device %d q8 fp16 cache %s; using q8 kernels "
                "(request=%.2f MiB cached=%.2f GiB limit=%.2f GiB free=%.2f GiB reserve=%.2f GiB total=%.2f GiB)\n",
                logical_tier,
                physical_device,
                reason,
                (double)request_bytes / 1048576.0,
                (double)g_q8_f16_bytes[logical_tier] / 1073741824.0,
                (double)limit_bytes / 1073741824.0,
                (double)free_bytes / 1073741824.0,
                (double)reserve_bytes / 1073741824.0,
                (double)total_bytes / 1073741824.0);
    }
}

static int cuda_q8_f16_cache_has_budget(int logical_tier,
                                        int physical_device,
                                        uint64_t request_bytes,
                                        const char *label) {
    (void)label;
    if (logical_tier < 0 || logical_tier >= DS4_MAX_GPUS) return 0;
    const uint64_t limit =
        cuda_q8_f16_cache_limit_bytes(logical_tier);
    if (limit == 0) return 0;
    if (g_q8_f16_bytes[logical_tier] > limit ||
        request_bytes > limit - g_q8_f16_bytes[logical_tier]) {
        cuda_q8_f16_cache_budget_notice(logical_tier, physical_device,
                                        "limit reached", request_bytes,
                                        0, 0, 0, limit);
        return 0;
    }

    size_t free_b = 0;
    size_t total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "q8 fp16 cache memory query failed: %s; using q8 kernels\n",
                cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }

    const uint64_t free_bytes = (uint64_t)free_b;
    const uint64_t total_bytes = (uint64_t)total_b;
    const uint64_t reserve_bytes = cuda_q8_f16_cache_reserve_bytes(total_bytes);
    if (request_bytes > free_bytes ||
        free_bytes - request_bytes < reserve_bytes) {
        cuda_q8_f16_cache_budget_notice(logical_tier, physical_device,
                                        "budget exhausted", request_bytes,
                                        free_bytes, total_bytes,
                                        reserve_bytes, limit);
        return 0;
    }
    return 1;
}

static void cuda_q8_f16_cache_disable_after_failure(const char *what, uint64_t request_bytes) {
    int logical_tier = -1;
    int physical_device = -1;
    if (!cuda_q8_f16_active_device(&logical_tier, &physical_device, what)) {
        return;
    }
    if (!g_q8_f16_disabled_after_oom[logical_tier]) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d/device %d q8 fp16 cache disabled after %s "
                "(request=%.2f MiB cached=%.2f GiB); using q8 kernels\n",
                logical_tier,
                physical_device,
                what ? what : "allocation failure",
                (double)request_bytes / 1048576.0,
                (double)g_q8_f16_bytes[logical_tier] / 1073741824.0);
    }
    g_q8_f16_disabled_after_oom[logical_tier] = 1;
    if (!g_q8_f16_ranges[logical_tier].empty() ||
        !g_q8_f16_transpose_ranges[logical_tier].empty()) {
        (void)cudaDeviceSynchronize();
        cuda_q8_f16_cache_release_tier(logical_tier);
    }
    (void)cudaGetLastError();
}

static int cuda_q8_f16_cache_allowed_for_tier(const char *label,
                                               uint64_t in_dim,
                                               uint64_t out_dim,
                                               int logical_tier) {
    if (g_quality_mode) return 0;
    if (logical_tier < 0 || logical_tier >= DS4_MAX_GPUS ||
        g_q8_f16_disabled_after_oom[logical_tier]) return 0;
    if (g_q8_f16_disabled_for_multi_model) return 0;
    if (getenv("DS4_CUDA_NO_Q8_F16_CACHE") != NULL) return 0;
    if (!label) return 0;
    if (strstr(label, "attn_output_a") != NULL ||
        strstr(label, "attn_output_b") != NULL ||
        strstr(label, "attention_output_a") != NULL ||
        strstr(label, "attention_output_b") != NULL) {
        return 1;
    }
    if (strstr(label, "attn_q_b") != NULL) {
        return 1;
    }
    if (strstr(label, "ffn_gate_shexp") != NULL ||
        strstr(label, "ffn_up_shexp") != NULL ||
        strstr(label, "ffn_down_shexp") != NULL) {
        return 1;
    }
    return (in_dim == 4096u && out_dim == 2048u) ||
           (in_dim == 2048u && out_dim == 4096u) ||
           (in_dim == 4096u && out_dim == 1024u) ||
           (in_dim == 4096u && out_dim == 512u) ||
           (in_dim == 1024u && out_dim == 32768u);
}

static int cuda_q8_f16_cache_allowed(const char *label,
                                      uint64_t in_dim,
                                      uint64_t out_dim) {
    int logical_tier = -1;
    int physical_device = -1;
    if (!cuda_q8_f16_active_device(&logical_tier, &physical_device,
                                   "q8 fp16 cache eligibility")) {
        return 0;
    }
    (void)physical_device;
    return cuda_q8_f16_cache_allowed_for_tier(label, in_dim, out_dim,
                                               logical_tier);
}

static int cuda_q8_label_is_attention_output(const char *label) {
    return label &&
           (strstr(label, "attn_output_a") != NULL ||
            strstr(label, "attn_output_b") != NULL ||
            strstr(label, "attention_output_a") != NULL ||
            strstr(label, "attention_output_b") != NULL);
}

static int cuda_q8_f16_preload_allowed(const char *label, uint64_t in_dim, uint64_t out_dim) {
    if (cuda_q8_label_is_attention_output(label) &&
        !cuda_runtime_config()->attention_output_cublas_all) {
        return 0;
    }
    return cuda_q8_f16_cache_allowed(label, in_dim, out_dim);
}

static const __half *cuda_q8_f16_ptr(
        const void *model_map,
        uint64_t offset,
        uint64_t weight_bytes,
        uint64_t in_dim,
        uint64_t out_dim,
        const char *label) {
    int logical_tier = -1;
    int physical_device = -1;
    if (!cuda_q8_f16_active_device(&logical_tier, &physical_device,
                                   label ? label : "q8 fp16 cache")) {
        return NULL;
    }
    const cuda_q8_f16_key key = {
        model_map, offset, weight_bytes, in_dim, out_dim, physical_device,
    };
    auto &ranges = g_q8_f16_ranges[logical_tier];
    auto &by_key = g_q8_f16_by_key[logical_tier];
    auto exact = by_key.find(key);
    if (exact != by_key.end() && exact->second < ranges.size()) {
        const cuda_q8_f16_range &r = ranges[exact->second];
        if (r.logical_tier == logical_tier &&
            r.physical_device == physical_device) {
            return r.device_ptr;
        }
    }
    if (!cuda_q8_f16_cache_allowed_for_tier(label, in_dim, out_dim,
                                             logical_tier)) return NULL;

    uint64_t out_bytes = 0;
    if (in_dim == 0u || out_dim == 0u ||
        !cuda_u64_mul3_checked(in_dim, out_dim, sizeof(__half), &out_bytes)) return NULL;
    if (!cuda_q8_f16_cache_has_budget(logical_tier, physical_device,
                                      out_bytes, label)) return NULL;

    const char *q8 = cuda_model_range_ptr(model_map, offset, weight_bytes, "q8_0");
    if (!q8) return NULL;

    __half *dev = NULL;
    if (cudaSetDevice(physical_device) != cudaSuccess) {
        (void)cudaGetLastError();
        return NULL;
    }
    cudaError_t err = cudaMalloc(&dev, (size_t)out_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "q8 fp16 cache alloc failed (%.2f MiB): %s\n",
                (double)out_bytes / 1048576.0, cudaGetErrorString(err));
        cuda_q8_f16_cache_disable_after_failure("allocation failure", out_bytes);
        return NULL;
    }
    const uint64_t blocks = (in_dim + 31) / 32;
    const uint64_t n = in_dim * out_dim;
    dequant_q8_0_to_f16_kernel<<<(n + 255) / 256, 256>>>(dev,
                                                          (const unsigned char *)q8,
                                                          in_dim,
                                                          out_dim,
                                                          blocks);
    if (!cuda_ok(cudaGetLastError(), "q8 fp16 dequant launch")) {
        (void)cudaFree(dev);
        cuda_q8_f16_cache_disable_after_failure("dequant launch failure", out_bytes);
        return NULL;
    }
    ranges.push_back({model_map, offset, weight_bytes, in_dim, out_dim, dev,
                      logical_tier, physical_device});
    by_key[key] = ranges.size() - 1u;
    g_q8_f16_bytes[logical_tier] += out_bytes;
    return dev;
}

static const __half *cuda_q8_f16_transpose_ptr(
        const void *model_map,
        uint64_t offset,
        uint64_t weight_bytes,
        uint64_t in_dim,
        uint64_t out_dim,
        const char *label) {
    int logical_tier = -1;
    int physical_device = -1;
    if (!cuda_q8_f16_active_device(
            &logical_tier, &physical_device,
            label ? label : "q8 fp16 transpose cache")) {
        return NULL;
    }
    const cuda_q8_f16_key key = {
        model_map, offset, weight_bytes, in_dim, out_dim, physical_device,
    };
    auto &ranges = g_q8_f16_transpose_ranges[logical_tier];
    auto &by_key = g_q8_f16_transpose_by_key[logical_tier];
    auto exact = by_key.find(key);
    if (exact != by_key.end() && exact->second < ranges.size()) {
        const cuda_q8_f16_transpose_range &r = ranges[exact->second];
        if (r.logical_tier == logical_tier &&
            r.physical_device == physical_device) {
            return r.device_ptr;
        }
    }
    if (!cuda_q8_f16_cache_allowed_for_tier(label, in_dim, out_dim,
                                             logical_tier)) return NULL;
    uint64_t out_bytes = 0;
    if (in_dim == 0u || out_dim == 0u ||
        !cuda_u64_mul3_checked(in_dim, out_dim, sizeof(__half), &out_bytes)) return NULL;
    if (!cuda_q8_f16_cache_has_budget(logical_tier, physical_device,
                                      out_bytes, label)) return NULL;
    const char *q8 = cuda_model_range_ptr(model_map, offset, weight_bytes, "q8_0");
    if (!q8) return NULL;
    __half *dev = NULL;
    if (cudaSetDevice(physical_device) != cudaSuccess) {
        (void)cudaGetLastError();
        return NULL;
    }
    cudaError_t err = cudaMalloc(&dev, (size_t)out_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "q8 fp16 transpose cache alloc failed (%.2f MiB): %s\n",
                (double)out_bytes / 1048576.0, cudaGetErrorString(err));
        cuda_q8_f16_cache_disable_after_failure("transpose allocation failure", out_bytes);
        return NULL;
    }
    const uint64_t blocks = (in_dim + 31u) / 32u;
    const uint64_t n = in_dim * out_dim;
    dequant_q8_0_to_f16_transpose_kernel<<<(n + 255u) / 256u, 256>>>(dev,
                                                                     (const unsigned char *)q8,
                                                                     in_dim,
                                                                     out_dim,
                                                                     blocks);
    if (!cuda_ok(cudaGetLastError(), "q8 fp16 transpose dequant launch")) {
        (void)cudaFree(dev);
        cuda_q8_f16_cache_disable_after_failure("transpose launch failure", out_bytes);
        return NULL;
    }
    ranges.push_back({model_map, offset, weight_bytes, in_dim, out_dim, dev,
                      logical_tier, physical_device});
    by_key[key] = ranges.size() - 1u;
    g_q8_f16_bytes[logical_tier] += out_bytes;
    return dev;
}

static uint32_t cuda_prefill_warmup_tokens(void) {
    uint32_t n_tok = 2048u;
    const char *chunk_env = getenv("DS4_METAL_PREFILL_CHUNK");
    if (chunk_env && chunk_env[0]) {
        char *end = NULL;
        unsigned long long v = strtoull(chunk_env, &end, 10);
        if (end != chunk_env && *end == '\0' && v > 0 && v <= 4096u) n_tok = (uint32_t)v;
    }
    return n_tok;
}

static void cuda_q8_f16_warmup_attention_output_a_gemm(const __half *out_a_f16,
                                                       uint64_t group_dim,
                                                       uint64_t rank,
                                                       uint32_t n_groups) {
    static int warmed = 0;
    if (warmed || !g_cublas_ready || !out_a_f16 || group_dim == 0 || rank == 0 || n_groups == 0) return;
    const ds4_rocm_runtime_config *cfg = cuda_runtime_config();
    if (!cfg->attention_output_cublas_all) return;
    warmed = 1;
    const uint32_t n_tok = cuda_prefill_warmup_tokens();
    const uint64_t heads_h_count = (uint64_t)n_groups * n_tok * group_dim;
    const uint64_t low_h_count = (uint64_t)n_groups * n_tok * rank;
    const uint64_t heads_h_bytes = heads_h_count * sizeof(__half);
    const uint64_t low_h_off = (heads_h_bytes + 255ull) & ~255ull;
    if (low_h_count > (UINT64_MAX - low_h_off) / sizeof(__half)) return;
    void *tmp = cuda_tmp_alloc(low_h_off + low_h_count * sizeof(__half), "attention output a warmup");
    if (!tmp) return;
    __half *heads_h = (__half *)tmp;
    __half *low_h = (__half *)((char *)tmp + low_h_off);
    if (cudaMemset(heads_h, 0, (size_t)heads_h_bytes) != cudaSuccess) return;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmStridedBatchedEx(g_cublas,
                                                   CUBLAS_OP_T,
                                                   CUBLAS_OP_N,
                                                   (int)rank,
                                                   (int)n_tok,
                                                   (int)group_dim,
                                                   &alpha,
                                                   out_a_f16,
                                                   CUDA_R_16F,
                                                   (int)group_dim,
                                                   (long long)rank * (long long)group_dim,
                                                   heads_h,
                                                   CUDA_R_16F,
                                                   (int)group_dim,
                                                   (long long)n_tok * (long long)group_dim,
                                                   &beta,
                                                   low_h,
                                                   CUDA_R_16F,
                                                   (int)(n_groups * rank),
                                                   (long long)rank,
                                                   (int)n_groups,
                                                   CUBLAS_COMPUTE_32F,
                                                   CUBLAS_GEMM_DEFAULT);
    if (st == CUBLAS_STATUS_SUCCESS) (void)cudaDeviceSynchronize();
}

static void cuda_q8_f16_warmup_attention_output_b_gemm(const __half *out_b_f16_t,
                                                       uint64_t low_dim,
                                                       uint64_t out_dim) {
    static int warmed = 0;
    if (warmed || !g_cublas_ready || !out_b_f16_t || low_dim == 0 || out_dim == 0) return;
    if (!cuda_runtime_config()->attention_output_cublas_all) return;
    warmed = 1;
    const uint32_t n_tok = cuda_prefill_warmup_tokens();
    const uint64_t low_h_count = (uint64_t)n_tok * low_dim;
    const uint64_t out_count = (uint64_t)n_tok * out_dim;
    const uint64_t low_h_bytes = low_h_count * sizeof(__half);
    const uint64_t out_off = (low_h_bytes + 255ull) & ~255ull;
    if (out_count > (UINT64_MAX - out_off) / sizeof(float)) return;
    void *tmp = cuda_tmp_alloc(out_off + out_count * sizeof(float), "attention output b warmup");
    if (!tmp) return;
    __half *low_h = (__half *)tmp;
    float *out = (float *)((char *)tmp + out_off);
    if (cudaMemset(low_h, 0, (size_t)low_h_bytes) != cudaSuccess) return;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(g_cublas,
                                     CUBLAS_OP_N,
                                     CUBLAS_OP_N,
                                     (int)out_dim,
                                     (int)n_tok,
                                     (int)low_dim,
                                     &alpha,
                                     out_b_f16_t,
                                     CUDA_R_16F,
                                     (int)out_dim,
                                     low_h,
                                     CUDA_R_16F,
                                     (int)low_dim,
                                     &beta,
                                     out,
                                     CUDA_R_32F,
                                     (int)out_dim,
                                     CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT);
    if (st == CUBLAS_STATUS_SUCCESS) (void)cudaDeviceSynchronize();
}

static int cuda_ok(cudaError_t err, const char *what) {
    if (err == cudaSuccess) return 1;
    fprintf(stderr, DS4_GPU_LOG_PREFIX "%s failed: %s\n", what, cudaGetErrorString(err));
    return 0;
}

static double cuda_wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static int cuda_model_load_progress_enabled(void) {
    return 1;
}

static void cuda_model_load_progress_reset(void) {
    g_model_load_progress_next = 0;
    g_model_load_progress_last = 0.0;
    g_model_load_progress_started = 0;
    g_model_load_progress_tty = 0;
}

static void cuda_model_load_progress_note(uint64_t cached_bytes) {
    if (!cuda_model_load_progress_enabled()) return;

    const double now = cuda_wall_sec();
    if (!g_model_load_progress_started) {
        g_model_load_progress_started = 1;
        g_model_load_progress_tty = isatty(STDERR_FILENO) != 0;
        g_model_load_progress_next = (g_model_load_progress_tty ? 2ull : 16ull) *
                                     1024ull * 1024ull * 1024ull;
        g_model_load_progress_last = now;
        if (g_model_load_progress_tty) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "loading model tensors into device cache: 0.00 GiB");
        } else {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "loading model tensors into device cache\n");
        }
    }

    if (cached_bytes < g_model_load_progress_next &&
        now - g_model_load_progress_last < (g_model_load_progress_tty ? 2.0 : 10.0)) {
        return;
    }

    if (g_model_load_progress_tty) {
        fprintf(stderr, "\r" DS4_GPU_LOG_PREFIX "loading model tensors into device cache: %.2f GiB",
                (double)cached_bytes / 1073741824.0);
    } else {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "loading model tensors %.2f GiB cached\n",
                (double)cached_bytes / 1073741824.0);
    }
    fflush(stderr);
    g_model_load_progress_last = now;
    const uint64_t step = (g_model_load_progress_tty ? 2ull : 16ull) *
                          1024ull * 1024ull * 1024ull;
    while (g_model_load_progress_next <= cached_bytes) {
        g_model_load_progress_next += step;
    }
}

static uint64_t cuda_model_copy_chunk_bytes(void) {
    return 64ull * 1048576ull;
}

static void cuda_model_discard_source_pages(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes) {
#if defined(POSIX_MADV_DONTNEED)
    if (!model_map || bytes == 0 || offset > model_size) return;
    if (bytes > model_size - offset) bytes = model_size - offset;
    const long page_sz_l = sysconf(_SC_PAGESIZE);
    const uint64_t page_sz = page_sz_l > 0 ? (uint64_t)page_sz_l : 4096u;
    const uintptr_t h0 = (uintptr_t)((const char *)model_map + offset);
    const uintptr_t h1 = h0 + bytes;
    const uintptr_t p0 = h0 & ~(uintptr_t)(page_sz - 1u);
    const uintptr_t p1 = (h1 + page_sz - 1u) & ~(uintptr_t)(page_sz - 1u);
    if (p1 > p0) (void)posix_madvise((void *)p0, (size_t)(p1 - p0), POSIX_MADV_DONTNEED);
#else
    (void)model_map;
    (void)model_size;
    (void)offset;
    (void)bytes;
#endif
}

static void cuda_model_drop_file_pages(uint64_t offset, uint64_t bytes) {
#if defined(POSIX_FADV_DONTNEED)
    if (g_model_fd < 0 || bytes == 0) return;
    (void)posix_fadvise(g_model_fd, (off_t)offset, (off_t)bytes, POSIX_FADV_DONTNEED);
#else
    (void)offset;
    (void)bytes;
#endif
}

static uint64_t cuda_round_down(uint64_t v, uint64_t align) {
    if (align <= 1) return v;
    return (v / align) * align;
}

static uint64_t cuda_round_up(uint64_t v, uint64_t align) {
    if (align <= 1) return v;
    const uint64_t rem = v % align;
    return rem == 0 ? v : v + (align - rem);
}

static void *cuda_align_ptr(void *ptr, uint64_t align) {
    if (align <= 1) return ptr;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t a = (uintptr_t)align;
    return (void *)(((p + a - 1u) / a) * a);
}

static int cuda_model_stage_pool_alloc(uint64_t bytes) {
    if (g_model_stage_bytes >= bytes) return 1;
    for (size_t i = 0; i < 4; i++) {
        if (g_model_stage_event[i]) {
            (void)cudaEventDestroy(g_model_stage_event[i]);
            g_model_stage_event[i] = NULL;
        }
        if (g_model_stage_raw[i]) {
            (void)cudaFreeHost(g_model_stage_raw[i]);
            g_model_stage_raw[i] = NULL;
            g_model_stage[i] = NULL;
        }
    }
    g_model_stage_bytes = 0;
    if (!g_model_upload_stream) {
        cudaError_t err = cudaStreamCreateWithFlags(&g_model_upload_stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model upload stream creation failed: %s\n", cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
    }
    uint64_t alloc_bytes = bytes;
    if (g_model_direct_align > 1u) {
        const uint64_t pad = g_model_direct_align - 1u;
        if (alloc_bytes > UINT64_MAX - pad) return 0;
        alloc_bytes += pad;
    }
    if (alloc_bytes > (uint64_t)SIZE_MAX) return 0;
    for (size_t i = 0; i < 4; i++) {
        cudaError_t err = cudaMallocHost(&g_model_stage_raw[i], (size_t)alloc_bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "pinned model staging allocation failed: %s\n", cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        g_model_stage[i] = cuda_align_ptr(g_model_stage_raw[i], g_model_direct_align);
        err = cudaEventCreateWithFlags(&g_model_stage_event[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model staging event creation failed: %s\n", cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
    }
    g_model_stage_bytes = bytes;
    return 1;
}

static int cuda_pread_full(int fd, void *buf, uint64_t bytes, uint64_t offset) {
    uint64_t done = 0;
    while (done < bytes) {
        const size_t n_req = (bytes - done > (uint64_t)SSIZE_MAX) ? (size_t)SSIZE_MAX : (size_t)(bytes - done);
        ssize_t n = pread(fd, (char *)buf + done, n_req, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        done += (uint64_t)n;
    }
    return 1;
}

static int cuda_model_stage_read(void *stage, uint64_t stage_bytes,
                                 uint64_t offset, uint64_t bytes,
                                 const char **payload) {
    *payload = (const char *)stage;
#if defined(__linux__) && defined(O_DIRECT)
    if (g_model_direct_fd >= 0 && g_model_direct_align > 1 && g_model_file_size != 0) {
        const uint64_t aligned_off = cuda_round_down(offset, g_model_direct_align);
        const uint64_t delta = offset - aligned_off;
        uint64_t read_size = cuda_round_up(delta + bytes, g_model_direct_align);
        if (aligned_off <= g_model_file_size &&
            read_size <= stage_bytes &&
            read_size <= g_model_file_size - aligned_off) {
            const int saved_errno = errno;
            errno = 0;
            if (cuda_pread_full(g_model_direct_fd, stage, read_size, aligned_off)) {
                *payload = (const char *)stage + delta;
                errno = saved_errno;
                return 1;
            }
            const int direct_errno = errno;
            if (direct_errno == EINVAL || direct_errno == EFAULT || direct_errno == ENOTSUP || direct_errno == EOPNOTSUPP) {
                (void)close(g_model_direct_fd);
                g_model_direct_fd = -1;
                g_model_direct_align = 1;
            }
            errno = direct_errno;
        }
    }
#else
    (void)stage_bytes;
#endif
    return cuda_pread_full(g_model_fd, stage, bytes, offset);
}

static uint64_t cuda_model_cache_limit_bytes(void) {
    if (!g_ssd_streaming_mode) return UINT64_MAX;
    const char *env = getenv("DS4_ROCM_STREAM_MODEL_CACHE_GB");
    if (env && env[0]) {
        char *end = NULL;
        errno = 0;
        unsigned long long gib = strtoull(env, &end, 10);
        if (end != env && *end == '\0' && errno == 0 && gib != 0 &&
            gib <= UINT64_MAX / 1073741824ull) {
            return (uint64_t)gib * 1073741824ull;
        }
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX "invalid DS4_ROCM_STREAM_MODEL_CACHE_GB=%s; "
                "using automatic streaming model span cache limit\n",
                env);
    }

    size_t free_b = 0;
    size_t total_b = 0;
    const uint64_t fallback = 32ull * 1073741824ull;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b == 0) {
        (void)cudaGetLastError();
        return fallback;
    }
    (void)free_b;
    uint64_t limit = (uint64_t)total_b / 3ull;
    const uint64_t min_limit = 8ull * 1073741824ull;
    const uint64_t max_limit = 48ull * 1073741824ull;
    if (limit < min_limit) limit = min_limit;
    if (limit > max_limit) limit = max_limit;
    return limit;
}

static int cuda_stream_model_cache_prepare_memory(
        uint64_t request_bytes,
        const char *what) {
    if (!g_ssd_streaming_mode || request_bytes == 0) {
        return 1;
    }
    int logical_tier = -1;
    int physical_device = -1;
    if (!cuda_q8_f16_active_device(&logical_tier, &physical_device, what)) {
        return 0;
    }
    if (g_q8_f16_bytes[logical_tier] == 0) return 1;

    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return 1;
    }
    (void)total_b;
    const uint64_t reserve = cuda_stream_resident_free_reserve_bytes();
    const uint64_t free_bytes = (uint64_t)free_b;
    if (free_bytes >= reserve && request_bytes <= free_bytes - reserve) {
        return 1;
    }

    if (!cuda_ok(cudaDeviceSynchronize(),
                 "streaming model cache q8 fp16 release sync")) {
        return 0;
    }
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX
            "tier %d/device %d releasing %.2f GiB q8 fp16 cache for %s "
            "(request=%.2f GiB free=%.2f GiB reserve=%.2f GiB)\n",
            logical_tier,
            physical_device,
            (double)g_q8_f16_bytes[logical_tier] / 1073741824.0,
            what ? what : "streaming model spans",
            (double)request_bytes / 1073741824.0,
            (double)free_bytes / 1073741824.0,
            (double)reserve / 1073741824.0);
    if (!cuda_q8_f16_cache_release_tier(logical_tier)) return 0;
    g_q8_f16_budget_notice_printed[logical_tier] = 0;
    return 1;
}

static uint64_t cuda_model_arena_chunk_bytes(uint64_t need) {
    const uint64_t default_bytes = 1792ull * 1048576ull;
    /*
     * Two allocations larger than half the default arena can never share it.
     * Allocate those spans tightly for DeepSeek instead of stranding the
     * remainder of every arena.  This matters for Q4 expert spans (1152 MiB),
     * where the default policy otherwise wastes 640 MiB per tensor span.
     *
     * Keep GLM on its existing allocation policy.
     */
    if (!g_glm_model && need > default_bytes / 2u) return need;

    uint64_t bytes = default_bytes;
    if (bytes < need) {
        const uint64_t align = 256ull * 1048576ull;
        bytes = (need + align - 1u) & ~(align - 1u);
    }
    return bytes;
}

static char *cuda_model_arena_alloc(uint64_t bytes, const char *what) {
    if (bytes == 0) return NULL;
    if (g_model_cache_full) return NULL;
    const uint64_t align = 256u;
    const uint64_t aligned = (bytes + align - 1u) & ~(align - 1u);

    for (cuda_model_arena &a : g_model_arenas) {
        const uint64_t used = (a.used + align - 1u) & ~(align - 1u);
        if (used <= a.bytes && aligned <= a.bytes - used) {
            char *ptr = a.device_ptr + used;
            a.used = used + aligned;
            return ptr;
        }
    }

    const uint64_t limit = cuda_model_cache_limit_bytes();
    if (g_model_range_bytes > limit || aligned > limit - g_model_range_bytes) return NULL;

    const uint64_t chunk = cuda_model_arena_chunk_bytes(aligned);
    void *dev = NULL;
    cudaError_t err = cudaMalloc(&dev, (size_t)chunk);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        uint64_t fallback = chunk / 2u;
        while (fallback >= aligned) {
            err = cudaMalloc(&dev, (size_t)fallback);
            if (err == cudaSuccess) break;
            (void)cudaGetLastError();
            fallback /= 2u;
        }
        if (err != cudaSuccess) {
            err = cudaMalloc(&dev, (size_t)aligned);
            if (err != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX "model arena alloc failed for %s "
                        "(%.2f MiB request): %s\n",
                        what ? what : "weights",
                        (double)aligned / 1048576.0,
                        cudaGetErrorString(err));
                (void)cudaGetLastError();
                g_model_cache_full = 1;
                return NULL;
            }
            fallback = aligned;
        }
        g_model_arenas.push_back({(char *)dev, fallback, aligned});
        return (char *)dev;
    }
    g_model_arenas.push_back({(char *)dev, chunk, aligned});
    return (char *)dev;
}

static const char *cuda_model_range_ptr_from_fd(
        const void *model_map,
        uint64_t offset,
        uint64_t bytes,
        const char *what) {
    if (g_model_fd < 0 || bytes == 0) return NULL;
    if (g_model_fd_host_base != NULL && model_map != g_model_fd_host_base) return NULL;
    const uint64_t limit = cuda_model_cache_limit_bytes();
    if (g_model_range_bytes > limit || bytes > limit - g_model_range_bytes) {
        if (g_ssd_streaming_mode) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming model cache limit prevents "
                    "loading %s range %.2f MiB; refusing host-pointer fallback\n",
                    what ? what : "weights",
                    (double)bytes / 1048576.0);
            return NULL;
        }
        return cuda_model_ptr(model_map, offset);
    }

    const uint64_t chunk = cuda_model_copy_chunk_bytes();
    const uint64_t stage_bytes =
        chunk + (g_model_direct_align > 1 ? g_model_direct_align : 1);
    if (!cuda_model_stage_pool_alloc(stage_bytes)) return NULL;

    char *dev = cuda_model_arena_alloc(bytes, what);
    if (!dev) {
        if (g_ssd_streaming_mode) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming model cache allocation failed "
                    "for %s range %.2f MiB; refusing host-pointer fallback\n",
                    what ? what : "weights",
                    (double)bytes / 1048576.0);
            return NULL;
        }
        return cuda_model_ptr(model_map, offset);
    }
    cudaError_t err = cudaSuccess;

    uint64_t copied = 0;
    uint64_t chunk_idx = 0;
    while (copied < bytes) {
        const uint64_t n = (bytes - copied < chunk) ? (bytes - copied) : chunk;
        const uint64_t bi = chunk_idx % 4u;
        if (chunk_idx >= 4u) {
            err = cudaEventSynchronize(g_model_stage_event[bi]);
            if (err != cudaSuccess) {
                fprintf(stderr, DS4_GPU_LOG_PREFIX "model staging wait failed for %s: %s\n",
                        what ? what : "weights", cudaGetErrorString(err));
                (void)cudaGetLastError();
                return NULL;
            }
        }
        const char *payload = NULL;
        if (!cuda_model_stage_read(g_model_stage[bi], g_model_stage_bytes,
                                   offset + copied, n, &payload)) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model range read failed for %s at %.2f MiB: %s\n",
                    what ? what : "weights",
                    (double)copied / 1048576.0,
                    strerror(errno));
            return NULL;
        }
        err = cudaMemcpyAsync(dev + copied, payload, (size_t)n,
                              cudaMemcpyHostToDevice, g_model_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model range copy failed for %s at %.2f MiB: %s\n",
                    what ? what : "weights",
                    (double)copied / 1048576.0,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return NULL;
        }
        err = cudaEventRecord(g_model_stage_event[bi], g_model_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model staging record failed for %s: %s\n",
                    what ? what : "weights", cudaGetErrorString(err));
            (void)cudaGetLastError();
            return NULL;
        }
        cuda_model_drop_file_pages(offset + copied, n);
        cuda_model_discard_source_pages(model_map, g_model_registered_size, offset + copied, n);
        copied += n;
        cuda_model_load_progress_note(g_model_range_bytes + copied);
        chunk_idx++;
    }
    err = cudaStreamSynchronize(g_model_upload_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "model range upload sync failed for %s: %s\n",
                what ? what : "weights", cudaGetErrorString(err));
        (void)cudaGetLastError();
        return NULL;
    }

    g_model_ranges.push_back({model_map, offset, bytes, dev, NULL, NULL, 0, 0, 1});
    g_model_range_by_offset[offset] = g_model_ranges.size() - 1u;
    g_model_range_bytes += bytes;
    cuda_model_load_progress_note(g_model_range_bytes);
    return (const char *)dev;
}

static int cuda_model_copy_chunked(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size) {
    if (!model_map || model_size == 0 || map_offset > model_size || map_size > model_size - map_offset) return 0;
    if (map_size == 0) return 0;
    if (cuda_model_image_range_ptr(model_map, map_offset, map_size)) return 1;

    void *dev = NULL;
    const double t0 = cuda_wall_sec();
    cudaError_t err = cudaMalloc(&dev, (size_t)map_size);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "model allocation skipped: %s\n", cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }

    fprintf(stderr, DS4_GPU_LOG_PREFIX "chunk-copying %.2f GiB model image\n",
            (double)map_size / 1073741824.0);

    const uint64_t chunk = cuda_model_copy_chunk_bytes();
    const uint64_t stage_bytes = chunk + (g_model_direct_align > 1 ? g_model_direct_align : 1);
    if (!cuda_model_stage_pool_alloc(stage_bytes)) {
        (void)cudaFree(dev);
        return 0;
    }

    uint64_t copied = 0;
    uint64_t chunk_idx = 0;
    while (copied < map_size) {
        const uint64_t n = (map_size - copied < chunk) ? (map_size - copied) : chunk;
        const uint64_t bi = chunk_idx % 4u;
        if (chunk_idx >= 4u) {
            err = cudaEventSynchronize(g_model_stage_event[bi]);
            if (err != cudaSuccess) {
                fprintf(stderr, DS4_GPU_LOG_PREFIX "model staging wait failed: %s\n", cudaGetErrorString(err));
                (void)cudaFree(dev);
                (void)cudaGetLastError();
                return 0;
            }
        }
        const char *payload = NULL;
        if (!cuda_model_stage_read(g_model_stage[bi], g_model_stage_bytes,
                                   map_offset + copied, n, &payload)) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model staged read failed at %.2f GiB: %s\n",
                    (double)copied / 1073741824.0, strerror(errno));
            (void)cudaFree(dev);
            return 0;
        }
        err = cudaMemcpyAsync((char *)dev + copied, payload, (size_t)n,
                              cudaMemcpyHostToDevice, g_model_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model chunk copy failed at %.2f GiB: %s\n",
                    (double)copied / 1073741824.0, cudaGetErrorString(err));
            (void)cudaFree(dev);
            (void)cudaGetLastError();
            return 0;
        }
        err = cudaEventRecord(g_model_stage_event[bi], g_model_upload_stream);
        if (err != cudaSuccess) {
            fprintf(stderr, DS4_GPU_LOG_PREFIX "model staging record failed: %s\n", cudaGetErrorString(err));
            (void)cudaFree(dev);
            (void)cudaGetLastError();
            return 0;
        }
        cuda_model_drop_file_pages(map_offset + copied, n);
        cuda_model_discard_source_pages(model_map, model_size,
                                        map_offset + copied, n);
        copied += n;
        chunk_idx++;
        cuda_model_load_progress_note(copied);
    }
    err = cudaStreamSynchronize(g_model_upload_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "model upload sync failed: %s\n", cudaGetErrorString(err));
        (void)cudaFree(dev);
        (void)cudaGetLastError();
        return 0;
    }
    g_model_images.push_back({model_map, map_size, (char *)dev, map_offset});
    g_model_host_base = model_map;
    /* Sparse layer slices may create several disjoint device images, so no
     * single base pointer can represent this model. Tensor lookups scan the
     * image table and subtract each image's file offset. */
    g_model_device_base = NULL;
    g_model_registered_size = model_size;
    g_model_device_owned = 1;
    const double t1 = cuda_wall_sec();
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX "model chunk copy complete in %.3fs (%.2f GiB tensors)\n",
            t1 - t0,
            (double)map_size / 1073741824.0);
    return 1;
}

static void cuda_model_range_release_ranges_only(void) {
    for (const cuda_model_range &r : g_model_ranges) {
        if (r.host_registered && r.registered_base) {
            (void)cudaHostUnregister(r.registered_base);
        } else if (r.device_ptr && !r.arena_allocated) {
            (void)cudaFree(r.device_ptr);
        }
    }
    for (const cuda_model_arena &a : g_model_arenas) {
        if (a.device_ptr) (void)cudaFree(a.device_ptr);
    }
    g_model_arenas.clear();
    g_model_ranges.clear();
    g_model_range_by_offset.clear();
    g_model_range_bytes = 0;
    g_model_cache_full = 0;
}

static void cuda_model_range_release_all(void) {
    cuda_model_range_release_ranges_only();
    g_stream_selected_cache.loaded = 0;
    cuda_stream_resident_cache_release();
    cuda_model_load_progress_reset();
}

static int cublas_ok(cublasStatus_t st, const char *what) {
    if (st == CUBLAS_STATUS_SUCCESS) return 1;
    fprintf(stderr, "ds4: " DS4_GPU_BLAS_NAME " %s failed: status %d\n", what, (int)st);
    return 0;
}

static cublasMath_t ds4_rocm_blas_math_mode_for_quality(int quality_mode) {
#if DS4_ROCM_RDNA2
    (void)quality_mode;
    /* gfx10 has no TF32 tensor-op mode.  hipBLAS may ignore the request, but
     * selecting the default mode avoids an unsupported architecture hint. */
    return CUBLAS_DEFAULT_MATH;
#else
    return quality_mode
        ? CUBLAS_DEFAULT_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
#endif
}

static cublasMath_t ds4_rocm_blas_math_mode(void) {
    return ds4_rocm_blas_math_mode_for_quality(g_quality_mode);
}

static int ds4_rocm_arch_matches(const char *runtime_arch) {
    const char *compiled_arch = DS4_ROCM_ARCH_NAME;
    if (!runtime_arch || strncmp(compiled_arch, "gfx", 3) != 0) return 0;
    const size_t n = strlen(compiled_arch);
    return strncmp(runtime_arch, compiled_arch, n) == 0 &&
           (runtime_arch[n] == '\0' || runtime_arch[n] == ':');
}


extern "C" int ds4_rocm_activate_device_context(int logical_tier) {
    if (logical_tier < 0 || logical_tier >= g_n_gpus ||
        !g_gpu[logical_tier].cublas_ready || !g_gpu[logical_tier].cublas) {
        return 0;
    }
    if (!cuda_ok(cudaSetDevice(g_gpu[logical_tier].device_id),
                 "activate device context")) {
        return 0;
    }
    g_current_logical_tier = logical_tier;
    g_cublas = (cublasHandle_t)g_gpu[logical_tier].cublas;
    g_cublas_ready = 1;
    return 1;
}

extern "C" int ds4_gpu_rocm_reserve_tmp_scratch_all_tiers(uint64_t bytes) {
    if (bytes == 0u || bytes > SIZE_MAX || g_n_gpus <= 0 ||
        g_n_gpus > DS4_MAX_GPUS) {
        return 0;
    }

    int saved_physical = -1;
    if (!cuda_ok(cudaGetDevice(&saved_physical),
                 "get device before prefill scratch reserve")) {
        return 0;
    }
    int restore_tier = -1;
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (g_gpu[tier].device_id == saved_physical) {
            restore_tier = tier;
            break;
        }
    }

    int ok = 1;
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (!ds4_rocm_activate_device_context(tier) ||
            !cuda_tmp_alloc(bytes, "configured prefill reserve")) {
            ok = 0;
            break;
        }
    }

    /* Restore both the physical device and the active hipBLAS handle.  A
     * caller may reserve while a graph is already parked on a nonzero tier. */
    if (restore_tier >= 0) {
        if (!ds4_rocm_activate_device_context(restore_tier)) ok = 0;
    } else {
        if (!cuda_ok(cudaSetDevice(saved_physical),
                     "restore device after prefill scratch reserve")) {
            ok = 0;
        }
        /* The restored HIP device is not part of this logical configuration,
         * so no per-tier BLAS handle can honestly remain active. */
        g_current_logical_tier = -1;
        g_cublas = NULL;
        g_cublas_ready = 0;
    }
    return ok;
}

extern "C" int ds4_gpu_rocm_tmp_scratch_debug(
        int logical_tier,
        uint64_t *reserved_bytes,
        int *physical_device,
        void **device_ptr) {
    if (logical_tier < 0 || logical_tier >= g_n_gpus ||
        !reserved_bytes || !physical_device || !device_ptr) {
        return 0;
    }
    *physical_device = g_gpu[logical_tier].device_id;
    if (g_n_gpus > 1) {
        *reserved_bytes = g_gpu[logical_tier].scratch_bytes;
        *device_ptr = g_gpu[logical_tier].scratch;
    } else {
        *reserved_bytes = g_cuda_tmp_bytes;
        *device_ptr = g_cuda_tmp;
    }
    return 1;
}

/* The public tensor-free ABI is void and many in-place descriptors live on
 * caller stacks.  If HIP cannot release an owned pointer immediately, move
 * the ownership record here before the caller descriptor disappears.  Core
 * cleanup drains this registry while every physical context is still alive. */
extern "C" int ds4_rocm_defer_tensor_owner(
        void *ptr, uint64_t bytes, int logical_tier, int physical_device) {
    if (!ptr || bytes == 0 || logical_tier < 0 ||
        logical_tier >= g_n_gpus || logical_tier >= DS4_MAX_GPUS ||
        physical_device < 0 || bytes > SIZE_MAX ||
        g_gpu[logical_tier].device_id != physical_device) {
        return 0;
    }
    int ok = 1;
    pthread_mutex_lock(&g_deferred_tensor_mutex);
    for (const rocm_deferred_tensor_owner &owner :
         g_deferred_tensor_owners) {
        if (owner.ptr == ptr && owner.physical_device == physical_device) {
            pthread_mutex_unlock(&g_deferred_tensor_mutex);
            return 0;
        }
    }
    try {
        g_deferred_tensor_owners.push_back(
                {ptr, bytes, logical_tier, physical_device});
    } catch (...) {
        ok = 0;
    }
    pthread_mutex_unlock(&g_deferred_tensor_mutex);
    if (ok) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "deferred tier %d tensor owner %p (%.2f MiB) for checked "
                "backend cleanup\n",
                logical_tier, ptr, (double)bytes / 1048576.0);
    }
    return ok;
}

static int rocm_deferred_tensor_owners_release_all(void) {
    pthread_mutex_lock(&g_deferred_tensor_mutex);
    if (g_deferred_tensor_owners.empty()) {
        pthread_mutex_unlock(&g_deferred_tensor_mutex);
        return 1;
    }
    int previous = -1;
    (void)cudaGetDevice(&previous);
    uint64_t deferred_by_tier[DS4_MAX_GPUS] = {};
    for (const rocm_deferred_tensor_owner &owner :
         g_deferred_tensor_owners) {
        if (owner.logical_tier < 0 || owner.logical_tier >= g_n_gpus ||
            g_gpu[owner.logical_tier].device_id != owner.physical_device ||
            owner.bytes > UINT64_MAX -
                deferred_by_tier[owner.logical_tier] ||
            cudaSetDevice(owner.physical_device) != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "deferred tensor owner preflight failed for tier %d/"
                    "device %d; retaining every deferred owner\n",
                    owner.logical_tier, owner.physical_device);
            if (previous >= 0) (void)cudaSetDevice(previous);
            pthread_mutex_unlock(&g_deferred_tensor_mutex);
            return 0;
        }
        deferred_by_tier[owner.logical_tier] += owner.bytes;
    }
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (deferred_by_tier[tier] > g_gpu[tier].used_bytes) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "deferred tensor accounting exceeds tier %d usage; "
                    "retaining every deferred owner\n",
                    tier);
            if (previous >= 0) (void)cudaSetDevice(previous);
            pthread_mutex_unlock(&g_deferred_tensor_mutex);
            return 0;
        }
    }
    for (int tier = 0; tier < g_n_gpus; tier++) {
        int has_owner = 0;
        for (const rocm_deferred_tensor_owner &owner :
             g_deferred_tensor_owners) {
            if (owner.logical_tier == tier) {
                has_owner = 1;
                break;
            }
        }
        if (has_owner &&
            (cudaSetDevice(g_gpu[tier].device_id) != cudaSuccess ||
             cudaDeviceSynchronize() != cudaSuccess)) {
            (void)cudaGetLastError();
            if (previous >= 0) (void)cudaSetDevice(previous);
            pthread_mutex_unlock(&g_deferred_tensor_mutex);
            return 0;
        }
    }

    int ok = 1;
    std::vector<rocm_deferred_tensor_owner> retained;
    try {
        retained.reserve(g_deferred_tensor_owners.size());
    } catch (...) {
        if (previous >= 0) (void)cudaSetDevice(previous);
        pthread_mutex_unlock(&g_deferred_tensor_mutex);
        return 0;
    }
    for (const rocm_deferred_tensor_owner &owner :
         g_deferred_tensor_owners) {
        if (cudaSetDevice(owner.physical_device) != cudaSuccess) {
            (void)cudaGetLastError();
            retained.push_back(owner);
            ok = 0;
            continue;
        }
        const cudaError_t err = cudaFree(owner.ptr);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "deferred tensor free failed for tier %d/device %d "
                    "pointer %p: %s; retaining owner\n",
                    owner.logical_tier, owner.physical_device, owner.ptr,
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            retained.push_back(owner);
            ok = 0;
            continue;
        }
        g_gpu[owner.logical_tier].used_bytes -= (size_t)owner.bytes;
    }
    g_deferred_tensor_owners.swap(retained);
    if (previous >= 0) (void)cudaSetDevice(previous);
    pthread_mutex_unlock(&g_deferred_tensor_mutex);
    return ok;
}

/* Initialize one logical tier.  ds4_rocm_compat.cu owns topology discovery
 * and calls this once per selected physical device; keeping handle creation
 * here lets every existing GEMM wrapper continue using the cheap g_cublas
 * alias without duplicating backend-private hipBLAS types in the shim. */
extern "C" int ds4_rocm_init_device_context(int logical_tier,
                                              int physical_device,
                                              size_t budget_bytes) {
    if (logical_tier < 0 || logical_tier >= DS4_MAX_GPUS ||
        physical_device < 0) {
        return 0;
    }
    if (!cuda_ok(cudaSetDevice(physical_device), "set device")) return 0;
    cudaDeviceProp prop;
    if (!cuda_ok(cudaGetDeviceProperties(&prop, physical_device),
                 "get device properties")) {
        return 0;
    }
    if (!ds4_rocm_arch_matches(prop.gcnArchName)) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "binary targets %s but device %d reports %s; rebuild with "
                "ROCM_ARCH=%s\n",
                DS4_ROCM_ARCH_NAME,
                physical_device,
                prop.gcnArchName[0] ? prop.gcnArchName : "unknown",
                prop.gcnArchName[0] ? prop.gcnArchName : "<device gfx target>");
        return 0;
    }
    if (prop.warpSize != 32) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "%s reports wavefront size %d; this backend requires wave32\n",
                prop.name, prop.warpSize);
        return 0;
    }
#if DS4_ROCM_RDNA2
    const char *profile = "RDNA2 packed-dot";
#elif DS4_ROCM_HAVE_WMMA
    const char *profile = "rocWMMA";
#else
    const char *profile = "wave32 scalar";
#endif
    char pci_bus_id[32] = "unknown";
    if (hipDeviceGetPCIBusId(pci_bus_id, (int)sizeof(pci_bus_id),
                             physical_device) !=
        hipSuccess) {
        (void)hipGetLastError();
        memcpy(pci_bus_id, "unknown", sizeof("unknown"));
    }
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX
            "tier %d initialized on %s (%s, %s, HIP device %d, PCI %s, "
            "%d compute units reported, %.2f GiB VRAM)\n",
            logical_tier,
            prop.name,
            prop.gcnArchName[0] ? prop.gcnArchName : "unknown gfx target",
            profile,
            physical_device,
            pci_bus_id,
            prop.multiProcessorCount,
            (double)prop.totalGlobalMem / 1073741824.0);

    ds4_gpu_ctx *ctx = &g_gpu[logical_tier];
    memset(ctx, 0, sizeof(*ctx));
    ctx->device_id = physical_device;
    ctx->budget_bytes = budget_bytes;

    cudaStream_t stream = NULL;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                 "create tier stream")) {
        return 0;
    }
    ctx->stream = (void *)stream;
    cudaEvent_t event = NULL;
    if (!cuda_ok(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                 "create tier boundary event")) {
        (void)cudaStreamDestroy(stream);
        ctx->stream = NULL;
        return 0;
    }
    ctx->boundary_event = (void *)event;

    cublasHandle_t handle = NULL;
    if (!cublas_ok(cublasCreate(&handle), "create tier handle")) {
        (void)cudaEventDestroy(event);
        (void)cudaStreamDestroy(stream);
        ctx->boundary_event = NULL;
        ctx->stream = NULL;
        return 0;
    }
    if (!cublas_ok(cublasSetMathMode(handle, ds4_rocm_blas_math_mode()),
                   "set tier math mode")) {
        (void)cublasDestroy(handle);
        (void)cudaEventDestroy(event);
        (void)cudaStreamDestroy(stream);
        ctx->boundary_event = NULL;
        ctx->stream = NULL;
        return 0;
    }
    ctx->cublas = (void *)handle;
    ctx->cublas_ready = 1;
    g_cublas_quality_mode[logical_tier] = g_quality_mode;
    g_cublas_quality_valid[logical_tier] = 1;
    g_cublas_quality_generation[logical_tier] = g_quality_apply_generation;
    if (g_n_gpus < logical_tier + 1) g_n_gpus = logical_tier + 1;
    if (!ds4_rocm_activate_device_context(logical_tier)) return 0;

#if DS4_ROCM_HAVE_HIPBLASLT
    /* hipBLASLt is not built for the gfx1030 profile.  On architectures
     * which do enable it, retain the legacy single shared handle until its
     * plan cache is made per-tier; ordinary hipBLAS remains per-device. */
    if (g_n_gpus == 1 && !g_hipblaslt_ready) {
        if (hipblaslt_ok(hipblasLtCreate(&g_hipblaslt), "create handle")) {
            g_hipblaslt_ready = 1;
        }
    }
#endif
    return 1;
}

extern "C" int ds4_gpu_init(void) {
    int dev = 0;
    if (!cuda_ok(cudaGetDevice(&dev), "get current device")) return 0;
    if (g_n_gpus > 0) {
        ds4_gpu_cleanup();
        if (g_n_gpus > 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "single-device reinitialization refused because prior "
                    "device owners could not be released\n");
            return 0;
        }
    } else {
        memset(g_gpu, 0, sizeof(g_gpu));
    }
    return ds4_rocm_init_device_context(0, dev, 0);
}

static int rocm_selected_readback_release_all(void) {
    int have_owner = 0;
    for (int tier = 0; tier < DS4_MAX_GPUS; tier++) {
        const rocm_selected_readback_context &ctx =
            g_selected_readback[tier];
        if (!ctx.stream && !ctx.event) continue;
        if (!ctx.physical_device_valid || ctx.physical_device < 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d selected-readback objects have no physical "
                    "owner; retaining them\n",
                    tier);
            return 0;
        }
        have_owner = 1;
    }
    if (!have_owner) {
        memset(g_selected_readback, 0, sizeof(g_selected_readback));
        return 1;
    }

    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "cannot save the physical device before selected-readback "
                "cleanup\n");
        (void)cudaGetLastError();
        return 0;
    }

    int ok = 1;
    for (int tier = 0; tier < DS4_MAX_GPUS; tier++) {
        rocm_selected_readback_context &ctx = g_selected_readback[tier];
        if (!ctx.stream && !ctx.event) {
            memset(&ctx, 0, sizeof(ctx));
            continue;
        }
        if (cudaSetDevice(ctx.physical_device) != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d selected-readback cleanup cannot activate "
                    "physical device %d; retaining objects\n",
                    tier, ctx.physical_device);
            (void)cudaGetLastError();
            ok = 0;
            continue;
        }
        if (ctx.stream) {
            const cudaError_t err = cudaStreamDestroy(ctx.stream);
            if (err == cudaSuccess) {
                ctx.stream = NULL;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d selected-readback stream destroy failed on "
                        "physical device %d: %s; retaining owner\n",
                        tier, ctx.physical_device, cudaGetErrorString(err));
                (void)cudaGetLastError();
                ok = 0;
            }
        }
        /* Do not drop an event while an undestroyed stream can still wait on
         * it.  A later cleanup retry retains the same physical owner. */
        if (!ctx.stream && ctx.event) {
            const cudaError_t err = cudaEventDestroy(ctx.event);
            if (err == cudaSuccess) {
                ctx.event = NULL;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d selected-readback event destroy failed on "
                        "physical device %d: %s; retaining owner\n",
                        tier, ctx.physical_device, cudaGetErrorString(err));
                (void)cudaGetLastError();
                ok = 0;
            }
        }
        if (!ctx.stream && !ctx.event) {
            memset(&ctx, 0, sizeof(ctx));
        }
    }
    if (cudaSetDevice(previous) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "selected-readback cleanup could not restore physical "
                "device %d\n",
                previous);
        (void)cudaGetLastError();
        ok = 0;
    }
    return ok;
}

extern "C" void ds4_gpu_cleanup(void) {
    if (g_n_gpus <= 0) {
        pthread_mutex_lock(&g_cpu_moe_mutex);
        const int source_ok = rocm_cpu_moe_release_all();
        if (source_ok) {
            g_cpu_moe_offload_enabled = 0;
            g_moe_expert_source = DS4_GPU_MOE_EXPERT_SOURCE_NONE;
            g_moe_cache_budget_tiers = 0;
            memset(g_moe_cache_budget_per_tier, 0,
                   sizeof(g_moe_cache_budget_per_tier));
        }
        pthread_mutex_unlock(&g_cpu_moe_mutex);
        if (!source_ok) return;
        if (!rocm_deferred_tensor_owners_release_all()) return;
        if (!ds4_rocm_cleanup_mgpu_backend()) return;
        if (!rocm_selected_readback_release_all()) return;
        g_ssd_streaming_mode = 0;
        memset(&g_rocm_cfg, 0, sizeof(g_rocm_cfg));
        return;
    }
    int owners_ready = 1;
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (cudaSetDevice(g_gpu[tier].device_id) == cudaSuccess) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d/device %d synchronization failed during "
                        "cleanup preflight\n",
                        tier, g_gpu[tier].device_id);
                (void)cudaGetLastError();
                owners_ready = 0;
            }
        } else {
            (void)cudaGetLastError();
            owners_ready = 0;
        }
    }
    if (!owners_ready) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "GPU cleanup deferred because an owning physical device "
                "could not be activated; allocation records are retained\n");
        return;
    }
    (void)ds4_rocm_activate_device_context(0);
    cuda_stream_cache_stats_print("cleanup");
    pthread_mutex_lock(&g_cpu_moe_mutex);
    if (g_cpu_moe_offload_enabled || g_cpu_moe_release_pending) {
        const char *source_name = rocm_moe_expert_source_name();
        for (int tier = 0; tier < g_n_gpus; tier++) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d %s expert cache hits=%llu misses=%llu "
                    "%s->VRAM=%.2f GiB\n",
                    tier, source_name,
                    (unsigned long long)g_cpu_moe_cache_hits[tier],
                    (unsigned long long)g_cpu_moe_cache_misses[tier],
                    source_name,
                    (double)g_cpu_moe_h2d_bytes[tier] / 1073741824.0);
        }
        if (g_cpu_moe_profile_calls != 0) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "dynamic MoE coordinator profile: calls=%llu "
                    "parallel_miss_calls=%llu selected_readback=%.2f us/call "
                    "tier_prepare=%.2f us/call\n",
                    (unsigned long long)g_cpu_moe_profile_calls,
                    (unsigned long long)g_cpu_moe_profile_parallel_calls,
                    g_cpu_moe_profile_readback_seconds * 1.0e6 /
                        (double)g_cpu_moe_profile_calls,
                    g_cpu_moe_profile_prepare_seconds * 1.0e6 /
                        (double)g_cpu_moe_profile_calls);
            const rocm_cpu_moe_profile_resident_stats &resident =
                g_cpu_moe_profile_resident;
            if (resident.samples != 0) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "dynamic MoE cross-tier residency: samples=%llu "
                        "intersection_experts mean=%.2f max=%llu final=%llu "
                        "union_experts mean=%.2f max=%llu final=%llu "
                        "duplicate_bytes mean=%.2f MiB max=%.2f MiB "
                        "final=%.2f MiB\n",
                        (unsigned long long)resident.samples,
                        (double)resident.intersection_sum /
                            (double)resident.samples,
                        (unsigned long long)resident.intersection_max,
                        (unsigned long long)resident.intersection_final,
                        (double)resident.union_sum /
                            (double)resident.samples,
                        (unsigned long long)resident.union_max,
                        (unsigned long long)resident.union_final,
                        (double)resident.duplicate_bytes_sum /
                            (double)resident.samples / 1048576.0,
                        (double)resident.duplicate_bytes_max / 1048576.0,
                        (double)resident.duplicate_bytes_final / 1048576.0);
            }
            const rocm_cpu_moe_profile_assignment_stats &assignment =
                g_cpu_moe_profile_assignment;
            if (assignment.samples != 0) {
                const double samples = (double)assignment.samples;
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "dynamic MoE fixed 3/3 ownership simulation: "
                        "samples=%llu home_misses=%.3f/call "
                        "peer_misses=%.3f/call total_misses=%.3f/call "
                        "max_tier_misses=%.3f/call\n",
                        (unsigned long long)assignment.samples,
                        (double)assignment.fixed_home_misses / samples,
                        (double)assignment.fixed_peer_misses / samples,
                        (double)assignment.fixed_total_misses / samples,
                        (double)assignment.fixed_max_tier_misses / samples);
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "dynamic MoE whole-half total-first simulation: "
                        "selected_total=%.3f/call selected_max=%.3f/call "
                        "improved_calls=%llu total_misses_saved=%llu "
                        "(%.3f/call)\n",
                        (double)assignment.whole_total_first.
                            selected_total_misses / samples,
                        (double)assignment.whole_total_first.
                            selected_max_tier_misses / samples,
                        (unsigned long long)assignment.whole_total_first.
                            improved_calls,
                        (unsigned long long)assignment.whole_total_first.
                            primary_misses_saved,
                        (double)assignment.whole_total_first.
                            primary_misses_saved / samples);
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "dynamic MoE whole-half max-first simulation: "
                        "selected_total=%.3f/call selected_max=%.3f/call "
                        "improved_calls=%llu critical_misses_saved=%llu "
                        "(%.3f/call)\n",
                        (double)assignment.whole_max_first.
                            selected_total_misses / samples,
                        (double)assignment.whole_max_first.
                            selected_max_tier_misses / samples,
                        (unsigned long long)assignment.whole_max_first.
                            improved_calls,
                        (unsigned long long)assignment.whole_max_first.
                            primary_misses_saved,
                        (double)assignment.whole_max_first.
                            primary_misses_saved / samples);
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "dynamic MoE arbitrary balanced-3/3 total-first "
                        "simulation: selected_total=%.3f/call "
                        "selected_max=%.3f/call improved_calls=%llu "
                        "total_misses_saved=%llu (%.3f/call)\n",
                        (double)assignment.arbitrary_total_first.
                            selected_total_misses / samples,
                        (double)assignment.arbitrary_total_first.
                            selected_max_tier_misses / samples,
                        (unsigned long long)assignment.arbitrary_total_first.
                            improved_calls,
                        (unsigned long long)assignment.arbitrary_total_first.
                            primary_misses_saved,
                        (double)assignment.arbitrary_total_first.
                            primary_misses_saved / samples);
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "dynamic MoE arbitrary balanced-3/3 max-first "
                        "simulation: selected_total=%.3f/call "
                        "selected_max=%.3f/call improved_calls=%llu "
                        "critical_misses_saved=%llu (%.3f/call)\n",
                        (double)assignment.arbitrary_max_first.
                            selected_total_misses / samples,
                        (double)assignment.arbitrary_max_first.
                            selected_max_tier_misses / samples,
                        (unsigned long long)assignment.arbitrary_max_first.
                            improved_calls,
                        (unsigned long long)assignment.arbitrary_max_first.
                            primary_misses_saved,
                        (double)assignment.arbitrary_max_first.
                            primary_misses_saved / samples);
            }
            for (uint32_t rank = 0;
                 rank < DS4_ROCM_CPU_MOE_COORDINATOR_SELECTED_MAX;
                 rank++) {
                const rocm_cpu_moe_profile_rank_stats &s =
                    g_cpu_moe_profile_rank[rank];
                if (s.samples == 0) continue;
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "dynamic MoE original rank %u: samples=%llu "
                        "assigned_hits=%llu assigned_miss_other_hit=%llu "
                        "miss_neither=%llu both=%llu home_only=%llu "
                        "peer_only=%llu\n",
                        rank,
                        (unsigned long long)s.samples,
                        (unsigned long long)s.assigned_hits,
                        (unsigned long long)s.assigned_miss_other_hit,
                        (unsigned long long)s.miss_neither,
                        (unsigned long long)s.both,
                        (unsigned long long)s.home_only,
                        (unsigned long long)s.peer_only);
            }
        }
        if (rocm_cpu_moe_release_all()) {
            g_cpu_moe_offload_enabled = 0;
            g_moe_expert_source = DS4_GPU_MOE_EXPERT_SOURCE_NONE;
            g_moe_cache_budget_tiers = 0;
            memset(g_moe_cache_budget_per_tier, 0,
                   sizeof(g_moe_cache_budget_per_tier));
        } else {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "%s expert cache cleanup deferred because an owning "
                    "device could not be activated\n", source_name);
            pthread_mutex_unlock(&g_cpu_moe_mutex);
            return;
        }
        (void)ds4_rocm_activate_device_context(0);
    }
    pthread_mutex_unlock(&g_cpu_moe_mutex);

    /* Cross-module owners must be released while every per-tier context is
     * still alive.  Each phase is retryable and retains its records on
     * failure; do not proceed into legacy singleton or context teardown if a
     * phase reports an outstanding owner. */
    if (!rocm_deferred_tensor_owners_release_all()) return;
    if (!cuda_q8_f16_cache_release_all()) return;
    if (!ds4_rocm_cleanup_mgpu_backend()) return;
    if (!rocm_selected_readback_release_all()) return;

    cuda_shared_gate_up_async_cleanup();
#if DS4_ROCM_HAVE_HIPBLASLT
    hipblaslt_gemm_plan_clear();
#endif
#if DS4_ROCM_HAVE_HIPBLASLT
    if (g_hipblaslt_ready) {
        (void)hipblasLtDestroy(g_hipblaslt);
        g_hipblaslt_ready = 0;
        g_hipblaslt = NULL;
    }
#endif
    cuda_model_range_release_all();
    cuda_stream_selected_cache_release();
    memset(g_q8_f16_disabled_after_oom, 0,
           sizeof(g_q8_f16_disabled_after_oom));
    g_q8_f16_disabled_for_multi_model = 0;
    memset(g_q8_f16_budget_notice_printed, 0,
           sizeof(g_q8_f16_budget_notice_printed));
    memset(g_q8_f16_preload_disabled, 0,
           sizeof(g_q8_f16_preload_disabled));
    if (g_cuda_tmp_pending) {
        const cudaError_t err = cudaFree(g_cuda_tmp_pending);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "unpublished singleton scratch cleanup failed: %s; "
                    "retaining owner\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return;
        }
        g_cuda_tmp_pending = NULL;
        g_cuda_tmp_pending_bytes = 0;
    }
    if (g_cuda_tmp) {
        const cudaError_t err = cudaFree(g_cuda_tmp);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "singleton scratch cleanup failed: %s; retaining owner\n",
                    cudaGetErrorString(err));
            (void)cudaGetLastError();
            return;
        }
        g_cuda_tmp = NULL;
        g_cuda_tmp_bytes = 0;
    }
    for (size_t i = 0; i < 4; i++) {
        if (g_model_stage_event[i]) {
            (void)cudaEventDestroy(g_model_stage_event[i]);
            g_model_stage_event[i] = NULL;
        }
        if (g_model_stage_raw[i]) {
            (void)cudaFreeHost(g_model_stage_raw[i]);
            g_model_stage_raw[i] = NULL;
            g_model_stage[i] = NULL;
        }
    }
    g_model_stage_bytes = 0;
    if (g_model_upload_stream) {
        (void)cudaStreamDestroy(g_model_upload_stream);
        g_model_upload_stream = NULL;
    }
    if (g_stream_selected_upload_stream) {
        (void)cudaStreamDestroy(g_stream_selected_upload_stream);
        g_stream_selected_upload_stream = NULL;
    }
    cuda_model_image_release_all();
    g_model_host_base = NULL;
    g_model_device_base = NULL;
    g_model_registered_size = 0;
    g_model_device_owned = 0;
    g_model_range_mapping_supported = 1;
    g_model_fd = -1;
    g_model_fd_host_base = NULL;
    if (g_model_direct_fd >= 0) {
        (void)close(g_model_direct_fd);
        g_model_direct_fd = -1;
    }
    g_model_direct_align = 1;
    g_model_file_size = 0;
    g_model_cache_full = 0;

    /* Compatibility-layer resources were released before the singleton
     * state above.  Tear down core per-tier objects last. */
    int core_ok = 1;
    for (int tier = 0; tier < g_n_gpus; tier++) {
        ds4_gpu_ctx *ctx = &g_gpu[tier];
        if (cudaSetDevice(ctx->device_id) != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d cleanup lost physical device %d after "
                    "preflight; retaining remaining context records\n",
                    tier, ctx->device_id);
            return;
        }
        if (ctx->scratch_pending) {
            const cudaError_t err = cudaFree(ctx->scratch_pending);
            if (err == cudaSuccess) {
                ctx->scratch_pending = NULL;
                ctx->scratch_pending_bytes = 0;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d unpublished scratch free failed: %s; "
                        "retaining owner\n",
                        tier, cudaGetErrorString(err));
                (void)cudaGetLastError();
                core_ok = 0;
            }
        }
        if (ctx->scratch) {
            const cudaError_t err = cudaFree(ctx->scratch);
            if (err == cudaSuccess) {
                ctx->scratch = NULL;
                ctx->scratch_bytes = 0;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d scratch free failed: %s; retaining owner\n",
                        tier, cudaGetErrorString(err));
                (void)cudaGetLastError();
                core_ok = 0;
            }
        }
        if (ctx->cublas) {
            const cublasStatus_t st =
                cublasDestroy((cublasHandle_t)ctx->cublas);
            if (st == CUBLAS_STATUS_SUCCESS) {
                ctx->cublas = NULL;
                ctx->cublas_ready = 0;
                g_cublas_quality_valid[tier] = 0;
                g_cublas_quality_generation[tier] = 0;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d hipBLAS handle destroy failed: status %d; "
                        "retaining owner\n",
                        tier, (int)st);
                core_ok = 0;
            }
        }
        if (ctx->boundary_event) {
            const cudaError_t err =
                cudaEventDestroy((cudaEvent_t)ctx->boundary_event);
            if (err == cudaSuccess) {
                ctx->boundary_event = NULL;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d boundary event destroy failed: %s; "
                        "retaining owner\n",
                        tier, cudaGetErrorString(err));
                (void)cudaGetLastError();
                core_ok = 0;
            }
        }
        if (ctx->stream) {
            const cudaError_t err =
                cudaStreamDestroy((cudaStream_t)ctx->stream);
            if (err == cudaSuccess) {
                ctx->stream = NULL;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d stream destroy failed: %s; retaining owner\n",
                        tier, cudaGetErrorString(err));
                (void)cudaGetLastError();
                core_ok = 0;
            }
        }
    }
    g_current_logical_tier = -1;
    g_cublas = NULL;
    g_cublas_ready = 0;
    if (!core_ok) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "core context cleanup incomplete; retaining tier records "
                "for a retry\n");
        return;
    }
    memset(g_gpu, 0, sizeof(g_gpu));
    memset(g_gpu_peer_ok, 0, sizeof(g_gpu_peer_ok));
    memset(g_cublas_quality_mode, 0, sizeof(g_cublas_quality_mode));
    memset(g_cublas_quality_valid, 0, sizeof(g_cublas_quality_valid));
    memset(g_cublas_quality_generation, 0,
           sizeof(g_cublas_quality_generation));
    g_quality_apply_generation = 0;
    g_ssd_streaming_mode = 0;
    memset(&g_rocm_cfg, 0, sizeof(g_rocm_cfg));
    g_n_gpus = 0;
}

__global__ static void fill_f32_kernel(float *x, uint64_t n, float v);

static int rocm_tensor_tier(const ds4_gpu_tensor *tensor) {
    if (!tensor || tensor->device_id < 0) return 0;
    return tensor->device_id;
}

struct rocm_tensor_tier_scope {
    int previous_physical;
    int previous_logical;
    int saved;
};

static int rocm_logical_tier_for_physical(int physical) {
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (g_gpu[tier].device_id == physical) return tier;
    }
    return -1;
}

static int rocm_enter_tensor_tier(int tier,
                                  rocm_tensor_tier_scope *scope) {
    if (!scope || tier < 0 || tier >= g_n_gpus) return 0;
    scope->previous_physical = -1;
    scope->previous_logical = -1;
    scope->saved = 0;
    if (cudaGetDevice(&scope->previous_physical) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "cannot save the physical device before a tensor operation\n");
        (void)cudaGetLastError();
        return 0;
    }
    scope->previous_logical =
        rocm_logical_tier_for_physical(scope->previous_physical);
    scope->saved = 1;
    if (ds4_rocm_activate_device_context(tier)) return 1;

    if (!rocm_restore_physical_device_checked(
                scope->previous_physical, "failed tensor operation entry")) {
        scope->saved = 0;
        return 0;
    }
    if (scope->previous_logical < 0) {
        g_current_logical_tier = -1;
        g_cublas = NULL;
        g_cublas_ready = 0;
    }
    scope->saved = 0;
    return 0;
}

static int rocm_leave_tensor_tier(const rocm_tensor_tier_scope *scope) {
    if (!scope || !scope->saved || scope->previous_physical < 0) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tensor operation has no saved physical device to restore\n");
        g_current_logical_tier = -1;
        g_cublas = NULL;
        g_cublas_ready = 0;
        return 0;
    }
    if (scope->previous_logical >= 0 &&
        scope->previous_logical < g_n_gpus &&
        g_gpu[scope->previous_logical].device_id ==
            scope->previous_physical) {
        if (ds4_rocm_activate_device_context(scope->previous_logical)) {
            return 1;
        }
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tensor operation could not reactivate logical tier %d on "
                "physical device %d\n",
                scope->previous_logical, scope->previous_physical);
        g_current_logical_tier = -1;
        g_cublas = NULL;
        g_cublas_ready = 0;
        return 0;
    }
    if (!rocm_restore_physical_device_checked(
                scope->previous_physical, "tensor operation")) {
        return 0;
    }
    /* The saved HIP device was not a configured tensor tier, so no tier BLAS
     * handle is valid for it. */
    g_current_logical_tier = -1;
    g_cublas = NULL;
    g_cublas_ready = 0;
    return 1;
}

extern "C" ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) {
    ds4_gpu_tensor *t = (ds4_gpu_tensor *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    if (ds4_gpu_tensor_alloc_on(t, 0, bytes) != 0) {
        free(t);
        return NULL;
    }
    return t;
}

extern "C" ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes) {
    if (bytes == 0) bytes = 1;
    ds4_gpu_tensor *t = (ds4_gpu_tensor *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    rocm_tensor_tier_scope scope = {};
    if (!rocm_enter_tensor_tier(0, &scope) ||
        !cuda_ok(cudaMallocManaged(&t->ptr, (size_t)bytes),
                 "managed tensor alloc")) {
        if (scope.saved) (void)rocm_leave_tensor_tier(&scope);
        free(t);
        return NULL;
    }
    t->bytes = bytes;
    t->owner = 1;
    t->device_id = 0;
    g_gpu[0].used_bytes += (size_t)bytes;
    if (!rocm_leave_tensor_tier(&scope)) {
        const int physical = g_gpu[0].device_id;
        int released = 0;
        if (cudaSetDevice(physical) == cudaSuccess &&
            cudaFree(t->ptr) == cudaSuccess) {
            g_gpu[0].used_bytes -= (size_t)bytes;
            released = 1;
        } else {
            (void)cudaGetLastError();
        }
        if (!released &&
            !ds4_rocm_defer_tensor_owner(t->ptr, t->bytes, 0, physical)) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "fatal: cannot retain managed tensor after device "
                    "restore failure\n");
            abort();
        }
        free(t);
        return NULL;
    }
    return t;
}

static uint64_t cuda_managed_kv_reserve_bytes(uint64_t total_bytes) {
    const uint64_t min_reserve = 8ull * 1073741824ull;
    const uint64_t max_reserve = 40ull * 1073741824ull;
    uint64_t reserve = total_bytes / 4u;
    if (reserve < min_reserve) reserve = min_reserve;
    if (reserve > max_reserve) reserve = max_reserve;
    return reserve;
}

extern "C" int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes, uint64_t context_bytes) {
    if (kv_cache_bytes == 0) return 0;

    /* Very large KV caches are where device-only cudaMalloc() can make a
     * unified-memory machine unresponsive.  Managed memory restores the old
     * demand-paged behavior for this one long-lived allocation class only. */
    const uint64_t huge_kv = 8ull * 1073741824ull;
    if (kv_cache_bytes >= huge_kv) return 1;

    const uint64_t large_context = 8ull * 1073741824ull;
    if (context_bytes < large_context) return 0;

    size_t free_b = 0;
    size_t total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }

    const uint64_t free_bytes = (uint64_t)free_b;
    const uint64_t total_bytes = (uint64_t)total_b;
    const uint64_t reserve_bytes = cuda_managed_kv_reserve_bytes(total_bytes);
    if (context_bytes > free_bytes) return 1;
    return free_bytes - context_bytes < reserve_bytes;
}

extern "C" ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!base || offset > base->bytes || bytes > base->bytes - offset) return NULL;
    ds4_gpu_tensor *t = (ds4_gpu_tensor *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->ptr = (char *)base->ptr + offset;
    t->bytes = bytes;
    t->owner = 0;
    t->device_id = base->device_id;
    return t;
}

extern "C" void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor) {
    if (!tensor) return;
    if (tensor->owner && tensor->ptr) {
        const int tier = rocm_tensor_tier(tensor);
        const int physical = tier >= 0 && tier < g_n_gpus
            ? g_gpu[tier].device_id : -1;
        rocm_tensor_tier_scope scope = {};
        int released = 0;
        if (tier >= 0 && tier < g_n_gpus &&
            g_gpu[tier].used_bytes >= tensor->bytes &&
            rocm_enter_tensor_tier(tier, &scope)) {
            const cudaError_t err = cudaFree(tensor->ptr);
            if (err == cudaSuccess) {
                g_gpu[tier].used_bytes -= (size_t)tensor->bytes;
                released = 1;
            } else {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX
                        "tier %d tensor free failed for %p: %s\n",
                        tier, tensor->ptr, cudaGetErrorString(err));
                (void)cudaGetLastError();
            }
            (void)rocm_leave_tensor_tier(&scope);
        }
        if (!released &&
            !ds4_rocm_defer_tensor_owner(tensor->ptr, tensor->bytes,
                                          tier, physical)) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "fatal: cannot retain failed tensor owner %p\n",
                    tensor->ptr);
            abort();
        }
    }
    free(tensor);
}

extern "C" uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *tensor) {
    return tensor ? tensor->bytes : 0;
}

extern "C" void *ds4_gpu_tensor_contents(ds4_gpu_tensor *tensor) {
    if (!tensor) return NULL;
    rocm_tensor_tier_scope scope = {};
    if (!rocm_enter_tensor_tier(rocm_tensor_tier(tensor), &scope)) {
        return NULL;
    }
    const int synchronized = cuda_ok(cudaDeviceSynchronize(),
                                     "tensor contents synchronize");
    const int restored = rocm_leave_tensor_tier(&scope);
    return synchronized && restored ? tensor->ptr : NULL;
}

extern "C" int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *tensor, float value, uint64_t count) {
    if (!tensor || count > tensor->bytes / sizeof(float)) return 0;
    if (count == 0) return 1;
    rocm_tensor_tier_scope scope = {};
    if (!rocm_enter_tensor_tier(rocm_tensor_tier(tensor), &scope)) {
        return 0;
    }
    fill_f32_kernel<<<(count + 255u) / 256u, 256>>>((float *)tensor->ptr, count, value);
    const int ok = cuda_ok(cudaGetLastError(), "tensor fill f32 launch");
    const int restored = rocm_leave_tensor_tier(&scope);
    return ok && restored;
}

extern "C" int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes) {
    if (!tensor || !data || offset > tensor->bytes || bytes > tensor->bytes - offset) return 0;
    rocm_tensor_tier_scope scope = {};
    if (!rocm_enter_tensor_tier(rocm_tensor_tier(tensor), &scope)) {
        return 0;
    }
    const int ok = cuda_ok(cudaMemcpy((char *)tensor->ptr + offset, data,
                                      (size_t)bytes,
                                      cudaMemcpyHostToDevice),
                           "tensor write");
    const int restored = rocm_leave_tensor_tier(&scope);
    return ok && restored;
}

extern "C" int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes) {
    if (!tensor || !data || offset > tensor->bytes || bytes > tensor->bytes - offset) return 0;
    rocm_tensor_tier_scope scope = {};
    if (!rocm_enter_tensor_tier(rocm_tensor_tier(tensor), &scope)) {
        return 0;
    }
    const int ok = cuda_ok(cudaMemcpy(data, (const char *)tensor->ptr + offset,
                                      (size_t)bytes,
                                      cudaMemcpyDeviceToHost),
                           "tensor read");
    const int restored = rocm_leave_tensor_tier(&scope);
    return ok && restored;
}

extern "C" int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                     const ds4_gpu_tensor *src, uint64_t src_offset,
                                     uint64_t bytes) {
    if (!dst || !src || dst_offset > dst->bytes || src_offset > src->bytes ||
        bytes > dst->bytes - dst_offset || bytes > src->bytes - src_offset) {
        return 0;
    }
    if (bytes == 0) return 1;
    const int dst_tier = rocm_tensor_tier(dst);
    const int src_tier = rocm_tensor_tier(src);
    if (dst_tier < 0 || dst_tier >= g_n_gpus ||
        src_tier < 0 || src_tier >= g_n_gpus) {
        return 0;
    }
    rocm_tensor_tier_scope scope = {};
    if (!rocm_enter_tensor_tier(dst_tier, &scope)) return 0;
    cudaError_t err;
    if (dst_tier == src_tier) {
        err = cudaMemcpyAsync((char *)dst->ptr + dst_offset,
                              (const char *)src->ptr + src_offset,
                              (size_t)bytes,
                              cudaMemcpyDeviceToDevice,
                              0);
    } else {
        err = hipMemcpyPeer((char *)dst->ptr + dst_offset,
                            g_gpu[dst_tier].device_id,
                            (const char *)src->ptr + src_offset,
                            g_gpu[src_tier].device_id,
                            (size_t)bytes);
    }
    const int ok = cuda_ok(err, "tensor copy enqueue");
    const int restored = rocm_leave_tensor_tier(&scope);
    return ok && restored;
}

extern "C" int ds4_gpu_begin_commands(void) { return 1; }
extern "C" int ds4_gpu_flush_commands(void) { return cuda_ok(cudaDeviceSynchronize(), "flush"); }
extern "C" int ds4_gpu_flush_encoder(void) { return ds4_gpu_flush_commands(); }
extern "C" int ds4_gpu_commands_active(void) { return 0; }
extern "C" int ds4_gpu_signal_selected_readback_ready(uint64_t *event_value) {
    if (!event_value) return 0;
    *event_value = 0;
    int tier = g_current_logical_tier;
    if (tier < 0 || tier >= g_n_gpus || tier >= DS4_MAX_GPUS) {
        int physical = -1;
        if (cudaGetDevice(&physical) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        tier = -1;
        for (int i = 0; i < g_n_gpus; i++) {
            if (g_gpu[i].device_id == physical) {
                tier = i;
                break;
            }
        }
        if (tier < 0) return 0;
    }
    rocm_selected_readback_context &ctx = g_selected_readback[tier];
    const int physical = g_gpu[tier].device_id;
    if (ctx.physical_device_valid && ctx.physical_device != physical) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d selected-readback owner changed from physical "
                "device %d to %d without cleanup\n",
                tier, ctx.physical_device, physical);
        return 0;
    }
    if (!ctx.event) {
        int active_physical = -1;
        if (cudaGetDevice(&active_physical) != cudaSuccess ||
            active_physical != physical) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d selected-readback signal expected physical "
                    "device %d but device %d is active\n",
                    tier, physical, active_physical);
            (void)cudaGetLastError();
            return 0;
        }
        cudaError_t err =
            cudaEventCreateWithFlags(&ctx.event,
                                     cudaEventDisableTiming);
        if (err != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d selected readback event creation failed on "
                    "physical device %d: %s\n",
                    tier, physical, cudaGetErrorString(err));
            (void)cudaGetLastError();
            return 0;
        }
        ctx.physical_device = physical;
        ctx.physical_device_valid = 1;
    }
    cudaError_t err = cudaEventRecord(ctx.event, 0);
    if (err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d selected readback event record failed on physical "
                "device %d: %s\n",
                tier, physical, cudaGetErrorString(err));
        (void)cudaGetLastError();
        return 0;
    }
    ctx.event_value =
        (ctx.event_value + 1u) & DS4_ROCM_SELECTED_READBACK_VALUE_MASK;
    if (ctx.event_value == 0) ctx.event_value = 1;
    *event_value = rocm_selected_readback_token(tier, ctx.event_value);
    return 1;
}

static int rocm_selected_readback_wait(uint64_t event_value,
                                       const char *label) {
    int tier = -1;
    rocm_selected_readback_context *ctx =
        rocm_selected_readback_context_for_token(event_value, &tier);
    if (!ctx) return 0;

    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const int switched = previous != ctx->physical_device;
    if (switched && cudaSetDevice(ctx->physical_device) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "tier %d selected readback wait cannot activate physical "
                "device %d\n",
                tier, ctx->physical_device);
        (void)cudaGetLastError();
        return 0;
    }
    const int waited = cuda_ok(
        cudaEventSynchronize(ctx->event),
        label ? label : "selected readback wait");
    const cudaError_t restore_err = switched
        ? cudaSetDevice(previous) : cudaSuccess;
    if (restore_err != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "selected readback wait could not restore physical device "
                "%d: %s\n",
                previous, cudaGetErrorString(restore_err));
        (void)cudaGetLastError();
        return 0;
    }
    return waited;
}

extern "C" int ds4_gpu_commit_and_wait_selected_readback(
        uint64_t event_value, const char *label) {
    return rocm_selected_readback_wait(event_value, label);
}
extern "C" int ds4_gpu_wait_selected_readback_ready(uint64_t event_value, const char *label) {
    return rocm_selected_readback_wait(event_value, label);
}
extern "C" int ds4_gpu_end_commands(void) {
    return cuda_ok(cudaDeviceSynchronize(), "end commands");
}
extern "C" int ds4_gpu_synchronize(void) { return cuda_ok(cudaDeviceSynchronize(), "synchronize"); }

extern "C" int ds4_gpu_set_model_map(const void *model_map, uint64_t model_size) {
    if (!model_map || model_size == 0) return 0;
    if (g_model_host_base == model_map && g_model_registered_size == model_size) return 1;
    const int multi_model =
        g_model_host_base != NULL &&
        (g_model_host_base != model_map || g_model_registered_size != model_size);
    if (!cuda_q8_f16_cache_release_all()) return 0;
    cuda_model_range_release_all();
    memset(g_q8_f16_disabled_after_oom, 0,
           sizeof(g_q8_f16_disabled_after_oom));
    memset(g_q8_f16_budget_notice_printed, 0,
           sizeof(g_q8_f16_budget_notice_printed));
    memset(g_q8_f16_preload_disabled, 0,
           sizeof(g_q8_f16_preload_disabled));
    if (multi_model) {
        /*
         * MTP loads a second GGUF mapping.  Its weights are small, but on UMA
         * ROCm systems the optional expanded Q8->F16 cache can consume the
         * memory margin needed for session/context tensors once both model
         * mappings are resident.  The cache is only a speed path; the normal
         * Q8 kernels remain available and keep MTP startup reliable.
         */
        g_q8_f16_disabled_for_multi_model = 1;
    }
    g_model_host_base = model_map;
    g_model_device_base = cuda_model_image_owned(model_map) ?
                          cuda_model_image_ptr(model_map, 0) :
                          (const char *)model_map;
    g_model_registered_size = model_size;
    g_model_device_owned = cuda_model_image_owned(model_map);
    g_model_range_mapping_supported = 1;
    g_model_cache_full = 0;
    if (g_model_fd >= 0 && g_model_fd_host_base == NULL) {
        g_model_fd_host_base = model_map;
    }

    /* Strix Halo uses the staged full-copy path in ds4_gpu_set_model_map_range().
     * Avoid host-registering the mmap here: that would make the staged copier
     * believe the model is already device-resident. */
    return 1;
}

extern "C" int ds4_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size, uint64_t max_tensor_bytes) {
    (void)max_tensor_bytes;
    if (!model_map || model_size == 0 ||
        map_offset > model_size ||
        map_size > model_size - map_offset) {
        return 0;
    }
    if (!ds4_gpu_set_model_map(model_map, model_size)) return 0;
    if (g_ssd_streaming_mode) {
        const uint64_t limit = cuda_model_cache_limit_bytes();
        if (map_size > limit) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming model range %.2f GiB exceeds "
                    "cache limit %.2f GiB; increase DS4_ROCM_STREAM_MODEL_CACHE_GB\n",
                    (double)map_size / 1073741824.0,
                    (double)limit / 1073741824.0);
            return 0;
        }
        if (g_model_range_bytes > limit ||
            map_size > limit - g_model_range_bytes) {
            if (!cuda_ok(cudaDeviceSynchronize(),
                         "streaming model range cache eviction sync")) {
                return 0;
            }
            cuda_model_range_release_ranges_only();
        }
        if (!cuda_stream_model_cache_prepare_memory(map_size,
                                                    "streaming model range")) {
            return 0;
        }
        if (!cuda_model_range_ptr(model_map, map_offset, map_size, "stream_range")) return 0;
        return cuda_model_range_is_cached(model_map, map_offset, map_size);
    }
    /*
     * Do not eagerly copy a contiguous model image here.  On Strix Halo the
     * caller immediately follows with accelerator_cache_model_tensors(), which
     * prepares the exact tensor spans selected by --layers.  Copying here would
     * either allocate the whole GGUF image or, for sparse span sets, an oversized
     * envelope before the precise tensor-span cache gets a chance to run.
     */
    return 1;
}

extern "C" int ds4_gpu_set_model_map_spans(
        const void *model_map,
        uint64_t model_size,
        const uint64_t *offsets,
        const uint64_t *sizes,
        uint32_t count,
        uint64_t max_tensor_bytes) {
    (void)max_tensor_bytes;
    if (!model_map || model_size == 0 || !offsets || !sizes || count == 0) return 0;
    for (uint32_t i = 0; i < count; i++) {
        if (offsets[i] > model_size ||
            sizes[i] == 0 ||
            sizes[i] > model_size - offsets[i]) {
            return 0;
        }
    }
    if (!ds4_gpu_set_model_map(model_map, model_size)) return 0;
    if (g_ssd_streaming_mode) {
        uint64_t request_bytes = 0;
        for (uint32_t i = 0; i < count; i++) {
            if (!cuda_u64_add_checked(request_bytes, sizes[i], &request_bytes)) {
                fprintf(stderr,
                        DS4_GPU_LOG_PREFIX "streaming model span byte count overflow\n");
                return 0;
            }
        }
        const uint64_t limit = cuda_model_cache_limit_bytes();
        if (request_bytes > limit) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX "streaming model spans %.2f GiB exceed "
                    "cache limit %.2f GiB; increase DS4_ROCM_STREAM_MODEL_CACHE_GB\n",
                    (double)request_bytes / 1073741824.0,
                    (double)limit / 1073741824.0);
            return 0;
        }
        if (g_model_range_bytes > limit ||
            request_bytes > limit - g_model_range_bytes) {
            if (!cuda_ok(cudaDeviceSynchronize(),
                         "streaming model span cache eviction sync")) {
                return 0;
            }
            cuda_model_range_release_ranges_only();
        }
        if (!cuda_stream_model_cache_prepare_memory(request_bytes,
                                                    "streaming model spans")) {
            return 0;
        }
        for (uint32_t i = 0; i < count; i++) {
            if (!cuda_model_range_ptr(model_map, offsets[i], sizes[i], "stream_span")) return 0;
            if (!cuda_model_range_is_cached(model_map, offsets[i], sizes[i])) return 0;
        }
        return 1;
    }

    uint64_t span_bytes = 0;
    uint64_t min_offset = offsets[0];
    uint64_t max_end = offsets[0] + sizes[0];
    for (uint32_t i = 0; i < count; i++) {
        if (span_bytes > UINT64_MAX - sizes[i]) return 0;
        span_bytes += sizes[i];
        if (offsets[i] < min_offset) min_offset = offsets[i];
        const uint64_t end = offsets[i] + sizes[i];
        if (end > max_end) max_end = end;
    }

    /* Preserve the working rocm-multi-node residency policy: copy tight
     * slices once, but split sparse coordinator layer+head selections into
     * separate device images instead of allocating their huge file envelope. */
    const uint64_t bbox = max_end - min_offset;
    if (bbox <= span_bytes + span_bytes / 10u) {
        return cuda_model_copy_chunked(model_map, model_size,
                                       min_offset, bbox);
    }

    std::vector<std::pair<uint64_t, uint64_t>> sorted(count);
    for (uint32_t i = 0; i < count; i++) {
        sorted[i] = {offsets[i], offsets[i] + sizes[i]};
    }
    std::sort(sorted.begin(), sorted.end());
    uint64_t group_offset = sorted[0].first;
    uint64_t group_end = sorted[0].second;
    const uint64_t merge_gap = 64ull * 1024ull;
    for (uint32_t i = 1; i <= count; i++) {
        if (i < count &&
            (sorted[i].first <= group_end ||
             sorted[i].first - group_end <= merge_gap)) {
            if (sorted[i].second > group_end) group_end = sorted[i].second;
            continue;
        }
        if (!cuda_model_copy_chunked(model_map, model_size,
                                     group_offset, group_end - group_offset)) {
            return 0;
        }
        if (i < count) {
            group_offset = sorted[i].first;
            group_end = sorted[i].second;
        }
    }
    return 1;
}

extern "C" int ds4_gpu_set_model_fd(int fd) {
    g_model_fd = fd;
    g_model_fd_host_base = g_model_host_base;
    g_model_file_size = 0;
    if (g_model_direct_fd >= 0) {
        (void)close(g_model_direct_fd);
        g_model_direct_fd = -1;
    }
    g_model_direct_align = 1;
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > 0) {
            g_model_file_size = (uint64_t)st.st_size;
            if (st.st_blksize > 1) g_model_direct_align = (uint64_t)st.st_blksize;
        }
#if defined(__linux__) && defined(O_DIRECT)
        {
            char proc_path[64];
            snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
            int direct_fd = open(proc_path, O_RDONLY | O_DIRECT);
            if (direct_fd >= 0) {
                g_model_direct_fd = direct_fd;
                if (g_model_direct_align < 512) g_model_direct_align = 512;
            }
        }
#endif
    }
    return 1;
}

extern "C" int ds4_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label) {
    if (!model_map || bytes == 0) return 1;
    if (offset > model_size || bytes > model_size - offset) return 0;
    if (!cuda_model_range_ptr(model_map, offset, bytes, label ? label : "model_tensor")) return 0;
    return cuda_model_range_is_cached(model_map, offset, bytes);
}

extern "C" int ds4_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, uint64_t in_dim, uint64_t out_dim, const char *label) {
    if (!model_map || bytes == 0) return 1;
    if (offset > model_size || bytes > model_size - offset) return 0;
    const char *cache_label = label ? label : "q8_0";
    int logical_tier = -1;
    int physical_device = -1;
    if (!cuda_q8_f16_active_device(&logical_tier, &physical_device,
                                   cache_label)) return 1;
    (void)physical_device;
    if (g_q8_f16_preload_disabled[logical_tier]) return 1;
    if (!cuda_q8_f16_preload_allowed(cache_label, in_dim, out_dim)) return 1;
    const int preload_transposed_b = !g_quality_mode &&
                                     strstr(cache_label, "attn_output_b") != NULL;
    if (preload_transposed_b) {
        const __half *f16_t = cuda_q8_f16_transpose_ptr(model_map, offset, bytes, in_dim, out_dim, cache_label);
        if (f16_t) {
            if (strstr(cache_label, "attn_output_b") != NULL && in_dim == 8192u && out_dim == 4096u) {
                cuda_q8_f16_warmup_attention_output_b_gemm(f16_t, in_dim, out_dim);
            }
            return 1;
        }
    } else {
        const __half *f16 = cuda_q8_f16_ptr(model_map, offset, bytes, in_dim, out_dim, cache_label);
        if (f16) {
            if (strstr(cache_label, "attn_output_a") != NULL && in_dim == 4096u && out_dim == 8192u) {
                cuda_q8_f16_warmup_attention_output_a_gemm(f16, in_dim, 1024u, 8u);
            }
            return 1;
        }
    }
    g_q8_f16_preload_disabled[logical_tier] = 1;
    return 1;
}

extern "C" int ds4_gpu_release_q8_f16_cache(void) {
    if (!cuda_q8_f16_cache_release_all()) return 0;
    memset(g_q8_f16_disabled_after_oom, 0,
           sizeof(g_q8_f16_disabled_after_oom));
    memset(g_q8_f16_budget_notice_printed, 0,
           sizeof(g_q8_f16_budget_notice_printed));
    memset(g_q8_f16_preload_disabled, 0,
           sizeof(g_q8_f16_preload_disabled));
    return 1;
}

extern "C" int ds4_gpu_rocm_q8_f16_cache_debug(
        int logical_tier, uint64_t *cached_bytes,
        int *physical_device, void **device_ptr) {
    if (logical_tier < 0 || logical_tier >= g_n_gpus ||
        logical_tier >= DS4_MAX_GPUS) {
        return 0;
    }
    if (cached_bytes) *cached_bytes = g_q8_f16_bytes[logical_tier];
    if (physical_device) *physical_device = -1;
    if (device_ptr) *device_ptr = NULL;
    if (!g_q8_f16_ranges[logical_tier].empty()) {
        const cuda_q8_f16_range &r = g_q8_f16_ranges[logical_tier][0];
        if (physical_device) *physical_device = r.physical_device;
        if (device_ptr) *device_ptr = r.device_ptr;
        return r.logical_tier == logical_tier && r.device_ptr != NULL;
    }
    if (!g_q8_f16_transpose_ranges[logical_tier].empty()) {
        const cuda_q8_f16_transpose_range &r =
            g_q8_f16_transpose_ranges[logical_tier][0];
        if (physical_device) *physical_device = r.physical_device;
        if (device_ptr) *device_ptr = r.device_ptr;
        return r.logical_tier == logical_tier && r.device_ptr != NULL;
    }
    return 0;
}

extern "C" uint64_t ds4_gpu_rocm_q8_f16_cache_limit_debug(
        int logical_tier) {
    return cuda_q8_f16_cache_limit_bytes(logical_tier);
}

extern "C" void ds4_gpu_print_memory_report(const char *label) {
    size_t free_b = 0, total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        fprintf(stderr, DS4_GPU_LOG_PREFIX "memory %s: query failed: %s\n",
                label ? label : "", cudaGetErrorString(err));
        (void)cudaGetLastError();
        return;
    }
    const uint64_t used_b = (uint64_t)total_b - (uint64_t)free_b;
    int cache_tier = -1;
    int cache_device = -1;
    uint64_t cache_bytes = 0;
    if (cuda_q8_f16_active_device(&cache_tier, &cache_device,
                                  "memory report")) {
        cache_bytes = g_q8_f16_bytes[cache_tier];
    }
    const char *placement = cuda_model_image_bytes() ? "device_copy" : "mapped/range_cache";
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX "memory %s: used=%.2f GiB free=%.2f GiB total=%.2f GiB "
            "placement=%s model_image=%.2f GiB range_cache=%.2f GiB "
            "q8_f16_cache=%.2f GiB scratch=%.2f GiB",
            label ? label : "",
            (double)used_b / 1073741824.0,
            (double)free_b / 1073741824.0,
            (double)total_b / 1073741824.0,
            placement,
            (double)cuda_model_image_bytes() / 1073741824.0,
            (double)g_model_range_bytes / 1073741824.0,
            (double)cache_bytes / 1073741824.0,
            (double)g_cuda_tmp_bytes / 1073741824.0);
    fprintf(stderr, "\n");
}

extern "C" void ds4_gpu_set_quality(bool quality) {
    const int new_quality_mode = quality ? 1 : 0;
    if (g_n_gpus <= 0) {
        if (g_quality_mode != new_quality_mode) {
            g_rocm_cfg.initialized = 0;
        }
        g_quality_mode = new_quality_mode;
        return;
    }

    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess) {
        fprintf(stderr,
                DS4_GPU_LOG_PREFIX
                "cannot save the physical device before applying quality "
                "mode to tier handles\n");
        (void)cudaGetLastError();
        return;
    }

    cublasMath_t old_math_mode[DS4_MAX_GPUS] = {};
    int snapshotted[DS4_MAX_GPUS] = {};
    int ok = 1;
    for (int tier = 0; tier < g_n_gpus; tier++) {
        ds4_gpu_ctx &ctx = g_gpu[tier];
        if (!ctx.cublas_ready || !ctx.cublas) continue;
        if (cudaSetDevice(ctx.device_id) != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d quality update cannot activate physical device "
                    "%d\n",
                    tier, ctx.device_id);
            (void)cudaGetLastError();
            ok = 0;
            break;
        }
        const cublasStatus_t status = cublasGetMathMode(
            (cublasHandle_t)ctx.cublas, &old_math_mode[tier]);
        if (status != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d quality snapshot failed on physical device %d: "
                    "hipBLAS status %d; no handles changed\n",
                    tier, ctx.device_id, (int)status);
            ok = 0;
            break;
        }
        snapshotted[tier] = 1;
    }
    if (!ok) {
        (void)rocm_restore_physical_device_checked(
            previous, "quality snapshot");
        return;
    }

    const cublasMath_t new_math_mode =
        ds4_rocm_blas_math_mode_for_quality(new_quality_mode);
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (!snapshotted[tier]) continue;
        ds4_gpu_ctx &ctx = g_gpu[tier];
        if (cudaSetDevice(ctx.device_id) != cudaSuccess) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d quality update cannot activate physical device "
                    "%d\n",
                    tier, ctx.device_id);
            (void)cudaGetLastError();
            ok = 0;
            break;
        }
        const cublasStatus_t status = cublasSetMathMode(
            (cublasHandle_t)ctx.cublas, new_math_mode);
        if (status != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d quality update failed on physical device %d: "
                    "hipBLAS status %d\n",
                    tier, ctx.device_id, (int)status);
            ok = 0;
            break;
        }
    }
    if (ok && !rocm_restore_physical_device_checked(
                  previous, "quality update")) {
        ok = 0;
    }
    if (ok) {
        uint64_t generation = g_quality_apply_generation + 1u;
        if (generation == 0) generation = 1u;
        g_quality_apply_generation = generation;
        for (int tier = 0; tier < g_n_gpus; tier++) {
            if (!snapshotted[tier]) continue;
            g_cublas_quality_mode[tier] = new_quality_mode;
            g_cublas_quality_valid[tier] = 1;
            g_cublas_quality_generation[tier] = generation;
        }
        if (g_quality_mode != new_quality_mode) {
            g_rocm_cfg.initialized = 0;
        }
        g_quality_mode = new_quality_mode;
        return;
    }

    int rollback_ok = 1;
    for (int tier = 0; tier < g_n_gpus; tier++) {
        if (!snapshotted[tier]) continue;
        ds4_gpu_ctx &ctx = g_gpu[tier];
        const cudaError_t activate_err = cudaSetDevice(ctx.device_id);
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
        if (activate_err == cudaSuccess) {
            status = cublasSetMathMode((cublasHandle_t)ctx.cublas,
                                       old_math_mode[tier]);
        }
        if (activate_err != cudaSuccess || status != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr,
                    DS4_GPU_LOG_PREFIX
                    "tier %d quality rollback failed on physical device %d\n",
                    tier, ctx.device_id);
            if (activate_err != cudaSuccess) (void)cudaGetLastError();
            g_cublas_quality_valid[tier] = 0;
            g_cublas_quality_generation[tier] = 0;
            rollback_ok = 0;
        }
    }
    const int restored = rocm_restore_physical_device_checked(
        previous, "quality rollback");
    fprintf(stderr,
            DS4_GPU_LOG_PREFIX
            "quality mode was not applied to every initialized tier handle; "
            "prior modes %s\n",
            rollback_ok && restored ? "restored" : "could not be fully restored");
}

extern "C" int ds4_gpu_rocm_selected_readback_debug(
        int logical_tier,
        int *event_physical_device,
        int *stream_physical_device,
        uint64_t *last_token,
        void **event_handle,
        void **stream_handle) {
    if (event_physical_device) *event_physical_device = -1;
    if (stream_physical_device) *stream_physical_device = -1;
    if (last_token) *last_token = 0;
    if (event_handle) *event_handle = NULL;
    if (stream_handle) *stream_handle = NULL;
    if (logical_tier < 0 || logical_tier >= DS4_MAX_GPUS) return 0;

    const rocm_selected_readback_context &ctx =
        g_selected_readback[logical_tier];
    if (!ctx.event && !ctx.stream) return 1;
    if (!ctx.physical_device_valid || ctx.physical_device < 0) return 0;
    if (event_physical_device && ctx.event) {
        *event_physical_device = ctx.physical_device;
    }
    if (last_token && ctx.event && ctx.event_value != 0) {
        *last_token = rocm_selected_readback_token(logical_tier,
                                                   ctx.event_value);
    }
    if (event_handle) *event_handle = (void *)ctx.event;
    if (stream_handle) *stream_handle = (void *)ctx.stream;
    if (!ctx.stream) return 1;

    int owner = -1;
#ifdef __HIP_PLATFORM_AMD__
    if (hipStreamGetDevice(ctx.stream, &owner) != hipSuccess) {
        (void)hipGetLastError();
        return 0;
    }
#else
    owner = ctx.physical_device;
#endif
    if (stream_physical_device) *stream_physical_device = owner;
    return owner == ctx.physical_device;
}

extern "C" int ds4_gpu_rocm_blas_quality_debug(
        int logical_tier,
        int *physical_device,
        int *applied_quality,
        int *actual_math_mode,
        uint64_t *apply_generation,
        void **handle) {
    if (physical_device) *physical_device = -1;
    if (applied_quality) *applied_quality = -1;
    if (actual_math_mode) *actual_math_mode = -1;
    if (apply_generation) *apply_generation = 0;
    if (handle) *handle = NULL;
    if (logical_tier < 0 || logical_tier >= g_n_gpus ||
        logical_tier >= DS4_MAX_GPUS ||
        !g_gpu[logical_tier].cublas_ready ||
        !g_gpu[logical_tier].cublas ||
        !g_cublas_quality_valid[logical_tier]) {
        return 0;
    }

    int previous = -1;
    const int owner = g_gpu[logical_tier].device_id;
    if (cudaGetDevice(&previous) != cudaSuccess ||
        cudaSetDevice(owner) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    cublasMath_t math_mode = CUBLAS_DEFAULT_MATH;
    const cublasStatus_t status = cublasGetMathMode(
        (cublasHandle_t)g_gpu[logical_tier].cublas, &math_mode);
    const cudaError_t restore_err = cudaSetDevice(previous);
    if (status != CUBLAS_STATUS_SUCCESS || restore_err != cudaSuccess) {
        if (restore_err != cudaSuccess) (void)cudaGetLastError();
        return 0;
    }
    if (physical_device) *physical_device = owner;
    if (applied_quality) {
        *applied_quality = g_cublas_quality_mode[logical_tier];
    }
    if (actual_math_mode) *actual_math_mode = (int)math_mode;
    if (apply_generation) {
        *apply_generation = g_cublas_quality_generation[logical_tier];
    }
    if (handle) *handle = g_gpu[logical_tier].cublas;
    return 1;
}

extern "C" int ds4_gpu_rocm_runtime_config_debug(
        int *quality,
        int *ssd_streaming,
        uint32_t *moe_decode_rpb,
        uint32_t *moe_decode_gate_rpb,
        uint32_t *moe_decode_down_rpb) {
    const ds4_rocm_runtime_config *cfg = cuda_runtime_config();
    if (!cfg) return 0;
    if (quality) *quality = g_quality_mode;
    if (ssd_streaming) *ssd_streaming = g_ssd_streaming_mode;
    if (moe_decode_rpb) *moe_decode_rpb = cfg->moe_decode_rpb;
    if (moe_decode_gate_rpb) {
        *moe_decode_gate_rpb = cfg->moe_decode_gate_rpb;
    }
    if (moe_decode_down_rpb) {
        *moe_decode_down_rpb = cfg->moe_decode_down_rpb;
    }
    return 1;
}
