/* test_engine_mgpu_placement — wave-2 placement-classification regression.
 *
 * Exercises the engine-side classify path (tensor_to_entry,
 * engine_compute_entry_bytes, engine_classify_multi_tier) via the
 * DS4_TEST_HOOKS-gated public helpers. Compiles only when ds4.c is
 * built with -DDS4_TEST_HOOKS (the test target adds this flag).
 *
 * Scenarios:
 *  1. NULL config: no_op, multi_tier == 0, n_entries == 0.
 *  2. Tensor classifier: bounded ds4_str parsing (no NUL).
 *  3. Forced multi-tier no-CPU placement: 2 GPUs, both budgets force a
 *     transition without CPU spill. multi_tier == 1, monotonic, both
 *     tiers used.
 *  4. CPU-spill placement: 2 GPUs with tiny budgets so some layers
 *     spill. multi_tier == 1 and at least one DS4_LAYER_PACK_CPU entry.
 *  5. GLM compact-cache accounting: ordinary, indexed, and NextN layers.
 *  6. GLM batched-session placement scales independent cache allocations. */

#define DS4_TEST_HOOKS
#include "../ds4.h"
#include "../ds4_gpu_mgpu.h"
#include "../ds4_layer_pack.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* These match the typedef in ds4.c under DS4_TEST_HOOKS. */
typedef struct {
    const char *name;
    uint64_t    bytes;
} ds4_test_fake_tensor;

int ds4_test_classify_multi_tier(const ds4_test_fake_tensor *tensors,
                                  int n_tensors,
                                  const ds4_gpu_config *cfg,
                                  int placement_out[],
                                  int *out_multi_tier,
                                  int *out_n_entries);
int ds4_test_tensor_to_entry(const char *name, int name_len);

/* Ctx-aware variants and calibration helpers. Declared here (not in
 * ds4.h) matching the existing DS4_TEST_HOOKS pattern. */
int ds4_test_classify_multi_tier_with_ctx(const ds4_test_fake_tensor *tensors,
                                           int n_tensors,
                                           const ds4_gpu_config *cfg,
                                           int placement_ctx_hint,
                                           int placement_out[],
                                           int *out_multi_tier,
                                           int *out_n_entries);
int ds4_test_classify_multi_tier_with_ctx_cuda_tp(
                                           const ds4_test_fake_tensor *tensors,
                                           int n_tensors,
                                           const ds4_gpu_config *cfg,
                                           int placement_ctx_hint,
                                           int placement_out[],
                                           int *out_multi_tier,
                                           int *out_n_entries);
int ds4_test_classify_multi_tier_with_ctx_gpu_tp_cpu_moe(
                                           const ds4_test_fake_tensor *tensors,
                                           int n_tensors,
                                           const ds4_gpu_config *cfg,
                                           int placement_ctx_hint,
                                           int placement_out[],
                                           int *out_multi_tier,
                                           int *out_n_entries);
int ds4_test_classify_multi_tier_with_ctx_gpu_tp_ssd(
                                           const ds4_test_fake_tensor *tensors,
                                           int n_tensors,
                                           const ds4_gpu_config *cfg,
                                           int placement_ctx_hint,
                                           int placement_out[],
                                           int *out_multi_tier,
                                           int *out_n_entries);
void   ds4_test_seed_compress_ratios(void);
void   ds4_test_clear_compress_ratios(void);
size_t ds4_test_per_tier_graph_overhead_bytes(int placement_ctx_hint);
size_t ds4_test_per_tier_graph_overhead_bytes_with_prefill(
                                         int placement_ctx_hint,
                                         uint32_t prefill_chunk);
uint64_t ds4_test_dynamic_moe_graph_reserve_bytes(
                                         int placement_ctx_hint,
                                         uint32_t prefill_chunk,
                                         int placement_session_count_hint,
                                         bool share_session_prefill_workspace,
                                         size_t *one_session_out,
                                         size_t *shared_prefill_out);
uint64_t ds4_test_dynamic_moe_available_after_reserves(
                                         uint64_t physical_free,
                                         uint64_t configured_budget,
                                         uint64_t accounted_used,
                                         uint64_t future_reserve);
size_t ds4_test_compute_entry_bytes_sum(const ds4_test_fake_tensor *tensors,
                                         int n_tensors,
                                         int placement_ctx_hint);
size_t ds4_test_compute_entry_bytes_sum_with_prefill(
                                         const ds4_test_fake_tensor *tensors,
                                         int n_tensors,
                                         int placement_ctx_hint,
                                         uint32_t prefill_chunk);
size_t ds4_test_compute_entry_bytes_sum_gpu_tp(
                                         const ds4_test_fake_tensor *tensors,
                                         int n_tensors,
                                         int placement_ctx_hint,
                                         bool cpu_moe_offload);
int ds4_test_cpu_moe_tensor_is_cached(
                                         const ds4_test_fake_tensor *tensors,
                                         int n_tensors,
                                         int tensor_index);
uint32_t ds4_test_effective_prefill_chunk(bool cuda_tensor_parallel,
                                          uint32_t requested_chunk);
uint32_t ds4_test_planner_prefill_cap(int prompt_len,
                                      uint32_t prefill_chunk);
uint32_t ds4_test_planner_raw_cap(int ctx_size, uint32_t prefill_cap);
size_t ds4_test_glm_per_layer_kv_bytes(uint32_t layer, int ctx_size);
size_t ds4_test_compute_glm_entry_bytes_sum_with_sessions(
                                         const ds4_test_fake_tensor *tensors,
                                         int n_tensors,
                                         int placement_ctx_hint,
                                         int placement_session_count_hint);
int ds4_test_dynamic_moe_cache_budget_for_tier(
                                         uint64_t available_after_reserves,
                                         uint64_t byte_cap,
                                         uint32_t exact_experts,
                                         uint64_t expert_bytes,
                                         uint64_t *budget_out,
                                         uint64_t *exact_required_out);
int ds4_test_dynamic_moe_partition_budget_for_tier(
                                         uint64_t available_after_fixed_reserves,
                                         uint64_t byte_cap,
                                         uint32_t exact_experts,
                                         uint64_t expert_bytes,
                                         uint64_t minimum_expert_budget,
                                         uint64_t *expert_budget_out,
                                         uint64_t *q8_f16_budget_out,
                                         uint64_t *exact_required_out);
int ds4_test_dynamic_moe_partition_budget_for_tier_policy(
                                         uint64_t available_after_fixed_reserves,
                                         uint64_t byte_cap,
                                         uint32_t exact_experts,
                                         uint64_t expert_bytes,
                                         uint64_t minimum_expert_budget,
                                         bool retain_q8_cache,
                                         uint64_t *expert_budget_out,
                                         uint64_t *q8_f16_budget_out,
                                         uint64_t *exact_required_out);
int ds4_test_dynamic_moe_tp_tier_retains_q8(
                                         int n_gpus,
                                         int tier,
                                         bool retain_partner_q8);
int ds4_test_dynamic_moe_tp_tier_retains_q8_for_contract(
                                         int n_gpus,
                                         int tier,
                                         bool retain_partner_q8,
                                         uint64_t byte_cap,
                                         uint32_t exact_experts);
int ds4_test_bind_model_file_for_map(
                                         int fd,
                                         const void *model_map,
                                         int (*bind)(int, const void *));
int ds4_test_prefill_pipeline_placement_eligible(
                                         const int *placement,
                                         int embedding_tier);

/* DS4_N_LAYER constant is private to ds4.c; for the test we use
 * the same value. (The packer header doesn't expose it.) */
#define DS4_N_LAYER_LOCAL 43
#define DS4_N_VOCAB_LOCAL 129280
#define DS4_N_ENTRIES (DS4_N_LAYER_LOCAL + 2)

static int g_failures = 0;
static int g_checks = 0;
static int g_bound_model_fd = -1;
static const void *g_bound_model_map = NULL;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (line %d)\n", msg, __LINE__); \
        g_failures++; \
    } \
} while (0)

static void test_tensor_to_entry(void) {
    fprintf(stderr, "RUN: test_tensor_to_entry\n");
    /* Bounded name buffer to confirm we never read past name_len. */
    char buf[64];

    /* "blk.0.attn_norm.weight" should map to entry 1 (layer 0 + 1). */
    memcpy(buf, "blk.0.attn_norm.weight", 22);
    CHECK(ds4_test_tensor_to_entry(buf, 22) == 1, "blk.0.* -> entry 1");

    /* "blk.42.ffn_norm.weight" -> entry 43 (layer 42 + 1). */
    memcpy(buf, "blk.42.ffn_norm.weight", 22);
    CHECK(ds4_test_tensor_to_entry(buf, 22) == 43, "blk.42.* -> entry 43");

    /* "blk.43.x" — layer 43 is out of range (DS4_N_LAYER=43, layers are 0..42) */
    memcpy(buf, "blk.43.x", 8);
    CHECK(ds4_test_tensor_to_entry(buf, 8) == 0, "blk.43.* out of range");

    /* "output.weight" -> entry 44 (head). */
    memcpy(buf, "output.weight", 13);
    CHECK(ds4_test_tensor_to_entry(buf, 13) == 44, "output.weight -> entry 44");

    /* "output_norm.weight" -> entry 44. */
    memcpy(buf, "output_norm.weight", 18);
    CHECK(ds4_test_tensor_to_entry(buf, 18) == 44, "output_norm.weight -> entry 44");

    /* "token_embd.weight" -> entry 0. */
    memcpy(buf, "token_embd.weight", 17);
    CHECK(ds4_test_tensor_to_entry(buf, 17) == 0, "token_embd.weight -> entry 0");

    /* "mtp.0.foo" -> entry 44. */
    memcpy(buf, "mtp.0.foo", 9);
    CHECK(ds4_test_tensor_to_entry(buf, 9) == 44, "mtp.* -> head");

    /* "output_hc_*.weight" -> entry 44 (head bucket). Regression for review
     * finding that the three output_hc_ tensors were falling through to
     * entry 0 (embedding tier) instead of the head tier. */
    memcpy(buf, "output_hc_base.weight", 21);
    CHECK(ds4_test_tensor_to_entry(buf, 21) == 44, "output_hc_base.weight -> head");
    memcpy(buf, "output_hc_fn.weight", 19);
    CHECK(ds4_test_tensor_to_entry(buf, 19) == 44, "output_hc_fn.weight -> head");
    memcpy(buf, "output_hc_scale.weight", 22);
    CHECK(ds4_test_tensor_to_entry(buf, 22) == 44, "output_hc_scale.weight -> head");
    /* "output.weight" / "output_norm.weight" still classified to head. */
    memcpy(buf, "output.weight", 13);
    CHECK(ds4_test_tensor_to_entry(buf, 13) == 44, "output.weight -> head");
    memcpy(buf, "output_norm.weight", 18);
    CHECK(ds4_test_tensor_to_entry(buf, 18) == 44, "output_norm.weight -> head");
    /* "token_embd.weight" stays at embedding (entry 0). */
    memcpy(buf, "token_embd.weight", 17);
    CHECK(ds4_test_tensor_to_entry(buf, 17) == 0, "token_embd.weight -> embedding");

    /* Bounded parsing: pass a long buffer with garbage past name_len. */
    const char with_trailing[] = "blk.5.attn_norm.weightTRAILINGGARBAGE";
    CHECK(ds4_test_tensor_to_entry(with_trailing, 22) == 6,
          "bounded parsing ignores trailing bytes");

    /* Empty name -> entry 0. */
    CHECK(ds4_test_tensor_to_entry("", 0) == 0, "empty name -> entry 0");
}

static void test_null_config(void) {
    fprintf(stderr, "RUN: test_null_config\n");
    int placement[DS4_N_ENTRIES];
    int multi_tier = 99;
    int n_entries = 99;

    /* A trivial fake tensor list. */
    ds4_test_fake_tensor tensors[] = {
        {"token_embd.weight", 4096},
        {"output.weight", 4096},
    };
    int rc = ds4_test_classify_multi_tier(tensors,
                                           (int)(sizeof(tensors)/sizeof(tensors[0])),
                                           NULL,
                                           placement, &multi_tier, &n_entries);
    CHECK(rc == 0, "NULL cfg returns success");
    CHECK(multi_tier == 0, "NULL cfg -> multi_tier 0");
    CHECK(n_entries == 0, "NULL cfg -> n_entries 0");
}

/* Build a synthetic, model-shaped tensor list: 1 embedding + 43 layers
 * (each with 2 tensors of equal size) + 1 output head. Used by the
 * multi-tier tests to drive a realistic placement decision. */
static int build_synthetic_model(ds4_test_fake_tensor *out, int cap) {
    int n = 0;
    static char names[1024][32];

    /* Embedding. */
    snprintf(names[n], 32, "token_embd.weight");
    out[n].name = names[n]; out[n].bytes = (uint64_t)8ull * 1024 * 1024;
    n++;

    /* Per-layer tensors. */
    for (int il = 0; il < DS4_N_LAYER_LOCAL; il++) {
        snprintf(names[n], 32, "blk.%d.attn_q.weight", il);
        out[n].name = names[n]; out[n].bytes = (uint64_t)256ull * 1024 * 1024;
        n++;
        snprintf(names[n], 32, "blk.%d.ffn_down.weight", il);
        out[n].name = names[n]; out[n].bytes = (uint64_t)768ull * 1024 * 1024;
        n++;
        if (n + 2 > cap) return -1;
    }

    /* Output head. */
    snprintf(names[n], 32, "output.weight");
    out[n].name = names[n]; out[n].bytes = (uint64_t)16ull * 1024 * 1024;
    n++;
    snprintf(names[n], 32, "output_norm.weight");
    out[n].name = names[n]; out[n].bytes = (uint64_t)1ull * 1024 * 1024;
    n++;
    return n;
}

static void test_forced_two_tier_no_spill(void) {
    fprintf(stderr, "RUN: test_forced_two_tier_no_spill\n");
    ds4_test_fake_tensor tensors[256];
    int n = build_synthetic_model(tensors, 256);
    CHECK(n > 0, "synthetic model built");
    if (n <= 0) return;

    /* Sum approx total weights:
     *   1 embed + 43 layers * 1024 MiB + 1 head ~ 43 GiB.
     * Pick budgets that force a transition. The packer also adds a
     * per-layer KV estimate that the engine computes; using equal
     * budgets sized below the total guarantees a transition without
     * CPU spill. */
    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 2;
    cfg.device_indices[0] = 0;
    cfg.device_indices[1] = 1;
    /* Total synthetic weights ~ 44 GiB plus per-layer KV estimate from
     * ds4_context_memory_estimate(CUDA, 4096). Pick budgets near half
     * the total so the packer is forced to split across both tiers
     * but with enough headroom on each to avoid CPU spill. */
    cfg.vram_bytes[0] = (size_t)28ull * 1024ull * 1024ull * 1024ull;
    cfg.vram_bytes[1] = (size_t)40ull * 1024ull * 1024ull * 1024ull;
    cfg.safety_margin_bytes = 0;

    int placement[DS4_N_ENTRIES];
    int multi_tier = 0;
    int n_entries = 0;
    int rc = ds4_test_classify_multi_tier(tensors, n, &cfg,
                                           placement, &multi_tier, &n_entries);
    CHECK(rc == 0, "classify succeeded");
    CHECK(n_entries == DS4_N_ENTRIES, "n_entries == DS4_N_LAYER + 2");
    CHECK(multi_tier == 1, "multi_tier set");

    /* Monotonic-contiguous (wave-1 packer guarantee): each successive
     * entry's tier is >= previous, with CPU treated as a higher
     * "spill" tier. We assert no decrease. */
    int prev = placement[0];
    int saw_0 = 0, saw_1 = 0, saw_cpu = 0;
    for (int i = 0; i < n_entries; i++) {
        int cur = placement[i];
        CHECK(cur == prev || cur > prev || cur == DS4_LAYER_PACK_CPU,
              "monotonic (cur >= prev or CPU)");
        if (cur == 0) saw_0 = 1;
        else if (cur == 1) saw_1 = 1;
        else if (cur == DS4_LAYER_PACK_CPU) saw_cpu = 1;
        prev = cur;
    }
    CHECK(saw_0 && saw_1, "both tiers used");
    CHECK(!saw_cpu, "no CPU spill for this budget");
    CHECK(ds4_test_prefill_pipeline_placement_eligible(
                  placement, placement[0]),
          "real two-stage layer placement enables stage-major prefill");
}

static void test_cpu_spill(void) {
    fprintf(stderr, "RUN: test_cpu_spill\n");
    ds4_test_fake_tensor tensors[256];
    int n = build_synthetic_model(tensors, 256);
    if (n <= 0) return;

    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 2;
    cfg.device_indices[0] = 0;
    cfg.device_indices[1] = 1;
    /* Tiny budgets: ~5 GiB each, but total weights are ~43 GiB +
     * per-layer KV estimate, so most layers spill to CPU. */
    cfg.vram_bytes[0] = (size_t)5ull * 1024ull * 1024ull * 1024ull;
    cfg.vram_bytes[1] = (size_t)5ull * 1024ull * 1024ull * 1024ull;

    int placement[DS4_N_ENTRIES];
    int multi_tier = 0;
    int n_entries = 0;
    int rc = ds4_test_classify_multi_tier(tensors, n, &cfg,
                                           placement, &multi_tier, &n_entries);
    CHECK(rc == 0, "classify succeeded");
    CHECK(multi_tier == 1, "multi_tier set with CPU spill");
    int any_cpu = 0;
    for (int i = 0; i < n_entries; i++) {
        if (placement[i] == DS4_LAYER_PACK_CPU) { any_cpu = 1; break; }
    }
    CHECK(any_cpu, "at least one CPU spill entry");
}

static void test_zero_budget_guard(void) {
    fprintf(stderr, "RUN: test_zero_budget_guard\n");
    ds4_test_fake_tensor tensors[256];
    int n = build_synthetic_model(tensors, 256);
    if (n <= 0) return;

    /* Regression for review finding: zero-init ds4_gpu_config with only
     * n_gpus and device_indices populated must be rejected at classify
     * time, not silently classified as all-CPU. */
    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 2;
    cfg.device_indices[0] = 0;
    cfg.device_indices[1] = 1;
    /* vram_bytes[] intentionally left at zero. */

    int placement[DS4_N_ENTRIES];
    int multi_tier = 0;
    int n_entries = 0;
    int rc = ds4_test_classify_multi_tier(tensors, n, &cfg,
                                           placement, &multi_tier, &n_entries);
    CHECK(rc != 0, "classify rejects all-zero vram_bytes");
}

/* Exercise the placement_ctx_hint path in engine_compute_entry_bytes:
 * the same layout at a larger ctx must produce more spill or refusal,
 * proving the hint actually flows into per-layer KV pricing. */
static void test_placement_ctx_hint_scales(void) {
    fprintf(stderr, "RUN: test_placement_ctx_hint_scales\n");
    ds4_test_fake_tensor tensors[256];
    int n = build_synthetic_model(tensors, 256);
    if (n <= 0) return;

    /* Seed FLASH compress ratios so the planner sees ratio==4 on half
     * the layers; without this, min_ratio==est_ctx in test mode and the
     * per-layer KV / per-tier overhead don't scale meaningfully with
     * ctx. */
    ds4_test_seed_compress_ratios();

    /* Two-GPU budgets sized so that ctx=4096 fits cleanly but ctx=131072
     * forces CPU spill (or refusal). */
    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 2;
    cfg.device_indices[0] = 0;
    cfg.device_indices[1] = 1;
    cfg.vram_bytes[0] = (size_t)24ull * 1024ull * 1024ull * 1024ull;
    cfg.vram_bytes[1] = (size_t)24ull * 1024ull * 1024ull * 1024ull;
    cfg.safety_margin_bytes = 0;

    int placement_small[DS4_N_ENTRIES] = {0};
    int placement_big[DS4_N_ENTRIES]   = {0};
    int mt_small = 0, mt_big = 0;
    int ne_small = 0, ne_big = 0;

    int rc_s = ds4_test_classify_multi_tier_with_ctx(
        tensors, n, &cfg, 4096, placement_small, &mt_small, &ne_small);
    CHECK(rc_s == 0, "ctx=4096 classify ok");
    int spill_s = 0;
    for (int i = 0; i < ne_small; i++)
        if (placement_small[i] == DS4_LAYER_PACK_CPU) spill_s++;

    int rc_b = ds4_test_classify_multi_tier_with_ctx(
        tensors, n, &cfg, 131072, placement_big, &mt_big, &ne_big);
    /* rc_b may be 0 (with spill) or -1 (per-tier overhead refusal). */
    int spill_b = 0;
    for (int i = 0; i < ne_big; i++)
        if (placement_big[i] == DS4_LAYER_PACK_CPU) spill_b++;

    /* The discriminator: at the larger ctx hint the layout MUST be
     * different — more spill OR upfront refusal. */
    CHECK(rc_b != 0 || spill_b > spill_s,
          "placement_ctx_hint plumbs through to per-layer KV / per-tier "
          "overhead — larger ctx forces more spill (or refusal).");

    ds4_test_clear_compress_ratios();
}

/* Verifies the per-tier overhead pre-subtract actually changes a
 * packer decision: at a budget that fits WITHOUT the pre-subtract, the
 * layout must spill or refuse WITH it; at 1.5× the overhead headroom,
 * the layout must still fit (counter-control). */
static void test_pertier_overhead_pushes_to_spill(void) {
    fprintf(stderr, "RUN: test_pertier_overhead_pushes_to_spill\n");
    ds4_test_fake_tensor tensors[256];
    int n = build_synthetic_model(tensors, 256);
    if (n <= 0) return;

    /* Seed compress ratios so the per-tier overhead has its real
     * (non-collapsed) magnitude. */
    ds4_test_seed_compress_ratios();

    /* Query EXACT planner numbers at ctx=4096 — same code paths the real
     * classify will hit. No approximations. */
    const size_t entry_sum = ds4_test_compute_entry_bytes_sum(tensors, n, 4096);
    const size_t overhead  = ds4_test_per_tier_graph_overhead_bytes(4096);
    CHECK(entry_sum > 0, "planner entry-bytes sum > 0");
    CHECK(overhead > 0,  "per-tier overhead > 0 with seeded compress ratios");

    /* Budget = entry_sum + cublas + 0.6*overhead.
     * WITHOUT pre-subtract: pcfg.gpu_budget = entry_sum + 0.6*overhead
     *   → fits with 0.6*overhead spare.
     * WITH pre-subtract: pcfg.gpu_budget = entry_sum - 0.4*overhead
     *   → packer must spill 0.4*overhead worth of entries. */
    const size_t cublas_workspace = (size_t)64ull * 1024ull * 1024ull;
    const size_t headroom = overhead * 6 / 10;
    const size_t budget = entry_sum + cublas_workspace + headroom;

    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 1;
    cfg.device_indices[0] = 0;
    cfg.vram_bytes[0] = budget;
    cfg.safety_margin_bytes = 0;

    int placement[DS4_N_ENTRIES] = {0};
    int multi_tier = 0;
    int n_entries = 0;
    int rc = ds4_test_classify_multi_tier(tensors, n, &cfg,
                                           placement, &multi_tier, &n_entries);

    if (rc == 0) {
        int any_cpu = 0;
        for (int i = 0; i < n_entries; i++) {
            if (placement[i] == DS4_LAYER_PACK_CPU) { any_cpu = 1; break; }
        }
        CHECK(any_cpu,
              "per-tier overhead pre-subtract pushes layout to CPU spill");
    } else {
        CHECK(rc == -1,
              "per-tier overhead pre-subtract refuses upfront (budget < overhead)");
    }

    /* Counter-control: with budget = entry_sum + cublas + 1.5*overhead the
     * layout MUST fit even AFTER the pre-subtract — verifies the test
     * isn't asserting on noise. */
    cfg.vram_bytes[0] = entry_sum + cublas_workspace + overhead * 3 / 2;
    int placement2[DS4_N_ENTRIES] = {0};
    int mt2 = 0, ne2 = 0;
    int rc2 = ds4_test_classify_multi_tier(tensors, n, &cfg,
                                            placement2, &mt2, &ne2);
    CHECK(rc2 == 0, "1.5x-overhead budget classify ok");
    int spill2 = 0;
    for (int i = 0; i < ne2; i++)
        if (placement2[i] == DS4_LAYER_PACK_CPU) spill2++;
    CHECK(spill2 == 0,
          "1.5x-overhead budget fits without CPU spill (control)");

    ds4_test_clear_compress_ratios();
}

/* Per-tier scratch must not be charged BOTH per layer (in
 * engine_per_layer_kv_bytes_planner) AND per tier (in
 * engine_per_tier_graph_overhead_bytes). At large ctx, double-counting
 * inflates entry_sum by tens of GiB and falsely refuses valid layouts.
 * Per-layer math charges KV/index ONLY; per-tier scratch is reserved
 * separately by the overhead pre-subtract. */
static void test_no_per_layer_scratch_double_count(void) {
    fprintf(stderr, "RUN: test_no_per_layer_scratch_double_count\n");
    ds4_test_fake_tensor tensors[256];
    int n = build_synthetic_model(tensors, 256);
    if (n <= 0) return;

    ds4_test_seed_compress_ratios();

    /* Entry-bytes delta as ctx grows 4096 -> 65536 must be dominated by
     * per-layer KV growth, NOT by per-layer scratch growth.
     *
     *   KV growth per layer (after fix): bounded by per-layer comp_cap
     *   delta ~ (65536/4 - 4096/4) * (head_dim + indexer_head_dim) * 4
     *         ~ 15360 * 160 * 4 = ~9.4 MB per layer
     *         x DS4_N_LAYER ~ <1 GiB total.
     *
     *   Scratch growth per layer (under bug): 2 * comp_cap * prefill_cap * 4
     *         ~ 2 * 16386 * 4096 * 4 = ~537 MB per layer at ctx=65536
     *         minus ~33 MB at ctx=4096 = ~504 MB delta per layer
     *         x DS4_N_LAYER ~ ~21 GiB total.
     *
     * 5 GiB bound discriminates cleanly: passes after fix, fails before. */
    const size_t small = ds4_test_compute_entry_bytes_sum(tensors, n, 4096);
    const size_t large = ds4_test_compute_entry_bytes_sum(tensors, n, 65536);
    const size_t delta = large > small ? large - small : 0;
    const size_t bound = (size_t)5ull * 1024ull * 1024ull * 1024ull;
    CHECK(delta < bound,
          "per-layer entry-bytes delta 4096->65536 is KV-only (no scratch double-count)");

    ds4_test_clear_compress_ratios();
}

static void test_glm_per_layer_cache_accounting(void) {
    fprintf(stderr, "RUN: test_glm_per_layer_cache_accounting\n");
    const uint64_t ctx = 100000u;
#if defined(__APPLE__)
    const uint64_t elem_bytes = sizeof(uint16_t);
#else
    const uint64_t elem_bytes = sizeof(float);
#endif
    const size_t base =
        (size_t)(ctx * (512u + 64u) * elem_bytes);
    const size_t indexed =
        (size_t)(ctx * (512u + 64u + 128u) * elem_bytes);

    CHECK(ds4_test_glm_per_layer_kv_bytes(4, (int)ctx) == base,
          "GLM normal layer includes compact KV and RoPE cache");
    CHECK(ds4_test_glm_per_layer_kv_bytes(6, (int)ctx) == indexed,
          "GLM indexed layer also includes compact indexer cache");
    CHECK(ds4_test_glm_per_layer_kv_bytes(78, (int)ctx) == 0,
          "GLM NextN layer has no generation cache");
}

static void test_glm_session_count_accounting(void) {
    fprintf(stderr, "RUN: test_glm_session_count_accounting\n");
    ds4_test_fake_tensor tensors[256];
    const int n = build_synthetic_model(tensors, 256);
    if (n <= 0) return;

    size_t weights = 0;
    for (int i = 0; i < n; i++) weights += (size_t)tensors[i].bytes;

    const size_t one = ds4_test_compute_glm_entry_bytes_sum_with_sessions(
        tensors, n, 4096, 1);
    const size_t unset = ds4_test_compute_glm_entry_bytes_sum_with_sessions(
        tensors, n, 4096, 0);
    const size_t four = ds4_test_compute_glm_entry_bytes_sum_with_sessions(
        tensors, n, 4096, 4);
    CHECK(one > weights, "single GLM session includes compact-cache bytes");
    CHECK(unset == one, "unset GLM session hint preserves one-session accounting");
    CHECK(four > weights && four - weights == 4u * (one - weights),
          "four GLM sessions reserve four independent compact caches");
}

static char *save_env_value(const char *name) {
    const char *v = getenv(name);
    if (!v) return NULL;
    size_t n = strlen(v) + 1;
    char *copy = malloc(n);
    if (copy) memcpy(copy, v, n);
    return copy;
}

static void restore_env_value(const char *name, char *saved) {
    if (saved) {
        setenv(name, saved, 1);
        free(saved);
    } else {
        unsetenv(name);
    }
}

static void test_cuda_tp_prefill_default_accounting(void) {
    fprintf(stderr, "RUN: test_cuda_tp_prefill_default_accounting\n");

    CHECK(ds4_test_effective_prefill_chunk(true, 0) == 2048,
          "CUDA TP defaults to a 2048-token prefill chunk");
    CHECK(ds4_test_effective_prefill_chunk(true, 4096) == 4096,
          "CUDA TP preserves an explicit prefill chunk");
    CHECK(ds4_test_effective_prefill_chunk(false, 0) == 0,
          "ordinary inference retains its model-specific default");

    ds4_test_fake_tensor tensors[256];
    const int n = build_synthetic_model(tensors, 256);
    if (n <= 0) return;

    char *old_chunk = save_env_value("DS4_METAL_PREFILL_CHUNK");
    char *old_raw = save_env_value("DS4_METAL_GRAPH_RAW_CAP");
    unsetenv("DS4_METAL_PREFILL_CHUNK");
    unsetenv("DS4_METAL_GRAPH_RAW_CAP");
    ds4_test_seed_compress_ratios();

    const uint32_t ordinary_prefill =
        ds4_test_planner_prefill_cap(100000, 0);
    const uint32_t cuda_tp_prefill =
        ds4_test_planner_prefill_cap(100000, 2048);
    CHECK(ordinary_prefill == 4096,
          "ordinary long-context prefill cap remains 4096");
    CHECK(cuda_tp_prefill == 2048,
          "CUDA TP long-context prefill cap is 2048");
    CHECK(ds4_test_planner_raw_cap(100000, cuda_tp_prefill) <
          ds4_test_planner_raw_cap(100000, ordinary_prefill),
          "CUDA TP prefill default reduces raw KV allocation");

    const size_t ordinary_entries =
        ds4_test_compute_entry_bytes_sum_with_prefill(tensors, n, 100000, 0);
    const size_t cuda_tp_entries =
        ds4_test_compute_entry_bytes_sum_with_prefill(tensors, n, 100000, 2048);
    const size_t ordinary_scratch =
        ds4_test_per_tier_graph_overhead_bytes_with_prefill(100000, 0);
    const size_t cuda_tp_scratch =
        ds4_test_per_tier_graph_overhead_bytes_with_prefill(100000, 2048);
    CHECK(cuda_tp_entries < ordinary_entries,
          "placement KV accounting uses the effective CUDA TP chunk");
    CHECK(cuda_tp_scratch < ordinary_scratch,
          "placement scratch accounting uses the effective CUDA TP chunk");

    ds4_test_clear_compress_ratios();
    restore_env_value("DS4_METAL_PREFILL_CHUNK", old_chunk);
    restore_env_value("DS4_METAL_GRAPH_RAW_CAP", old_raw);
}

static int build_output_tp_head_move_model(ds4_test_fake_tensor *out, int cap) {
    if (cap < DS4_N_LAYER_LOCAL + 2) return -1;
    int n = 0;
    static char names[DS4_N_LAYER_LOCAL + 2][32];
    const uint64_t mib = 1024ull * 1024ull;

    snprintf(names[n], sizeof(names[n]), "token_embd.weight");
    out[n].name = names[n];
    out[n].bytes = 1536ull * mib;
    n++;

    for (int il = 0; il < DS4_N_LAYER_LOCAL; il++) {
        snprintf(names[n], sizeof(names[n]), "blk.%d.ffn_gate_exps.weight", il);
        out[n].name = names[n];
        out[n].bytes = 3550ull * mib;
        n++;
    }

    snprintf(names[n], sizeof(names[n]), "output.weight");
    out[n].name = names[n];
    out[n].bytes = ((1536ull * mib) / DS4_N_VOCAB_LOCAL) * DS4_N_VOCAB_LOCAL;
    n++;
    return n;
}

static void test_cuda_tp_output_head_moves_to_lower_half(void) {
    fprintf(stderr, "RUN: test_cuda_tp_output_head_moves_to_lower_half\n");
    ds4_test_fake_tensor tensors[DS4_N_LAYER_LOCAL + 2];
    int n = build_output_tp_head_move_model(tensors,
                                            (int)(sizeof(tensors) / sizeof(tensors[0])));
    CHECK(n > 0, "output-head synthetic model built");
    if (n <= 0) return;

    char *old_pipe = save_env_value("DS4_CUDA_PREFILL_PIPELINE");
    char *old_chunk = save_env_value("DS4_METAL_PREFILL_CHUNK");
    unsetenv("DS4_CUDA_PREFILL_PIPELINE");
    unsetenv("DS4_METAL_PREFILL_CHUNK");

    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 8;
    for (int i = 0; i < cfg.n_gpus; i++) {
        cfg.device_indices[i] = i;
        cfg.vram_bytes[i] = (size_t)42ull * 1024ull * 1024ull * 1024ull;
    }
    cfg.safety_margin_bytes = (size_t)512ull * 1024ull * 1024ull;

    int placement[DS4_N_ENTRIES] = {0};
    int multi_tier = 0;
    int n_entries = 0;
    int rc;
#ifdef DS4_ROCM_BUILD
    rc = ds4_test_classify_multi_tier_with_ctx_gpu_tp_cpu_moe(
            tensors, n, &cfg, 4096, placement, &multi_tier, &n_entries);
#else
    rc = ds4_test_classify_multi_tier_with_ctx_cuda_tp(
            tensors, n, &cfg, 4096, placement, &multi_tier, &n_entries);
#endif
    CHECK(rc == 0, "CUDA TP output-head classify succeeds");
    CHECK(multi_tier == 1, "CUDA TP output-head model is multi-tier");
    CHECK(n_entries == DS4_N_ENTRIES, "CUDA TP output-head n_entries");
    const int last_layer_tier = placement[DS4_N_LAYER_LOCAL];
    CHECK(last_layer_tier >= 0 && last_layer_tier < cfg.n_gpus,
          "last layer remains on a GPU tier");
    CHECK(placement[DS4_N_LAYER_LOCAL + 1] >= 0 &&
          placement[DS4_N_LAYER_LOCAL + 1] < cfg.n_gpus / 2,
          "output head moved to a lower-half tier for output TP");

    restore_env_value("DS4_CUDA_PREFILL_PIPELINE", old_pipe);
    restore_env_value("DS4_METAL_PREFILL_CHUNK", old_chunk);
}

static int build_cpu_moe_offload_model(ds4_test_fake_tensor *out,
                                       int cap,
                                       uint64_t *expert_bytes_out) {
    const int need = 2 + 4 * DS4_N_LAYER_LOCAL;
    if (!out || cap < need) return -1;
    static char names[2 + 4 * DS4_N_LAYER_LOCAL][40];
    const uint64_t mib = 1024ull * 1024ull;
    int n = 0;
    uint64_t expert_bytes = 0;

    snprintf(names[n], sizeof(names[n]), "token_embd.weight");
    out[n].name = names[n];
    out[n].bytes = 512ull * mib;
    n++;
    for (int il = 0; il < DS4_N_LAYER_LOCAL; il++) {
        snprintf(names[n], sizeof(names[n]), "blk.%d.attn_q.weight", il);
        out[n].name = names[n];
        out[n].bytes = 64ull * mib;
        n++;
        snprintf(names[n], sizeof(names[n]),
                 "blk.%d.ffn_gate_exps.weight", il);
        out[n].name = names[n];
        out[n].bytes = 576ull * mib;
        expert_bytes += out[n].bytes;
        n++;
        snprintf(names[n], sizeof(names[n]),
                 "blk.%d.ffn_up_exps.weight", il);
        out[n].name = names[n];
        out[n].bytes = 576ull * mib;
        expert_bytes += out[n].bytes;
        n++;
        snprintf(names[n], sizeof(names[n]),
                 "blk.%d.ffn_down_exps.weight", il);
        out[n].name = names[n];
        out[n].bytes = 576ull * mib;
        expert_bytes += out[n].bytes;
        n++;
    }
    snprintf(names[n], sizeof(names[n]), "output.weight");
    out[n].name = names[n];
    out[n].bytes = ((512ull * mib) / DS4_N_VOCAB_LOCAL) *
                   DS4_N_VOCAB_LOCAL;
    n++;
    if (expert_bytes_out) *expert_bytes_out = expert_bytes;
    return n;
}

static int record_model_fd_map_binding(int fd, const void *model_map) {
    g_bound_model_fd = fd;
    g_bound_model_map = model_map;
    return 1;
}

static int reject_model_fd_map_binding(int fd, const void *model_map) {
    g_bound_model_fd = fd;
    g_bound_model_map = model_map;
    return 0;
}

static void test_rocm_tp_ssd_source_contract(void) {
    fprintf(stderr, "RUN: test_rocm_tp_ssd_source_contract\n");
    CHECK(ds4_test_dynamic_moe_available_after_reserves(
                  40u, 30u, 5u, 3u) == 22u,
          "dynamic MoE obeys configured remaining VRAM before reserves");
    CHECK(ds4_test_dynamic_moe_available_after_reserves(
                  20u, 30u, 5u, 3u) == 17u,
          "dynamic MoE also obeys lower physical free VRAM");
    CHECK(ds4_test_dynamic_moe_available_after_reserves(
                  40u, 5u, 6u, 1u) == 0u,
          "dynamic MoE refuses a fully consumed configured budget");
    const uint64_t mib = 1024ull * 1024ull;
    const uint64_t gib = 1024ull * mib;
    const uint64_t transient = 2ull * gib;
    const uint64_t expert_bytes = 27ull * mib / 4ull; /* 6.75 MiB */
    const uint32_t exact_experts = 4000u;
    const uint64_t exact_budget = transient +
        (uint64_t)exact_experts * expert_bytes;
    uint64_t budget = 0;
    uint64_t required = 0;

    CHECK(ds4_test_dynamic_moe_cache_budget_for_tier(
                  exact_budget, 0, exact_experts, expert_bytes,
                  &budget, &required) == 0,
          "exact expert-count budget fits at its byte frontier");
    CHECK(budget == exact_budget && required == exact_budget,
          "exact count adds the backend transient reserve without rounding");
    CHECK((budget - transient) / expert_bytes == exact_experts &&
              (budget - transient) % expert_bytes == 0,
          "backend persistent remainder contains exactly N expert slots");

    budget = 0;
    required = 0;
    CHECK(ds4_test_dynamic_moe_cache_budget_for_tier(
                  exact_budget - 1u, 0, exact_experts, expert_bytes,
                  &budget, &required) != 0,
          "exact expert count fails instead of silently shrinking");
    CHECK(budget == 0 && required == exact_budget,
          "failed exact request reports its complete required budget");

    budget = 0;
    required = UINT64_MAX;
    CHECK(ds4_test_dynamic_moe_cache_budget_for_tier(
                  40ull * gib, 32ull * gib, 0, expert_bytes,
                  &budget, &required) == 0,
          "NGB cap accepts safety-reserved free space above the cap");
    CHECK(budget == 32ull * gib && required == 0,
          "NGB remains a total per-tier cap including transient workspace");

    budget = 0;
    CHECK(ds4_test_dynamic_moe_cache_budget_for_tier(
                  31ull * gib + 17ull * mib, 32ull * gib, 0, expert_bytes,
                  &budget, NULL) == 0,
          "NGB budget accepts a lower post-reserve availability");
    CHECK(budget == 31ull * gib,
          "NGB cap shrinks and granule-rounds only after safety reserves");

    uint64_t q8_budget = UINT64_MAX;
    budget = 0;
    required = 0;
    CHECK(ds4_test_dynamic_moe_partition_budget_for_tier(
                  exact_budget + 2ull * gib, 0, exact_experts,
                  expert_bytes, transient + 256ull * expert_bytes,
                  &budget, &q8_budget, &required) == 0,
          "exact expert partition accepts real Q8 surplus");
    CHECK(budget == exact_budget && q8_budget == 2ull * gib &&
              required == exact_budget,
          "exact expert slots take priority and Q8 receives only surplus");

    budget = 0;
    q8_budget = 0;
    CHECK(ds4_test_dynamic_moe_partition_budget_for_tier(
                  40ull * gib, 32ull * gib, 0, expert_bytes,
                  4ull * gib, &budget, &q8_budget, NULL) == 0,
          "NGB partition accepts post-fixed-reserve pool");
    CHECK(budget == 32ull * gib && q8_budget == 4ull * gib,
          "NGB expert cap is preserved and Q8 is capped from true surplus");

    budget = 0;
    q8_budget = 0;
    CHECK(ds4_test_dynamic_moe_partition_budget_for_tier(
                  12ull * gib, 0, 0, expert_bytes, 4ull * gib,
                  &budget, &q8_budget, NULL) == 0,
          "automatic expert/Q8 partition succeeds");
    CHECK(budget == 8ull * gib && q8_budget == 4ull * gib,
          "automatic partition keeps the tuned Q8 cap without starving experts");
    CHECK(budget + q8_budget <= 12ull * gib,
          "expert and Q8 promises never exceed one available pool");

    CHECK(ds4_test_dynamic_moe_tp_tier_retains_q8(2, 0, false),
          "exact two-GPU local TP retains Q8 acceleration on the home tier");
    CHECK(!ds4_test_dynamic_moe_tp_tier_retains_q8(2, 1, false),
          "exact two-GPU local TP gives the unused partner Q8 allowance to experts");
    CHECK(ds4_test_dynamic_moe_tp_tier_retains_q8(2, 1, true),
          "explicit rollback restores the partner-tier Q8 allowance");
    CHECK(!ds4_test_dynamic_moe_tp_tier_retains_q8_for_contract(
                      2, 1, false, 0, 0),
          "automatic partner sizing reclaims its Q8 allowance");
    CHECK(ds4_test_dynamic_moe_tp_tier_retains_q8_for_contract(
                      2, 1, false, 8ull * gib, 0),
          "explicit byte cap keeps genuine surplus eligible for Q8");
    CHECK(ds4_test_dynamic_moe_tp_tier_retains_q8_for_contract(
                      2, 1, false, 0, exact_experts),
          "explicit expert count keeps genuine surplus eligible for Q8");

    budget = 0;
    q8_budget = UINT64_MAX;
    CHECK(ds4_test_dynamic_moe_partition_budget_for_tier_policy(
                  12ull * gib, 0, 0, expert_bytes, 4ull * gib, false,
                  &budget, &q8_budget, NULL) == 0,
          "generation-first partner partition succeeds");
    CHECK(budget == 12ull * gib && q8_budget == 0,
          "partner automatic partition reclaims all four Q8 GiB for experts");

    budget = 0;
    q8_budget = UINT64_MAX;
    CHECK(ds4_test_dynamic_moe_partition_budget_for_tier_policy(
                  12ull * gib, 8ull * gib, 0, expert_bytes, 4ull * gib,
                  ds4_test_dynamic_moe_tp_tier_retains_q8_for_contract(
                          2, 1, false, 8ull * gib, 0),
                  &budget, &q8_budget, NULL) == 0,
          "explicit partner byte-cap partition succeeds");
    CHECK(budget == 8ull * gib && q8_budget == 4ull * gib,
          "partner byte cap preserves experts and assigns only true surplus to Q8");

    budget = 0;
    q8_budget = UINT64_MAX;
    required = 0;
    CHECK(ds4_test_dynamic_moe_partition_budget_for_tier_policy(
                  exact_budget + 2ull * gib, 0, exact_experts,
                  expert_bytes, transient + 256ull * expert_bytes,
                  ds4_test_dynamic_moe_tp_tier_retains_q8_for_contract(
                          2, 1, false, 0, exact_experts),
                  &budget, &q8_budget, &required) == 0,
          "explicit partner exact-count partition succeeds");
    CHECK(budget == exact_budget && q8_budget == 2ull * gib &&
              required == exact_budget,
          "partner exact count preserves slots and assigns only true surplus to Q8");

    unsigned char model_map_sentinel = 0;
    g_bound_model_fd = -1;
    g_bound_model_map = NULL;
    CHECK(ds4_test_bind_model_file_for_map(
                  37, &model_map_sentinel, record_model_fd_map_binding),
          "multi-tier model binding succeeds through the fd+map API");
    CHECK(g_bound_model_fd == 37 &&
              g_bound_model_map == &model_map_sentinel,
          "multi-tier binding passes the exact fd and model map together");
    CHECK(!ds4_test_bind_model_file_for_map(
                   38, &model_map_sentinel, reject_model_fd_map_binding),
          "multi-tier binding propagates backend failure");
}

static void test_gpu_tp_cpu_moe_offload_planner_and_ranges(void) {
    fprintf(stderr, "RUN: test_gpu_tp_cpu_moe_offload_planner_and_ranges\n");
    ds4_test_fake_tensor tensors[2 + 4 * DS4_N_LAYER_LOCAL];
    uint64_t routed_bytes = 0;
    const int n = build_cpu_moe_offload_model(
            tensors, (int)(sizeof(tensors) / sizeof(tensors[0])),
            &routed_bytes);
    CHECK(n > 0, "CPU MoE synthetic model built");
    if (n <= 0) return;

    const uint64_t expected_routed =
        72ull * 1024ull * 1024ull * 1024ull +
        576ull * 1024ull * 1024ull;
    CHECK(routed_bytes == expected_routed,
          "synthetic routed store is exactly 72.5625 GiB");

    const size_t permanent_half = ds4_test_compute_entry_bytes_sum_gpu_tp(
            tensors, n, 4096, false);
    const size_t cpu_offload = ds4_test_compute_entry_bytes_sum_gpu_tp(
            tensors, n, 4096, true);
    CHECK(permanent_half > cpu_offload,
          "CPU MoE planner removes permanent expert storage");
    CHECK(permanent_half - cpu_offload == routed_bytes / 2u,
          "planner removes the exact permanent half-expert charge");

    int gate_index = -1, up_index = -1, down_index = -1, dense_index = -1;
    for (int i = 0; i < n; i++) {
        if (!strcmp(tensors[i].name, "blk.0.ffn_gate_exps.weight")) gate_index = i;
        if (!strcmp(tensors[i].name, "blk.0.ffn_up_exps.weight")) up_index = i;
        if (!strcmp(tensors[i].name, "blk.0.ffn_down_exps.weight")) down_index = i;
        if (!strcmp(tensors[i].name, "blk.0.attn_q.weight")) dense_index = i;
    }
    CHECK(ds4_test_cpu_moe_tensor_is_cached(tensors, n, gate_index) == 0,
          "per-device cache skips routed gate range");
    CHECK(ds4_test_cpu_moe_tensor_is_cached(tensors, n, up_index) == 0,
          "per-device cache skips routed up range");
    CHECK(ds4_test_cpu_moe_tensor_is_cached(tensors, n, down_index) == 0,
          "per-device cache skips routed down range");
    CHECK(ds4_test_cpu_moe_tensor_is_cached(tensors, n, dense_index) == 1,
          "per-device cache retains non-routed layer range");

    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 2;
    cfg.device_indices[0] = 0;
    cfg.device_indices[1] = 1;
    cfg.vram_bytes[0] = 32ull * 1024ull * 1024ull * 1024ull;
    cfg.vram_bytes[1] = 32ull * 1024ull * 1024ull * 1024ull;
    cfg.safety_margin_bytes = 512ull * 1024ull * 1024ull;

    int placement[DS4_N_ENTRIES] = {0};
    int multi_tier = 0;
    int n_entries = 0;
    const int permanent_rc = ds4_test_classify_multi_tier_with_ctx_cuda_tp(
            tensors, n, &cfg, 4096, placement, &multi_tier, &n_entries);
#ifdef DS4_ROCM_BUILD
    CHECK(permanent_rc != 0,
          "ROCm TP refuses an implicit expert source");
#else
    CHECK(permanent_rc != 0,
          "two 32 GiB GPUs cannot hold permanent routed-expert halves");
#endif

    memset(placement, 0, sizeof(placement));
    multi_tier = 0;
    n_entries = 0;
    const int offload_rc =
        ds4_test_classify_multi_tier_with_ctx_gpu_tp_cpu_moe(
                tensors, n, &cfg, 4096, placement,
                &multi_tier, &n_entries);
    CHECK(offload_rc == 0,
          "two 32 GiB GPUs fit when routed experts use CPU RAM");
    CHECK(multi_tier == 1,
          "paired GPU TP stays multi-tier when all layer homes are tier 0");
    CHECK(n_entries == DS4_N_ENTRIES,
          "CPU MoE placement returns every model entry");
    int cpu_spills = 0;
    int non_home_entries = 0;
    for (int i = 0; i < n_entries; i++) {
        if (placement[i] == DS4_LAYER_PACK_CPU) cpu_spills++;
        if (placement[i] != 0) non_home_entries++;
    }
    CHECK(cpu_spills == 0,
          "expert separation avoids whole-layer CPU spill");
    CHECK(non_home_entries == 0,
          "exact two-card TP places every persistent layer KV cache on tier 0");
    CHECK(!ds4_test_prefill_pipeline_placement_eligible(
                   placement, placement[0]),
          "all-home-tier-0 placement skips the optional prefill pipeline");

#ifdef DS4_ROCM_BUILD
    memset(placement, 0, sizeof(placement));
    multi_tier = 0;
    n_entries = 0;
    const int ssd_rc = ds4_test_classify_multi_tier_with_ctx_gpu_tp_ssd(
            tensors, n, &cfg, 4096, placement, &multi_tier, &n_entries);
    CHECK(ssd_rc == 0,
          "explicit SSD is accepted as the local ROCm TP expert source");
    CHECK(multi_tier == 1 && n_entries == DS4_N_ENTRIES,
          "explicit SSD source retains complete multi-tier placement");
    int ssd_spills = 0;
    for (int i = 0; i < n_entries; i++) {
        if (placement[i] == DS4_LAYER_PACK_CPU) ssd_spills++;
    }
    CHECK(ssd_spills == 0,
          "SSD-sourced routed experts avoid whole-layer CPU spill");
#endif
}

static uint64_t expected_flash_tp_kv_bytes(uint32_t ctx) {
    /* Independent DeepSeek V4 Flash allocation oracle for TP's default
     * 2048-token prefill chunk: 43 raw caches, 21 ratio-4 layers (including
     * indexer state), and 20 ratio-128 layers. */
    const uint32_t prefill_cap = 2048u;
    uint32_t raw_cap = 128u + prefill_cap;
    raw_cap = (raw_cap + 255u) & ~255u;
    if (raw_cap > 8192u) raw_cap = 8192u;
    if (raw_cap > ctx) raw_cap = ctx;

    const uint64_t raw =
        (uint64_t)DS4_N_LAYER_LOCAL * raw_cap * 512u * sizeof(float);
    const uint64_t ratio4_cap = ctx / 4u + 2u;
    const uint64_t ratio128_cap = ctx / 128u + 2u;
    const uint64_t ratio4 =
        21u * ratio4_cap * (512u + 128u) * sizeof(float);
    const uint64_t ratio128 =
        20u * ratio128_cap * 512u * sizeof(float);
    return raw + ratio4 + ratio128;
}

static void test_gpu_tp_kv_reserve_32k_256k(void) {
    fprintf(stderr, "RUN: test_gpu_tp_kv_reserve_32k_256k\n");
    char *old_raw = save_env_value("DS4_METAL_GRAPH_RAW_CAP");
    unsetenv("DS4_METAL_GRAPH_RAW_CAP");
    ds4_test_seed_compress_ratios();

    const uint32_t ctx32k = 32768u;
    const uint32_t ctx256k = 262144u;
    const size_t kv32k = ds4_test_compute_entry_bytes_sum_gpu_tp(
            NULL, 0, (int)ctx32k, true);
    const size_t kv256k = ds4_test_compute_entry_bytes_sum_gpu_tp(
            NULL, 0, (int)ctx256k, true);
    CHECK(kv32k == expected_flash_tp_kv_bytes(ctx32k),
          "32K TP planner charges the exact 0.609 GiB home-tier KV reserve");
    CHECK(kv256k == expected_flash_tp_kv_bytes(ctx256k),
          "256K TP planner charges the exact 3.549 GiB home-tier KV reserve");
    CHECK(kv32k == UINT64_C(653976576),
          "32K TP KV reserve remains pinned to the production shape");
    CHECK(kv256k == UINT64_C(3810190336),
          "256K TP KV reserve remains pinned to the production shape");
    CHECK(kv256k > kv32k,
          "256K context reserves more persistent KV than 32K context");
#ifdef DS4_ROCM_BUILD
    const uint32_t rocm_raw_cap =
        ds4_test_planner_raw_cap((int)ctx256k, 2048u);
    setenv("DS4_METAL_GRAPH_RAW_CAP", "128", 1);
    CHECK(ds4_test_planner_raw_cap((int)ctx256k, 2048u) == rocm_raw_cap,
          "ROCm planner ignores the Metal raw-cap override like runtime");
#endif

    ds4_test_clear_compress_ratios();
    restore_env_value("DS4_METAL_GRAPH_RAW_CAP", old_raw);
}

static void test_dynamic_moe_shared_prefill_accounting(void) {
    fprintf(stderr, "RUN: test_dynamic_moe_shared_prefill_accounting\n");
    const int ctx = 262144;
    const uint32_t prefill = 2048;
    size_t one = 0;
    size_t shared = 0;
    const uint64_t one_unshared =
        ds4_test_dynamic_moe_graph_reserve_bytes(
            ctx, prefill, 1, false, &one, &shared);
    const uint64_t one_shared =
        ds4_test_dynamic_moe_graph_reserve_bytes(
            ctx, prefill, 1, true, NULL, NULL);
    const uint64_t four_unshared =
        ds4_test_dynamic_moe_graph_reserve_bytes(
            ctx, prefill, 4, false, NULL, NULL);
    const uint64_t four_shared =
        ds4_test_dynamic_moe_graph_reserve_bytes(
            ctx, prefill, 4, true, NULL, NULL);

    CHECK(one > 0, "one-session graph reserve is nonzero at 256K");
    CHECK(shared > 0 && shared < one,
          "shared prefill workspace is a strict subset of graph reserve");
    CHECK(one_unshared == one && one_shared == one,
          "one session reserves one graph regardless of sharing flag");
    CHECK(four_unshared == 4u * (uint64_t)one,
          "four unshared sessions reserve four complete graphs");
    CHECK(four_shared == (uint64_t)shared +
                         4u * ((uint64_t)one - shared),
          "four shared sessions reserve prefill once and decode scratch four times");
    CHECK(four_unshared - four_shared == 3u * (uint64_t)shared,
          "shared planner removes exactly three duplicate prefill workspaces");
}

int main(void) {
    test_tensor_to_entry();
    test_null_config();
    test_forced_two_tier_no_spill();
    test_cpu_spill();
    test_zero_budget_guard();
    test_placement_ctx_hint_scales();
    test_pertier_overhead_pushes_to_spill();
    test_no_per_layer_scratch_double_count();
    test_glm_per_layer_cache_accounting();
    test_glm_session_count_accounting();
    test_cuda_tp_prefill_default_accounting();
    test_cuda_tp_output_head_moves_to_lower_half();
    test_rocm_tp_ssd_source_contract();
    test_gpu_tp_cpu_moe_offload_planner_and_ranges();
    test_gpu_tp_kv_reserve_32k_256k();
    test_dynamic_moe_shared_prefill_accounting();

    fprintf(stderr, "\ntest_engine_mgpu_placement: %d/%d checks passed (%d failed)\n",
            g_checks - g_failures, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
