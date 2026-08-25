#define _POSIX_C_SOURCE 200809L
#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x, msg)                                                       \
    do {                                                                    \
        if (!(x)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);  \
            return 1;                                                       \
        }                                                                   \
    } while (0)

enum { GROUP_DIM = 128, RANK = 128, GROUPS = 4, GROUP_CNT = 2, OUT_DIM = 256, ROWS = 3 };
static const float W_SCALE = 0.0078125f;

/* ROCm-only exact oracle; the implementation lives beside the production
 * sorted MoE launch so this test drives the same device bucket kernels. */
int ds4_gpu_test_rocm_moe_sorted_pairs_tensor(
        ds4_gpu_tensor *counts,
        ds4_gpu_tensor *offsets,
        ds4_gpu_tensor *cursors,
        ds4_gpu_tensor *sorted_pairs,
        const ds4_gpu_tensor *selected,
        uint32_t pair_count,
        uint32_t bucket_count);

static void pack_q8(unsigned char *w, uint64_t in_dim, uint64_t out_dim, uint32_t salt) {
    const uint64_t blocks = (in_dim + 31u) / 32u;
    for (uint64_t r = 0; r < out_dim; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            unsigned char *blk = w + (r * blocks + b) * 34u;
            blk[0] = 0x00; blk[1] = 0x20; /* IEEE half 2^-7. */
            int8_t *q = (int8_t *)(blk + 2);
            for (uint32_t j = 0; j < 32; j++) {
                uint32_t h = (uint32_t)r * 0x9e3779b9u ^
                             (uint32_t)b * 0x85ebca6bu ^
                             j * 0xc2b2ae35u ^ salt;
                h ^= h >> 16;
                h *= 0x7feb352du;
                h ^= h >> 15;
                q[j] = (int8_t)((int)(h % 15u) - 7);
            }
        }
    }
}

static void q8_matmul_ref(float *out, const unsigned char *w,
                          uint64_t full_in_dim, uint64_t out_dim,
                          uint64_t k_off, uint64_t k_cnt, const float *x) {
    const uint64_t full_blocks = (full_in_dim + 31u) / 32u;
    const uint64_t block0 = k_off / 32u;
    const uint64_t blocks = k_cnt / 32u;
    int8_t *xq = (int8_t *)malloc((size_t)k_cnt);
    float *scale = (float *)malloc((size_t)blocks * sizeof(float));
    for (uint64_t b = 0; b < blocks; b++) {
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32; j++) {
            amax = fmaxf(amax, fabsf(x[b * 32u + j]));
        }
        float d = amax / 127.0f;
        float inv = d != 0.0f ? 1.0f / d : 0.0f;
        scale[b] = d;
        for (uint32_t j = 0; j < 32; j++) {
            long v = lrintf(x[b * 32u + j] * inv);
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            xq[b * 32u + j] = (int8_t)v;
        }
    }
    for (uint64_t r = 0; r < out_dim; r++) {
        float acc = 0.0f;
        for (uint64_t b = 0; b < blocks; b++) {
            const int8_t *q = (const int8_t *)(
                w + (r * full_blocks + block0 + b) * 34u + 2u);
            int dot = 0;
            for (uint32_t j = 0; j < 32; j++) {
                dot += (int)q[j] * (int)xq[b * 32u + j];
            }
            acc += W_SCALE * scale[b] * (float)dot;
        }
        out[r] = acc;
    }
    free(scale);
    free(xq);
}

static int close_vec(const char *what, const float *got, const float *want,
                     uint64_t n, float tol) {
    float max = 0.0f;
    uint64_t maxi = 0;
    for (uint64_t i = 0; i < n; i++) {
        float d = fabsf(got[i] - want[i]);
        if (d > max) {
            max = d;
            maxi = i;
        }
        if (!isfinite(got[i]) || d > tol + tol * fabsf(want[i])) {
            fprintf(stderr, "FAIL %s i=%llu got=%g want=%g diff=%g max=%g@%llu\n",
                    what, (unsigned long long)i, got[i], want[i], d, max,
                    (unsigned long long)maxi);
            return 0;
        }
    }
    fprintf(stderr, "  %-24s max_abs=%g @ %llu\n", what, max,
            (unsigned long long)maxi);
    return 1;
}

static int exact_two_required(void) {
    const char *value = getenv("DS4_TEST_REQUIRE_EXACT_TWO");
    return value && strcmp(value, "1") == 0;
}

/* Returns the number of usable devices, or -1 when exact release topology was
 * requested but the visible device set is not exactly {gfx1030:0,gfx1030:1}. */
static int compatible_devices(int devices[2]) {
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
    return found;
}

static int check_moe_sorted_negative_ids(int tier, int physical_device) {
    enum {
        SORT_TOKENS = 32,
        SORT_EXPERTS_PER_TOKEN = 6,
        SORT_BUCKETS = 4,
        SORT_PAIRS = SORT_TOKENS * SORT_EXPERTS_PER_TOKEN,
    };
    static const int32_t token_selected[SORT_EXPERTS_PER_TOKEN] = {
        0, -1, 2, -1, 3, 1,
    };
    int32_t selected_host[SORT_PAIRS];
    uint32_t counts_host[SORT_BUCKETS];
    uint32_t offsets_host[SORT_BUCKETS + 1];
    uint32_t sorted_host[SORT_PAIRS];
    uint32_t sorted_init[SORT_PAIRS];
    uint32_t expected_sorted[SORT_PAIRS];
    static const uint32_t expected_counts[SORT_BUCKETS] = {
        SORT_TOKENS, SORT_TOKENS, SORT_TOKENS, SORT_TOKENS,
    };
    static const uint32_t expected_offsets[SORT_BUCKETS + 1] = {
        0u, SORT_TOKENS, 2u * SORT_TOKENS,
        3u * SORT_TOKENS, 4u * SORT_TOKENS,
    };
    for (uint32_t token = 0; token < SORT_TOKENS; token++) {
        memcpy(selected_host + (uint64_t)token * SORT_EXPERTS_PER_TOKEN,
               token_selected, sizeof(token_selected));
    }
    for (uint32_t pair = 0; pair < SORT_PAIRS; pair++) {
        sorted_init[pair] = UINT32_MAX;
        expected_sorted[pair] = UINT32_MAX;
    }
    for (uint32_t token = 0; token < SORT_TOKENS; token++) {
        expected_sorted[token] =
            token * SORT_EXPERTS_PER_TOKEN;
        expected_sorted[SORT_TOKENS + token] =
            token * SORT_EXPERTS_PER_TOKEN + 5u;
        expected_sorted[2u * SORT_TOKENS + token] =
            token * SORT_EXPERTS_PER_TOKEN + 2u;
        expected_sorted[3u * SORT_TOKENS + token] =
            token * SORT_EXPERTS_PER_TOKEN + 4u;
    }

    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc_ptr_on(
        tier, sizeof(selected_host));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc_ptr_on(
        tier, sizeof(counts_host));
    ds4_gpu_tensor *offsets = ds4_gpu_tensor_alloc_ptr_on(
        tier, sizeof(offsets_host));
    ds4_gpu_tensor *cursors = ds4_gpu_tensor_alloc_ptr_on(
        tier, sizeof(counts_host));
    ds4_gpu_tensor *sorted = ds4_gpu_tensor_alloc_ptr_on(
        tier, sizeof(sorted_host));
    int ok = selected && counts && offsets && cursors && sorted;
    if (!ok) {
        fprintf(stderr,
                "FAIL: sorted MoE tier %d tensor allocation\n", tier);
        goto cleanup;
    }
    ok = ds4_gpu_tensor_write(
             selected, 0u, selected_host, sizeof(selected_host)) &&
         ds4_gpu_tensor_write(
             sorted, 0u, sorted_init, sizeof(sorted_init));
    if (!ok) {
        fprintf(stderr, "FAIL: sorted MoE tier %d input write\n", tier);
        goto cleanup;
    }
    ok = ds4_gpu_test_rocm_moe_sorted_pairs_tensor(
        counts, offsets, cursors, sorted, selected,
        SORT_PAIRS, SORT_BUCKETS);
    if (!ok) {
        fprintf(stderr, "FAIL: sorted MoE tier %d launch\n", tier);
        goto cleanup;
    }
    ok = ds4_gpu_tensor_read(
             counts, 0u, counts_host, sizeof(counts_host)) &&
         ds4_gpu_tensor_read(
             offsets, 0u, offsets_host, sizeof(offsets_host)) &&
         ds4_gpu_tensor_read(
             sorted, 0u, sorted_host, sizeof(sorted_host));
    if (!ok) {
        fprintf(stderr, "FAIL: sorted MoE tier %d output read\n", tier);
        goto cleanup;
    }
    if (memcmp(counts_host, expected_counts, sizeof(counts_host)) != 0) {
        fprintf(stderr,
                "FAIL: sorted MoE tier %d counts got={%u,%u,%u,%u}\n",
                tier, counts_host[0], counts_host[1], counts_host[2],
                counts_host[3]);
        ok = 0;
        goto cleanup;
    }
    if (memcmp(offsets_host, expected_offsets, sizeof(offsets_host)) != 0) {
        fprintf(stderr,
                "FAIL: sorted MoE tier %d offsets "
                "got={%u,%u,%u,%u,%u}\n",
                tier, offsets_host[0], offsets_host[1], offsets_host[2],
                offsets_host[3], offsets_host[4]);
        ok = 0;
        goto cleanup;
    }
    for (uint32_t pair = 0; pair < SORT_PAIRS; pair++) {
        if (sorted_host[pair] != expected_sorted[pair]) {
            fprintf(stderr,
                    "FAIL: sorted MoE tier %d pair[%u]=%u expected=%u\n",
                    tier, pair, sorted_host[pair], expected_sorted[pair]);
            ok = 0;
            goto cleanup;
        }
    }
    fprintf(stderr,
            "  sorted MoE -1 IDs      tier %d / HIP %d exact "
            "(%u valid, %u ignored)\n",
            tier, physical_device, 4u * SORT_TOKENS,
            2u * SORT_TOKENS);

cleanup:
    ds4_gpu_tensor_free(sorted);
    ds4_gpu_tensor_free(cursors);
    ds4_gpu_tensor_free(offsets);
    ds4_gpu_tensor_free(counts);
    ds4_gpu_tensor_free(selected);
    return ok;
}

static int run_indexer_decode_wave_rows_case(
        int tier,
        int physical_device,
        ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index,
        float *reference,
        float *got,
        uint32_t n_rows,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t pos,
        uint32_t ratio,
        float scale,
        const char *fixture) {
    int ok = setenv("DS4_ROCM_DISABLE_INDEXER_DECODE_WAVE_ROWS",
                    "1", 1) == 0;
    if (ok) ok = ds4_gpu_set_current_device(tier) == 0;
    if (ok) {
        ok = ds4_gpu_indexer_scores_decode_batch_tensor(
                 scores, q, weights, index, n_rows, 1u, pos,
                 n_heads, head_dim, ratio, scale) &&
             ds4_gpu_tensor_read(scores, 0u, reference,
                                 (uint64_t)n_rows * sizeof(*reference));
    }
    if (unsetenv("DS4_ROCM_DISABLE_INDEXER_DECODE_WAVE_ROWS") != 0) {
        ok = 0;
    }
    if (ok) ok = ds4_gpu_set_current_device(tier) == 0;
    if (ok) {
        ok = ds4_gpu_indexer_scores_decode_batch_tensor(
                 scores, q, weights, index, n_rows, 1u, pos,
                 n_heads, head_dim, ratio, scale) &&
             ds4_gpu_tensor_read(scores, 0u, got,
                                 (uint64_t)n_rows * sizeof(*got));
    }
    if (!ok) return 0;

    if (memcmp(reference, got, (size_t)n_rows * sizeof(*got)) != 0) {
        for (uint32_t row = 0; row < n_rows; row++) {
            if (memcmp(&reference[row], &got[row], sizeof(got[row])) != 0) {
                fprintf(stderr,
                        "FAIL: indexer wave-row tier %d fixture %s "
                        "scale=%a row %u got=%a reference=%a\n",
                        tier, fixture, scale, row, got[row], reference[row]);
                break;
            }
        }
        return 0;
    }

    const uint32_t visible = ratio ? (pos + 1u) / ratio : n_rows;
    uint32_t finite_nonzero = 0;
    for (uint32_t row = 0; row < n_rows; row++) {
        if (row < visible) {
            if (!isfinite(got[row])) {
                fprintf(stderr,
                        "FAIL: indexer wave-row tier %d fixture %s "
                        "visible row %u is not finite\n",
                        tier, fixture, row);
                return 0;
            }
            if (got[row] != 0.0f) finite_nonzero++;
        } else if (!isinf(got[row]) || !signbit(got[row])) {
            fprintf(stderr,
                    "FAIL: indexer wave-row tier %d fixture %s "
                    "causal row %u is not -infinity (got=%a)\n",
                    tier, fixture, row, got[row]);
            return 0;
        }
    }
    if (finite_nonzero == 0u) {
        fprintf(stderr,
                "FAIL: indexer wave-row tier %d fixture %s has no "
                "nonzero visible score\n",
                tier, fixture);
        return 0;
    }
    fprintf(stderr,
            "  indexer wave rows      tier %d / HIP %d exact "
            "(%s, scale=%a, %u rows, causal tail)\n",
            tier, physical_device, fixture, scale, n_rows);
    return 1;
}

static int check_indexer_decode_wave_rows(int tier, int physical_device) {
    enum {
        INDEX_ROWS = 1031,
        INDEX_HEADS = 64,
        INDEX_DIM = 128,
        INDEX_POS = 2048,
        INDEX_RATIO = 4,
    };
    const uint64_t q_count = (uint64_t)INDEX_HEADS * INDEX_DIM;
    const uint64_t index_count = (uint64_t)INDEX_ROWS * INDEX_DIM;
    float *q = (float *)malloc((size_t)q_count * sizeof(*q));
    float *weights = (float *)malloc(INDEX_HEADS * sizeof(*weights));
    float *index = (float *)malloc((size_t)index_count * sizeof(*index));
    float *reference = (float *)malloc(INDEX_ROWS * sizeof(*reference));
    float *got = (float *)malloc(INDEX_ROWS * sizeof(*got));
    if (!q || !weights || !index || !reference || !got) {
        free(got);
        free(reference);
        free(index);
        free(weights);
        free(q);
        return 0;
    }
    for (uint64_t i = 0; i < q_count; i++) {
        q[i] = (float)((int)((i * 37u + 11u) % 257u) - 128) / 257.0f;
    }
    for (uint32_t h = 0; h < INDEX_HEADS; h++) {
        weights[h] = 0.01f + (float)((h * 13u + 5u) % 31u) / 127.0f;
    }
    for (uint64_t i = 0; i < index_count; i++) {
        index[i] =
            (float)((int)((i * 29u + i / INDEX_DIM * 7u) % 263u) - 131) /
            263.0f;
    }

    ds4_gpu_tensor *q_t = ds4_gpu_tensor_alloc_ptr_on(
        tier, q_count * sizeof(*q));
    ds4_gpu_tensor *weights_t = ds4_gpu_tensor_alloc_ptr_on(
        tier, INDEX_HEADS * sizeof(*weights));
    ds4_gpu_tensor *index_t = ds4_gpu_tensor_alloc_ptr_on(
        tier, index_count * sizeof(*index));
    ds4_gpu_tensor *scores_t = ds4_gpu_tensor_alloc_ptr_on(
        tier, INDEX_ROWS * sizeof(*got));
    int ok = q_t && weights_t && index_t && scores_t;
    if (ok) {
        ok = ds4_gpu_tensor_write(q_t, 0u, q, q_count * sizeof(*q)) &&
             ds4_gpu_tensor_write(weights_t, 0u, weights,
                                  INDEX_HEADS * sizeof(*weights)) &&
             ds4_gpu_tensor_write(index_t, 0u, index,
                                  index_count * sizeof(*index));
    }
    const float production_scale =
        1.0f / sqrtf((float)(INDEX_DIM * INDEX_HEADS));
    if (ok) {
        ok = run_indexer_decode_wave_rows_case(
                tier, physical_device, scores_t, q_t, weights_t, index_t,
                reference, got, INDEX_ROWS, INDEX_HEADS, INDEX_DIM,
                INDEX_POS, INDEX_RATIO, production_scale,
                "production deterministic");
    }
    if (ok) {
        ok = run_indexer_decode_wave_rows_case(
                tier, physical_device, scores_t, q_t, weights_t, index_t,
                reference, got, INDEX_ROWS, INDEX_HEADS, INDEX_DIM,
                INDEX_POS, INDEX_RATIO, 0.01337f,
                "non-power deterministic");
    }

    /* Make each four-head group cancellation-sensitive.  The two large
     * opposite terms erase the preceding small term in sequential FP32,
     * leaving only the final small term.  Reassociation or contraction in
     * either implementation changes the score.  Adjacent rows use neighboring
     * floats for the key, producing a near-tie at production scale. */
    if (ok) {
        memset(q, 0, (size_t)q_count * sizeof(*q));
        memset(weights, 0, INDEX_HEADS * sizeof(*weights));
        memset(index, 0, (size_t)index_count * sizeof(*index));
        for (uint32_t h = 0; h < INDEX_HEADS; h++) {
            q[(uint64_t)h * INDEX_DIM] = 1.0f;
            switch (h & 3u) {
                case 0u: weights[h] = 0x1p24f; break;
                case 1u: weights[h] = 1.0f; break;
                case 2u: weights[h] = -0x1p24f; break;
                default: weights[h] = 1.0f; break;
            }
        }
        const float adjacent = nextafterf(1.0f, 2.0f);
        for (uint32_t row = 0; row < INDEX_ROWS; row++) {
            index[(uint64_t)row * INDEX_DIM] =
                (row & 1u) ? adjacent : 1.0f;
        }
        ok = ds4_gpu_tensor_write(q_t, 0u, q, q_count * sizeof(*q)) &&
             ds4_gpu_tensor_write(weights_t, 0u, weights,
                                  INDEX_HEADS * sizeof(*weights)) &&
             ds4_gpu_tensor_write(index_t, 0u, index,
                                  index_count * sizeof(*index));
    }
    if (ok) {
        ok = run_indexer_decode_wave_rows_case(
                tier, physical_device, scores_t, q_t, weights_t, index_t,
                reference, got, INDEX_ROWS, INDEX_HEADS, INDEX_DIM,
                INDEX_POS, INDEX_RATIO, production_scale,
                "production cancellation/near-tie");
    }
    if (ok) {
        float max_abs = 0.0f;
        const uint32_t visible = (INDEX_POS + 1u) / INDEX_RATIO;
        for (uint32_t row = 0; row < visible; row++) {
            const float value = fabsf(reference[row]);
            if (value > max_abs) max_abs = value;
        }
        if (!(max_abs > 0.0f && max_abs < 1.0f)) {
            fprintf(stderr,
                    "FAIL: indexer cancellation fixture tier %d did not "
                    "retain a small nonzero residual (max_abs=%a)\n",
                    tier, max_abs);
            ok = 0;
        } else {
            fprintf(stderr,
                    "  indexer cancellation  tier %d / HIP %d residual "
                    "max_abs=%a adjacent={%a,%a}\n",
                    tier, physical_device, max_abs,
                    reference[0], reference[1]);
        }
    }

    ds4_gpu_tensor_free(scores_t);
    ds4_gpu_tensor_free(index_t);
    ds4_gpu_tensor_free(weights_t);
    ds4_gpu_tensor_free(q_t);
    free(got);
    free(reference);
    free(index);
    free(weights);
    free(q);
    return ok;
}

/* The delayed TP reduction keeps the peer routed vector separate until the
 * shared-down/HC tail.  Compare it byte-for-byte with the production order:
 * first form (home + peer), then add that routed sum to shared-down.  Values
 * at d % 4 == 0 are deliberately cancellation-sensitive, so a kernel that
 * reassociates this as (shared + home) + peer will fail the exact check. */
static int check_shared_down_delayed_reduce(
        const unsigned char *model,
        uint64_t model_size,
        uint64_t weight_offset,
        const int devices[2]) {
    enum { HC = 4, SHARED_DIM = GROUPS * RANK };
    const uint64_t routed_bytes = (uint64_t)OUT_DIM * sizeof(float);
    const uint64_t hc_bytes = (uint64_t)HC * OUT_DIM * sizeof(float);
    const uint64_t split_count = 2u * HC + HC * HC;

    float shared_mid[SHARED_DIM];
    float home[OUT_DIM];
    float peer[OUT_DIM];
    float residual[HC * OUT_DIM];
    float split[2u * HC + HC * HC];
    float ref_shared[OUT_DIM];
    float ref_hc[HC * OUT_DIM];
    float fused_shared[OUT_DIM];
    float fused_hc[HC * OUT_DIM];
    for (uint32_t i = 0; i < SHARED_DIM; i++) {
        shared_mid[i] = (float)((int)((i * 29u + 7u) % 257u) - 128) /
                        113.0f;
    }
    for (uint32_t d = 0; d < OUT_DIM; d++) {
        switch (d & 3u) {
            case 0u:
                home[d] = 0x1.5af1d8p+66f;
                peer[d] = -0x1.5af1d8p+66f;
                break;
            case 1u:
                home[d] = (float)((int)(d % 31u) - 15) / 17.0f;
                peer[d] = (float)((int)(d % 19u) - 9) / 23.0f;
                break;
            case 2u:
                home[d] = 4096.0f + (float)(d & 15u);
                peer[d] = -4096.0f;
                break;
            default:
                home[d] = -0.0f;
                peer[d] = (float)((int)(d % 11u) - 5) / 8.0f;
                break;
        }
    }
    memset(residual, 0, sizeof(residual));
    memset(split, 0, sizeof(split));
    split[HC + 0u] = 1.0f;
    split[HC + 1u] = -1.0f;
    split[HC + 2u] = 0.5f;
    split[HC + 3u] = 2.0f;

    for (int side = 0; side < 2; side++) {
        const int tier = side;
        const int peer_tier = side ^ 1;
        ds4_gpu_tensor *shared_mid_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, sizeof(shared_mid));
        ds4_gpu_tensor *home_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, routed_bytes);
        ds4_gpu_tensor *peer_t = ds4_gpu_tensor_alloc_ptr_on(
            peer_tier, routed_bytes);
        ds4_gpu_tensor *peer_tmp_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, routed_bytes);
        ds4_gpu_tensor *routed_sum_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, routed_bytes);
        ds4_gpu_tensor *ref_shared_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, routed_bytes);
        ds4_gpu_tensor *ref_hc_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, hc_bytes);
        ds4_gpu_tensor *fused_shared_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, routed_bytes);
        ds4_gpu_tensor *fused_hc_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, hc_bytes);
        ds4_gpu_tensor *residual_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, hc_bytes);
        ds4_gpu_tensor *split_t = ds4_gpu_tensor_alloc_ptr_on(
            tier, split_count * sizeof(float));
        CHECK(shared_mid_t && home_t && peer_t && peer_tmp_t && routed_sum_t &&
              ref_shared_t && ref_hc_t && fused_shared_t && fused_hc_t &&
              residual_t && split_t,
              "delayed shared-down tensor allocation");
        CHECK(ds4_gpu_tensor_write(shared_mid_t, 0u, shared_mid,
                                   sizeof(shared_mid)) &&
              ds4_gpu_tensor_write(home_t, 0u, home, sizeof(home)) &&
              ds4_gpu_tensor_write(peer_t, 0u, peer, sizeof(peer)) &&
              ds4_gpu_tensor_write(residual_t, 0u, residual,
                                   sizeof(residual)) &&
              ds4_gpu_tensor_write(split_t, 0u, split, sizeof(split)),
              "write delayed shared-down inputs");

        hipPointerAttribute_t peer_attr;
        hipPointerAttribute_t tmp_attr;
        memset(&peer_attr, 0, sizeof(peer_attr));
        memset(&tmp_attr, 0, sizeof(tmp_attr));
        CHECK(hipPointerGetAttributes(&peer_attr, peer_t->ptr) == hipSuccess &&
              hipPointerGetAttributes(&tmp_attr, peer_tmp_t->ptr) ==
                  hipSuccess &&
              peer_attr.type == hipMemoryTypeDevice &&
              tmp_attr.type == hipMemoryTypeDevice &&
              peer_attr.device == devices[peer_tier] &&
              tmp_attr.device == devices[tier] &&
              peer_attr.device != tmp_attr.device,
              "delayed reduction peer staging has distinct physical owners");
        CHECK(ds4_gpu_tensor_copy_xdev(peer_tmp_t, peer_t, routed_bytes),
              "stage delayed routed peer vector");

        CHECK(ds4_gpu_set_current_device(tier) == 0,
              "select explicit reduction tier");
        CHECK(ds4_gpu_add_tensor(routed_sum_t, home_t, peer_tmp_t, OUT_DIM),
              "form explicit routed sum");
        CHECK(ds4_gpu_shared_down_hc_expand_q8_0_tensor(
                  ref_hc_t, ref_shared_t, model, model_size, weight_offset,
                  SHARED_DIM, OUT_DIM, shared_mid_t, routed_sum_t, residual_t,
                  split_t, OUT_DIM, HC),
              "reference shared-down after explicit routed reduction");
        CHECK(ds4_gpu_tensor_read(ref_shared_t, 0u, ref_shared,
                                  sizeof(ref_shared)) &&
              ds4_gpu_tensor_read(ref_hc_t, 0u, ref_hc, sizeof(ref_hc)),
              "read explicit shared-down reference");

        /* Deliberately leave the peer selected.  The public ROCm helper owns
         * activation of the output tensor's device and restores the caller's
         * physical context after enqueueing its kernels. */
        CHECK(ds4_gpu_set_current_device(peer_tier) == 0,
              "select opposite tier before delayed helper");
        CHECK(ds4_gpu_shared_down_hc_expand_add_q8_0_tensor(
                  fused_hc_t, fused_shared_t, model, model_size, weight_offset,
                  SHARED_DIM, OUT_DIM, shared_mid_t, home_t, peer_tmp_t,
                  residual_t, split_t, OUT_DIM, HC),
              "fused delayed shared-down routed reduction");
        int active_physical = -1;
        CHECK(hipGetDevice(&active_physical) == hipSuccess &&
              active_physical == devices[peer_tier],
              "delayed helper restores prior physical device");
        CHECK(ds4_gpu_tensor_read(fused_shared_t, 0u, fused_shared,
                                  sizeof(fused_shared)) &&
              ds4_gpu_tensor_read(fused_hc_t, 0u, fused_hc,
                                  sizeof(fused_hc)),
              "read fused delayed shared-down result");
        CHECK(memcmp(fused_shared, ref_shared, sizeof(ref_shared)) == 0,
              "delayed helper preserves shared-down output bits");
        CHECK(memcmp(fused_hc, ref_hc, sizeof(ref_hc)) == 0,
              "delayed helper preserves routed reduction order exactly");

        CHECK(!ds4_gpu_shared_down_hc_expand_add_q8_0_tensor(
                  fused_hc_t, fused_shared_t, model, model_size, weight_offset,
                  SHARED_DIM, OUT_DIM, shared_mid_t, home_t, peer_t,
                  residual_t, split_t, OUT_DIM, HC),
              "reject unstaged cross-tier routed add tensor");
        CHECK(hipGetDevice(&active_physical) == hipSuccess &&
              active_physical == devices[peer_tier],
              "rejected mixed-tier helper preserves active device");

        fprintf(stderr,
                "  delayed shared-down    tier %d / HIP %d exact "
                "(shared + (home + peer))\n",
                tier, devices[tier]);
        ds4_gpu_tensor_free(split_t);
        ds4_gpu_tensor_free(residual_t);
        ds4_gpu_tensor_free(fused_hc_t);
        ds4_gpu_tensor_free(fused_shared_t);
        ds4_gpu_tensor_free(ref_hc_t);
        ds4_gpu_tensor_free(ref_shared_t);
        ds4_gpu_tensor_free(routed_sum_t);
        ds4_gpu_tensor_free(peer_tmp_t);
        ds4_gpu_tensor_free(peer_t);
        ds4_gpu_tensor_free(home_t);
        ds4_gpu_tensor_free(shared_mid_t);
    }
    return 1;
}

int main(void) {
    int devices[2] = {-1, -1};
    const int found = compatible_devices(devices);
    if (found < 0) return 1;
    if (found == 0) {
        fprintf(stderr, "SKIP: need a visible gfx1030 wave32 device\n");
        return 0;
    }
    const int n_tiers = found >= 2 ? 2 : 1;
    if (exact_two_required() && n_tiers != 2) {
        fprintf(stderr,
                "FAIL: exact-pair release test cannot use the one-card "
                "kernel fallback\n");
        return 1;
    }
    const int peer_tier = n_tiers == 2 ? 1 : 0;
    const uint64_t low_total = (uint64_t)GROUPS * RANK;
    const uint64_t low_half = (uint64_t)GROUP_CNT * RANK;
    const uint64_t a_blocks = GROUP_DIM / 32u;
    const uint64_t b_blocks = low_total / 32u;
    const uint64_t a_bytes = low_total * a_blocks * 34u;
    const uint64_t b_off = a_bytes;
    const uint64_t b_bytes = OUT_DIM * b_blocks * 34u;
    const uint64_t model_size = a_bytes + b_bytes;
    unsigned char *model = (unsigned char *)malloc((size_t)model_size);
    CHECK(model, "model allocation");
    pack_q8(model, GROUP_DIM, low_total, 0x12345678u);
    pack_q8(model + b_off, low_total, OUT_DIM, 0xabcdef01u);

    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = n_tiers;
    for (int tier = 0; tier < n_tiers; tier++) {
        cfg.device_indices[tier] = devices[tier];
        cfg.vram_bytes[tier] = 512u * 1024u * 1024u;
    }
    CHECK(ds4_gpu_init_multi(&cfg), "ROCm multi-device init");
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(false);
    if (n_tiers == 2) {
        CHECK(ds4_gpu_register_model_map_no_copy(model, model_size),
              "register model without full copy");
        for (int tier = 0; tier < n_tiers; tier++) {
            ds4_tensor_range range = {0u, model_size, devices[tier]};
            CHECK(ds4_gpu_device_cache_tensors(devices[tier], &range, 1) == 0,
                  "install per-device model cache");
            void *weight_ptr = NULL;
            hipPointerAttribute_t attr;
            memset(&attr, 0, sizeof(attr));
            CHECK(ds4_gpu_lookup_cache_strict(0u, a_bytes, devices[tier],
                                              &weight_ptr),
                  "strict per-device A lookup");
            CHECK(hipPointerGetAttributes(&attr, weight_ptr) == hipSuccess &&
                  attr.type == hipMemoryTypeDevice &&
                  attr.device == devices[tier],
                  "weight cache is physical device VRAM");
            fprintf(stderr,
                    "  tier %d weights: HIP device %d, device VRAM pointer %p\n",
                    tier, attr.device, weight_ptr);
        }
    } else {
        CHECK(ds4_gpu_set_model_map(model, model_size), "set model map");
    }
    for (int tier = 0; tier < n_tiers; tier++) {
        CHECK(check_moe_sorted_negative_ids(tier, devices[tier]),
              "sorted MoE mixed valid/-1 IDs");
        CHECK(check_indexer_decode_wave_rows(tier, devices[tier]),
              "RDNA2 indexer decode wave-row parity");
    }

    float heads_host[ROWS * GROUPS * GROUP_DIM];
    float low_ref[ROWS * GROUPS * RANK];
    for (uint64_t i = 0; i < (uint64_t)ROWS * GROUPS * GROUP_DIM; i++) {
        heads_host[i] =
            (float)((int)(i * 17u % 251u) - 125) / 137.0f;
    }
    for (uint32_t token = 0; token < ROWS; token++) {
        for (uint32_t group = 0; group < GROUPS; group++) {
            q8_matmul_ref(
                low_ref + ((uint64_t)token * GROUPS + group) * RANK,
                model + (uint64_t)group * RANK * a_blocks * 34u,
                GROUP_DIM, RANK, 0u, GROUP_DIM,
                heads_host + ((uint64_t)token * GROUPS + group) * GROUP_DIM);
        }
    }

    ds4_gpu_tensor *heads0 = ds4_gpu_tensor_alloc_ptr_on(
        0, sizeof(heads_host));
    ds4_gpu_tensor *heads1 = ds4_gpu_tensor_alloc_ptr_on(
        peer_tier, sizeof(heads_host));
    ds4_gpu_tensor *low0 = ds4_gpu_tensor_alloc_ptr_on(
        0, (uint64_t)ROWS * low_half * sizeof(float));
    ds4_gpu_tensor *low1 = ds4_gpu_tensor_alloc_ptr_on(
        peer_tier, (uint64_t)ROWS * low_half * sizeof(float));
    ds4_gpu_tensor *part0 = ds4_gpu_tensor_alloc_ptr_on(
        0, (uint64_t)ROWS * OUT_DIM * sizeof(float));
    ds4_gpu_tensor *part1 = ds4_gpu_tensor_alloc_ptr_on(
        peer_tier, (uint64_t)ROWS * OUT_DIM * sizeof(float));
    CHECK(heads0 && heads1 && low0 && low1 && part0 && part1,
          "tier tensor allocation");
    CHECK(ds4_gpu_tensor_write(heads0, 0u, heads_host, sizeof(heads_host)),
          "write tier 0 heads");
    CHECK(ds4_gpu_tensor_write(heads1, 0u, heads_host, sizeof(heads_host)),
          "write peer heads");

    CHECK(ds4_gpu_attention_output_low_q8_rows_exact_tensor(
              low0, model, model_size, 0u, GROUP_DIM, RANK,
              GROUPS, 0u, GROUP_CNT, heads0, ROWS),
          "multi-row attention A tier 0");
    CHECK(ds4_gpu_attention_output_low_q8_rows_exact_tensor(
              low1, model, model_size, 0u, GROUP_DIM, RANK,
              GROUPS, GROUP_CNT, GROUP_CNT, heads1, ROWS),
          "multi-row attention A peer tier");
    CHECK(ds4_gpu_matmul_q8_0_kslice_rows_tensor(
              part0, model, model_size, b_off, low_total, OUT_DIM,
              0u, low_half, low0, ROWS),
          "multi-row B K-slice tier 0");
    CHECK(ds4_gpu_matmul_q8_0_kslice_rows_tensor(
              part1, model, model_size, b_off, low_total, OUT_DIM,
              low_half, low_half, low1, ROWS),
          "multi-row B K-slice peer tier");

    float low0_host[ROWS * GROUP_CNT * RANK];
    float low1_host[ROWS * GROUP_CNT * RANK];
    float part0_host[ROWS * OUT_DIM];
    float part1_host[ROWS * OUT_DIM];
    CHECK(ds4_gpu_tensor_read(low0, 0u, low0_host, sizeof(low0_host)),
          "read tier 0 low");
    CHECK(ds4_gpu_tensor_read(low1, 0u, low1_host, sizeof(low1_host)),
          "read peer low");
    CHECK(ds4_gpu_tensor_read(part0, 0u, part0_host, sizeof(part0_host)),
          "read tier 0 partial");
    CHECK(ds4_gpu_tensor_read(part1, 0u, part1_host, sizeof(part1_host)),
          "read peer partial");

    float want0[OUT_DIM], want1[OUT_DIM], want_sum[OUT_DIM];
    float got_sum[OUT_DIM];
    for (uint32_t token = 0; token < ROWS; token++) {
        CHECK(close_vec("attention A tier 0",
                        low0_host + (uint64_t)token * low_half,
                        low_ref + (uint64_t)token * low_total,
                        low_half, 2.0e-5f),
              "tier 0 attention A parity");
        CHECK(close_vec("attention A peer",
                        low1_host + (uint64_t)token * low_half,
                        low_ref + (uint64_t)token * low_total + low_half,
                        low_half, 2.0e-5f),
              "peer attention A parity");
        q8_matmul_ref(want0, model + b_off, low_total, OUT_DIM,
                      0u, low_half,
                      low_ref + (uint64_t)token * low_total);
        q8_matmul_ref(want1, model + b_off, low_total, OUT_DIM,
                      low_half, low_half,
                      low_ref + (uint64_t)token * low_total + low_half);
        for (uint32_t i = 0; i < OUT_DIM; i++) {
            want_sum[i] = want0[i] + want1[i];
            got_sum[i] = part0_host[(uint64_t)token * OUT_DIM + i] +
                         part1_host[(uint64_t)token * OUT_DIM + i];
        }
        CHECK(close_vec("attention B tier 0",
                        part0_host + (uint64_t)token * OUT_DIM,
                        want0, OUT_DIM, 3.0e-5f),
              "tier 0 B parity");
        CHECK(close_vec("attention B peer",
                        part1_host + (uint64_t)token * OUT_DIM,
                        want1, OUT_DIM, 3.0e-5f),
              "peer B parity");
        CHECK(close_vec("attention B sum", got_sum, want_sum,
                        OUT_DIM, 4.0e-5f),
              "summed B parity");
    }

    /* Exercise the fused one-row entry point used by decode. */
    ds4_gpu_tensor *heads0_row = ds4_gpu_tensor_view(
        heads0, 0u, (uint64_t)GROUPS * GROUP_DIM * sizeof(float));
    ds4_gpu_tensor *heads1_row = ds4_gpu_tensor_view(
        heads1, 0u, (uint64_t)GROUPS * GROUP_DIM * sizeof(float));
    ds4_gpu_tensor *low0_row = ds4_gpu_tensor_view(
        low0, 0u, low_half * sizeof(float));
    ds4_gpu_tensor *low1_row = ds4_gpu_tensor_view(
        low1, 0u, low_half * sizeof(float));
    ds4_gpu_tensor *part0_row = ds4_gpu_tensor_view(
        part0, 0u, OUT_DIM * sizeof(float));
    ds4_gpu_tensor *part1_row = ds4_gpu_tensor_view(
        part1, 0u, OUT_DIM * sizeof(float));
    CHECK(heads0_row && heads1_row && low0_row && low1_row &&
          part0_row && part1_row, "decode tensor views");
    CHECK(ds4_gpu_attention_output_q8_tp_tensor(
              part0_row, low0_row, model, model_size, 0u, b_off,
              GROUP_DIM, RANK, GROUPS, 0u, GROUP_CNT, OUT_DIM,
              heads0_row),
          "fused decode TP tier 0");
    CHECK(ds4_gpu_attention_output_q8_tp_tensor(
              part1_row, low1_row, model, model_size, 0u, b_off,
              GROUP_DIM, RANK, GROUPS, GROUP_CNT, GROUP_CNT, OUT_DIM,
              heads1_row),
          "fused decode TP peer tier");
    CHECK(ds4_gpu_tensor_read(part0_row, 0u, part0_host,
                              OUT_DIM * sizeof(float)),
          "read fused tier 0");
    CHECK(ds4_gpu_tensor_read(part1_row, 0u, part1_host,
                              OUT_DIM * sizeof(float)),
          "read fused peer");
    q8_matmul_ref(want0, model + b_off, low_total, OUT_DIM,
                  0u, low_half, low_ref);
    q8_matmul_ref(want1, model + b_off, low_total, OUT_DIM,
                  low_half, low_half, low_ref + low_half);
    for (uint32_t i = 0; i < OUT_DIM; i++) {
        want_sum[i] = want0[i] + want1[i];
        got_sum[i] = part0_host[i] + part1_host[i];
    }
    CHECK(close_vec("fused decode TP sum", got_sum, want_sum,
                    OUT_DIM, 4.0e-5f),
          "fused decode parity");
    if (n_tiers == 2) {
        /* Production TP can let the partner kernel read the home-tier heads
         * directly instead of copying the tail to a partner allocation.  The
         * wrapper must accept that cross-tier descriptor only after the live
         * P2P direction has been data-validated. */
        hipPointerAttribute_t heads_attr;
        hipPointerAttribute_t low_attr;
        memset(&heads_attr, 0, sizeof(heads_attr));
        memset(&low_attr, 0, sizeof(low_attr));
        CHECK(hipPointerGetAttributes(&heads_attr, heads0_row->ptr) ==
                  hipSuccess &&
              hipPointerGetAttributes(&low_attr, low1_row->ptr) ==
                  hipSuccess &&
              heads_attr.type == hipMemoryTypeDevice &&
              low_attr.type == hipMemoryTypeDevice &&
              heads_attr.device == devices[0] &&
              low_attr.device == devices[peer_tier],
              "direct peer-read tensors have distinct physical owners");
        CHECK(g_gpu_peer_ok[peer_tier][0],
              "peer executor can read home-tier heads");
        CHECK(ds4_gpu_tensor_wait_xdev(heads0_row, peer_tier),
              "publish home-tier heads to peer executor");
        CHECK(ds4_gpu_set_current_device(peer_tier) == 0,
              "select peer executor for direct heads read");
        CHECK(ds4_gpu_attention_output_q8_tp_tensor(
                  part1_row, low1_row, model, model_size, 0u, b_off,
                  GROUP_DIM, RANK, GROUPS, GROUP_CNT, GROUP_CNT, OUT_DIM,
                  heads0_row),
              "fused decode TP direct peer heads read");
        CHECK(ds4_gpu_tensor_read(part1_row, 0u, part1_host,
                                  OUT_DIM * sizeof(float)),
              "read direct peer-heads partial");
        CHECK(close_vec("fused decode peer read", part1_host, want1,
                        OUT_DIM, 3.0e-5f),
              "direct peer-heads decode parity");

        const int peer_was_validated = g_gpu_peer_ok[peer_tier][0];
        g_gpu_peer_ok[peer_tier][0] = 0;
        CHECK(!ds4_gpu_attention_output_q8_tp_tensor(
                  part1_row, low1_row, model, model_size, 0u, b_off,
                  GROUP_DIM, RANK, GROUPS, GROUP_CNT, GROUP_CNT, OUT_DIM,
                  heads0_row),
              "reject direct heads read without validated P2P");
        g_gpu_peer_ok[peer_tier][0] = peer_was_validated;
    }
    CHECK(ds4_gpu_matmul_q8_0_kslice_tensor(
              part0_row, model, model_size, b_off, low_total,
              0u, low_half, OUT_DIM, low0_row, 0u),
          "scalar K-slice wrapper");
    CHECK(ds4_gpu_tensor_read(part0_row, 0u, part0_host,
                              OUT_DIM * sizeof(float)),
          "read scalar K-slice");
    CHECK(close_vec("scalar B K-slice", part0_host, want0,
                    OUT_DIM, 3.0e-5f),
          "scalar K-slice parity");
    CHECK(!ds4_gpu_matmul_q8_0_kslice_rows_tensor(
              part0, model, model_size, b_off, low_total, OUT_DIM,
              1u, low_half, low0, ROWS),
          "reject non-block-aligned K slice");

    /* Decode TP combines the two attention partials directly in the HC
     * expansion. Cover that tail so the attention kernels cannot pass while
     * this entry point silently regresses to the old Metal-only stub. */
    enum { HC = 4 };
    float hc_block[OUT_DIM], hc_add[OUT_DIM];
    float hc_residual[HC * OUT_DIM], hc_post[HC], hc_comb[HC * HC];
    float hc_want[HC * OUT_DIM], hc_got[HC * OUT_DIM];
    for (uint32_t d = 0; d < OUT_DIM; d++) {
        hc_block[d] = (float)((int)(d % 17u) - 8) / 11.0f;
        hc_add[d] = (float)((int)(d % 13u) - 6) / 19.0f;
        for (uint32_t h = 0; h < HC; h++) {
            hc_residual[(uint64_t)h * OUT_DIM + d] =
                (float)((int)((d + h * 7u) % 23u) - 11) / 29.0f;
        }
    }
    for (uint32_t h = 0; h < HC; h++) {
        hc_post[h] = 0.2f + 0.1f * (float)h;
        for (uint32_t src = 0; src < HC; src++) {
            hc_comb[h + (uint64_t)src * HC] =
                h == src ? 0.75f : 0.025f * (float)(h + src + 1u);
        }
    }
    for (uint32_t h = 0; h < HC; h++) {
        for (uint32_t d = 0; d < OUT_DIM; d++) {
            float v = (hc_block[d] + hc_add[d]) * hc_post[h];
            for (uint32_t src = 0; src < HC; src++) {
                v += hc_comb[h + (uint64_t)src * HC] *
                     hc_residual[(uint64_t)src * OUT_DIM + d];
            }
            hc_want[(uint64_t)h * OUT_DIM + d] = v;
        }
    }
    ds4_gpu_tensor *hc_out_t = ds4_gpu_tensor_alloc_ptr_on(
        0, sizeof(hc_got));
    ds4_gpu_tensor *hc_block_t = ds4_gpu_tensor_alloc_ptr_on(
        0, sizeof(hc_block));
    ds4_gpu_tensor *hc_add_t = ds4_gpu_tensor_alloc_ptr_on(
        0, sizeof(hc_add));
    ds4_gpu_tensor *hc_residual_t = ds4_gpu_tensor_alloc_ptr_on(
        0, sizeof(hc_residual));
    ds4_gpu_tensor *hc_post_t = ds4_gpu_tensor_alloc_ptr_on(
        0, sizeof(hc_post));
    ds4_gpu_tensor *hc_comb_t = ds4_gpu_tensor_alloc_ptr_on(
        0, sizeof(hc_comb));
    CHECK(hc_out_t && hc_block_t && hc_add_t && hc_residual_t && hc_post_t &&
          hc_comb_t, "HC add tensor allocation");
    CHECK(ds4_gpu_tensor_write(hc_block_t, 0u, hc_block, sizeof(hc_block)) &&
          ds4_gpu_tensor_write(hc_add_t, 0u, hc_add, sizeof(hc_add)) &&
          ds4_gpu_tensor_write(hc_residual_t, 0u, hc_residual,
                               sizeof(hc_residual)) &&
          ds4_gpu_tensor_write(hc_post_t, 0u, hc_post, sizeof(hc_post)) &&
          ds4_gpu_tensor_write(hc_comb_t, 0u, hc_comb, sizeof(hc_comb)),
          "write HC add inputs");
    CHECK(ds4_gpu_set_current_device(0) == 0, "select HC execution tier");
    CHECK(ds4_gpu_hc_expand_add_tensor(
              hc_out_t, hc_block_t, hc_add_t, hc_residual_t,
              hc_post_t, hc_comb_t, OUT_DIM, HC),
          "TP HC expand-add wrapper");
    CHECK(ds4_gpu_tensor_read(hc_out_t, 0u, hc_got, sizeof(hc_got)),
          "read HC expand-add output");
    CHECK(close_vec("TP HC expand-add", hc_got, hc_want,
                    HC * OUT_DIM, 2.0e-6f),
          "TP HC expand-add parity");

    /* Exercise the opt-in decode tail on both physical tiers.  Its stored
     * block output is the local B partial; its HC output includes the peer
     * partial and must match the CPU's canonical TP sum. */
    float hc_split[2u * HC + HC * HC];
    memset(hc_split, 0, sizeof(hc_split));
    memcpy(hc_split + HC, hc_post, sizeof(hc_post));
    memcpy(hc_split + 2u * HC, hc_comb, sizeof(hc_comb));
    for (uint32_t h = 0; h < HC; h++) {
        for (uint32_t d = 0; d < OUT_DIM; d++) {
            float v = (want0[d] + want1[d]) * hc_post[h];
            for (uint32_t src = 0; src < HC; src++) {
                v += hc_comb[h + (uint64_t)src * HC] *
                     hc_residual[(uint64_t)src * OUT_DIM + d];
            }
            hc_want[(uint64_t)h * OUT_DIM + d] = v;
        }
    }
    ds4_gpu_tensor *local_low[2] = {low0_row, low1_row};
    const float *local_want[2] = {want0, want1};
    const float *peer_want[2] = {want1, want0};
    for (int side = 0; side < 2; side++) {
        const int tier = side == 0 ? 0 : peer_tier;
        const uint64_t k_off = side == 0 ? 0u : low_half;
        ds4_gpu_tensor *fused_hc = ds4_gpu_tensor_alloc_ptr_on(
            tier, sizeof(hc_got));
        ds4_gpu_tensor *fused_block = ds4_gpu_tensor_alloc_ptr_on(
            tier, sizeof(hc_block));
        ds4_gpu_tensor *fused_add = ds4_gpu_tensor_alloc_ptr_on(
            tier, sizeof(hc_add));
        ds4_gpu_tensor *fused_residual = ds4_gpu_tensor_alloc_ptr_on(
            tier, sizeof(hc_residual));
        ds4_gpu_tensor *fused_split = ds4_gpu_tensor_alloc_ptr_on(
            tier, sizeof(hc_split));
        CHECK(fused_hc && fused_block && fused_add && fused_residual &&
              fused_split, "fused HC tensor allocation");
        CHECK(ds4_gpu_tensor_write(fused_add, 0u, peer_want[side],
                                   sizeof(hc_add)) &&
              ds4_gpu_tensor_write(fused_residual, 0u, hc_residual,
                                   sizeof(hc_residual)) &&
              ds4_gpu_tensor_write(fused_split, 0u, hc_split,
                                   sizeof(hc_split)),
              "write fused HC inputs");
        CHECK(ds4_gpu_set_current_device(tier) == 0,
              "select fused HC execution tier");
        CHECK(ds4_gpu_matmul_q8_0_kslice_hc_expand_add_tensor(
                  fused_hc, fused_block, model, model_size, b_off,
                  low_total, OUT_DIM, k_off, low_half, local_low[side],
                  fused_add, fused_residual, fused_split, OUT_DIM, HC),
              "fused K-slice HC expand-add");
        CHECK(ds4_gpu_tensor_read(fused_block, 0u, hc_block,
                                  sizeof(hc_block)) &&
              ds4_gpu_tensor_read(fused_hc, 0u, hc_got,
                                  sizeof(hc_got)),
              "read fused HC outputs");
        CHECK(close_vec(side == 0 ? "fused HC block tier 0" :
                                      "fused HC block peer",
                        hc_block, local_want[side], OUT_DIM, 3.0e-5f),
              "fused local block parity");
        CHECK(close_vec(side == 0 ? "fused HC output tier 0" :
                                      "fused HC output peer",
                        hc_got, hc_want, HC * OUT_DIM, 5.0e-5f),
              "fused HC CPU parity");
        ds4_gpu_tensor_free(fused_split);
        ds4_gpu_tensor_free(fused_residual);
        ds4_gpu_tensor_free(fused_add);
        ds4_gpu_tensor_free(fused_block);
        ds4_gpu_tensor_free(fused_hc);
    }

    if (n_tiers == 2) {
        CHECK(check_shared_down_delayed_reduce(
                  model, model_size, b_off, devices),
              "delayed shared-down exact two-device regression");
    }

    ds4_gpu_tensor_free(hc_comb_t);
    ds4_gpu_tensor_free(hc_post_t);
    ds4_gpu_tensor_free(hc_residual_t);
    ds4_gpu_tensor_free(hc_add_t);
    ds4_gpu_tensor_free(hc_block_t);
    ds4_gpu_tensor_free(hc_out_t);

    ds4_gpu_tensor_free(part1_row);
    ds4_gpu_tensor_free(part0_row);
    ds4_gpu_tensor_free(low1_row);
    ds4_gpu_tensor_free(low0_row);
    ds4_gpu_tensor_free(heads1_row);
    ds4_gpu_tensor_free(heads0_row);
    ds4_gpu_tensor_free(part1);
    ds4_gpu_tensor_free(part0);
    ds4_gpu_tensor_free(low1);
    ds4_gpu_tensor_free(low0);
    ds4_gpu_tensor_free(heads1);
    ds4_gpu_tensor_free(heads0);
    ds4_gpu_cleanup();
    free(model);
    fprintf(stderr, "ROCm TP kernels: PASS (%d tier%s)\n",
            n_tiers, n_tiers == 1 ? "" : "s");
    return 0;
}
