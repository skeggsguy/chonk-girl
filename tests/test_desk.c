#include "chonk_desk.h"

#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#define TEST_LAYERS   4u
#define TEST_EXPERTS  16u
#define EXT_BYTES     16384u
#define SLOT_STRIDE   (2u * EXT_BYTES)

static void fill_pattern(uint8_t *buf, uint32_t layer, uint32_t exp, uint32_t half) {
    uint8_t seed = (uint8_t)(((layer * 31u + exp * 7u + half * 113u) ^ 0x5Au) & 0xFFu);
    for (size_t i = 0; i < EXT_BYTES; ++i) {
        buf[i] = (uint8_t)((seed + (i * 13u) + (i >> 8)) & 0xFFu);
    }
}

static void verify_slot(const uint8_t *pool, uint32_t slot, uint32_t layer, uint32_t exp) {
    uint8_t expected[EXT_BYTES];
    const uint8_t *base = pool + (size_t)slot * SLOT_STRIDE;
    fill_pattern(expected, layer, exp, 0u);
    assert(memcmp(base, expected, EXT_BYTES) == 0);
    fill_pattern(expected, layer, exp, 1u);
    assert(memcmp(base + EXT_BYTES, expected, EXT_BYTES) == 0);
}

static int create_synth_file(char *path_tmpl) {
    int fd = mkstemp(path_tmpl);
    assert(fd >= 0);
    uint8_t blk[EXT_BYTES];
    for (uint32_t l = 0; l < TEST_LAYERS; ++l) {
        for (uint32_t e = 0; e < TEST_EXPERTS; ++e) {
            fill_pattern(blk, l, e, 0u);
            assert(write(fd, blk, EXT_BYTES) == (ssize_t)EXT_BYTES);
            fill_pattern(blk, l, e, 1u);
            assert(write(fd, blk, EXT_BYTES) == (ssize_t)EXT_BYTES);
        }
    }
    assert(close(fd) == 0);
    int rfd = open(path_tmpl, O_RDONLY);
    assert(rfd >= 0);
    return rfd;
}

static void register_all(chonk_desk_t *desk) {
    for (uint32_t l = 0; l < TEST_LAYERS; ++l) {
        for (uint32_t e = 0; e < TEST_EXPERTS; ++e) {
            uint64_t off = ((uint64_t)l * TEST_EXPERTS + e) * SLOT_STRIDE;
            chonk_expert_loc_t loc = {
                .up_split = 0, .up_offset = off, .up_bytes = EXT_BYTES,
                .down_split = 0, .down_offset = off + EXT_BYTES, .down_bytes = EXT_BYTES,
            };
            assert(chonk_desk_map_expert(desk, l, e, &loc) == CHONK_DESK_OK);
        }
    }
}

typedef struct {
    chonk_desk_t *desk;
    const uint8_t *pool;
    uint32_t tid;
} stress_arg_t;

static void *stress_worker(void *arg) {
    stress_arg_t *sa = (stress_arg_t *)arg;
    for (uint32_t iter = 0; iter < 40u; ++iter) {
        uint32_t layer = (iter + sa->tid) % TEST_LAYERS;
        uint32_t exps[2] = {
            (iter * 3u + sa->tid) % TEST_EXPERTS,
            (iter * 3u + sa->tid + 5u) % TEST_EXPERTS,
        };
        chonk_desk_plan_t plan;
        int rc = chonk_desk_lookup_and_fetch(sa->desk, layer, exps, 2u, &plan);
        assert(rc == CHONK_DESK_OK || rc == CHONK_DESK_ENOSPC);
        assert(chonk_desk_wait(sa->desk, &plan) == CHONK_DESK_OK);
        for (uint32_t i = 0; i < plan.n_hits; ++i) {
            verify_slot(sa->pool, plan.hit_slots[i], layer, plan.hit_experts[i]);
        }
        for (uint32_t i = 0; i < plan.n_misses; ++i) {
            verify_slot(sa->pool, plan.miss_slots[i], layer, plan.miss_experts[i]);
        }
        chonk_desk_unpin(sa->desk, &plan);
        uint32_t pf[2] = { (iter + 7u) % TEST_EXPERTS, (iter + 9u) % TEST_EXPERTS };
        (void)chonk_desk_prefetch_carousel(sa->desk, (layer + 1u) % TEST_LAYERS, pf, 2u);
    }
    return NULL;
}

static double test_now_ms(void) {
    struct timespec ts;
    assert(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void cold_fault_pacing_scenario(int fd) {
    uint8_t *pool = NULL;
    assert(posix_memalign((void **)&pool, 16384u, 4u * SLOT_STRIDE) == 0);
    chonk_desk_t *desk = chonk_desk_init(pool, 4u, SLOT_STRIDE, TEST_LAYERS, TEST_EXPERTS, 4u);
    assert(desk != NULL);
    assert(chonk_desk_add_drive(desk, 0u, fd) == CHONK_DESK_OK);
    register_all(desk);

    /* Null-safe no-op, then pace cold faults to 1 MiB/s (~31.25 ms per 32 KiB slot). */
    chonk_desk_set_cold_fault_mbps(NULL, 1u);
    chonk_desk_set_cold_fault_mbps(desk, 1u);

    /* 1) Cold load of 4 brand-new EMPTY slots: 3 inter-slot gaps = ~93.75 ms. */
    uint32_t batch0[4] = { 0u, 1u, 2u, 3u };
    chonk_desk_plan_t plan;
    double t0 = test_now_ms();
    assert(chonk_desk_lookup_and_fetch(desk, 0u, batch0, 4u, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    double cold_ms = test_now_ms() - t0;
    assert(plan.n_misses == 4u && plan.n_hits == 0u);
    for (uint32_t i = 0; i < 4u; ++i) {
        verify_slot(pool, plan.miss_slots[i], 0u, plan.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);
    assert(cold_ms >= 65.0);

    /* 2) Evict + reload 4 different experts into already-faulted slots: unthrottled! */
    uint32_t batch1[4] = { 4u, 5u, 6u, 7u };
    double t1 = test_now_ms();
    assert(chonk_desk_lookup_and_fetch(desk, 1u, batch1, 4u, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    double warm_ms = test_now_ms() - t1;
    assert(plan.n_misses == 4u && plan.n_hits == 0u);
    for (uint32_t i = 0; i < 4u; ++i) {
        verify_slot(pool, plan.miss_slots[i], 1u, plan.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);
    assert(warm_ms < 50.0);

    /* 3) Shrink + MADV_FREE tail slots [2, 4), then regrow: those 2 slots re-pace (~31 ms). */
    assert(chonk_desk_set_active_slots(desk, 2u) == CHONK_DESK_OK);
    assert(chonk_desk_set_active_slots(desk, 4u) == CHONK_DESK_OK);
    uint32_t batch2[2] = { 8u, 9u };
    double t2 = test_now_ms();
    assert(chonk_desk_lookup_and_fetch(desk, 2u, batch2, 2u, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    double regrow_ms = test_now_ms() - t2;
    assert(plan.n_misses == 2u);
    for (uint32_t i = 0; i < 2u; ++i) {
        verify_slot(pool, plan.miss_slots[i], 2u, plan.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);
    assert(regrow_ms >= 20.0);

    chonk_desk_destroy(desk);
    free(pool);
}

static void shrink_regrow_scenario(int fd) {
    uint8_t *pool = NULL;
    assert(posix_memalign((void **)&pool, 16384u, 8u * SLOT_STRIDE) == 0);
    chonk_desk_t *desk = chonk_desk_init(pool, 8u, SLOT_STRIDE, TEST_LAYERS, TEST_EXPERTS, 4u);
    assert(desk != NULL);
    assert(chonk_desk_add_drive(desk, 0u, fd) == CHONK_DESK_OK);
    register_all(desk);

    uint32_t all[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint32_t original_slot[8];
    chonk_desk_plan_t plan;
    assert(chonk_desk_lookup_and_fetch(desk, 2u, all, 8u, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    assert(plan.n_misses == 8u && plan.n_hits == 0u);
    for (uint32_t i = 0; i < 8u; ++i) {
        original_slot[plan.miss_experts[i]] = plan.miss_slots[i];
        verify_slot(pool, plan.miss_slots[i], 2u, plan.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);

    assert(chonk_desk_set_active_slots(desk, 4u) == CHONK_DESK_OK);
    uint32_t low[8], high[8], n_low = 0, n_high = 0;
    for (uint32_t e = 0; e < 8u; ++e) {
        if (original_slot[e] < 4u) low[n_low++] = e;
        else high[n_high++] = e;
    }
    assert(n_low == 4u && n_high == 4u);
    assert(chonk_desk_lookup_and_fetch(desk, 2u, low, n_low, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    assert(plan.n_hits == n_low && plan.n_misses == 0u);
    for (uint32_t i = 0; i < plan.n_hits; ++i) {
        assert(plan.hit_slots[i] == original_slot[plan.hit_experts[i]]);
        verify_slot(pool, plan.hit_slots[i], 2u, plan.hit_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);

    /* Every released suffix mapping must miss and be reloaded below the shrink. */
    assert(chonk_desk_lookup_and_fetch(desk, 2u, high, n_high, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    assert(plan.n_hits == 0u && plan.n_misses == n_high);
    for (uint32_t i = 0; i < plan.n_misses; ++i) {
        assert(plan.miss_slots[i] < 4u);
        verify_slot(pool, plan.miss_slots[i], 2u, plan.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);

    uint32_t fresh_low[4] = {8, 9, 10, 11};
    assert(chonk_desk_lookup_and_fetch(desk, 3u, fresh_low, 4u, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    for (uint32_t i = 0; i < plan.n_misses; ++i) {
        assert(plan.miss_slots[i] < 4u);
        verify_slot(pool, plan.miss_slots[i], 3u, plan.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);

    assert(chonk_desk_set_active_slots(desk, 8u) == CHONK_DESK_OK);
    uint32_t fresh_high[4] = {12, 13, 14, 15};
    assert(chonk_desk_lookup_and_fetch(desk, 3u, fresh_high, 4u, &plan) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &plan) == CHONK_DESK_OK);
    assert(plan.n_misses == 4u);
    for (uint32_t i = 0; i < plan.n_misses; ++i) {
        assert(plan.miss_slots[i] >= 4u && plan.miss_slots[i] < 8u);
        verify_slot(pool, plan.miss_slots[i], 3u, plan.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &plan);
    chonk_desk_destroy(desk);
    free(pool);
}

static void gpu_offs_and_policy_scenarios(int fd0, int fd1) {
    /* 9. chonk_desk_set_gpu_offs + chonk_desk_touch_gpu_hits */
    uint8_t *pool = NULL;
    assert(posix_memalign((void **)&pool, 16384u, 8u * SLOT_STRIDE) == 0);
    chonk_desk_t *desk = chonk_desk_init(pool, 8u, SLOT_STRIDE, TEST_LAYERS, TEST_EXPERTS, 4u);
    assert(desk != NULL);
    assert(chonk_desk_add_drive(desk, 0u, fd0) == CHONK_DESK_OK);
    register_all(desk);

    uint64_t gpu_offs[TEST_LAYERS * TEST_EXPERTS];
    memset(gpu_offs, 0, sizeof(gpu_offs));
    /* Null-safe no-op */
    chonk_desk_set_gpu_offs(NULL, gpu_offs);
    chonk_desk_set_gpu_offs(desk, gpu_offs);
    for (uint32_t i = 0; i < TEST_LAYERS * TEST_EXPERTS; ++i) {
        assert(gpu_offs[i] == UINT64_MAX);
    }

    /* Load 8 experts across layer 0; gpu_offs must track exact slot byte offsets. */
    uint32_t e0_7[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    chonk_desk_plan_t p0;
    assert(chonk_desk_lookup_and_fetch(desk, 0u, e0_7, 8u, &p0) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &p0) == CHONK_DESK_OK);
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t e = p0.miss_experts[i];
        uint32_t s = p0.miss_slots[i];
        assert(gpu_offs[e] == (uint64_t)s * SLOT_STRIDE);
    }
    chonk_desk_unpin(desk, &p0);

    /* Re-binding gpu_offs after load must populate existing READY entries immediately. */
    uint64_t gpu_offs2[TEST_LAYERS * TEST_EXPERTS];
    chonk_desk_set_gpu_offs(desk, gpu_offs2);
    for (uint32_t e = 0; e < 8u; ++e) assert(gpu_offs2[e] == gpu_offs[e]);
    for (uint32_t e = 8u; e < TEST_EXPERTS; ++e) assert(gpu_offs2[e] == UINT64_MAX);

    /* Touch experts 0 and 1 via GPU-direct hit path (with duplicates & OOB IDs). */
    chonk_desk_stats_t st_before, st_after;
    assert(chonk_desk_get_stats(desk, &st_before) == CHONK_DESK_OK);
    uint32_t touch_layers[2] = { 0u, TEST_LAYERS + 5u }; /* 2nd layer OOB -> skipped */
    int32_t topk_ids[TEST_LAYERS * 6u];
    memset(topk_ids, 0, sizeof(topk_ids));
    /* Layer 0: dup 0, 1, OOB 99, non-resident 12 -> exactly 2 unique hits (0, 1). */
    topk_ids[0] = 0; topk_ids[1] = 0; topk_ids[2] = 1;
    topk_ids[3] = 99; topk_ids[4] = 12; topk_ids[5] = 1;
    assert(chonk_desk_touch_gpu_hits(NULL, touch_layers, 1u, topk_ids, 6u) == 0u);
    uint32_t hits = chonk_desk_touch_gpu_hits(desk, touch_layers, 2u, topk_ids, 6u);
    assert(hits == 2u);
    assert(chonk_desk_get_stats(desk, &st_after) == CHONK_DESK_OK);
    assert(st_after.hits == st_before.hits + 2u);

    /* Fetching 6 new experts must evict 2..7 (older LRU) while keeping GPU-touched 0 & 1! */
    uint32_t e8_13[6] = { 8, 9, 10, 11, 12, 13 };
    chonk_desk_plan_t p1;
    assert(chonk_desk_lookup_and_fetch(desk, 0u, e8_13, 6u, &p1) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &p1) == CHONK_DESK_OK);
    chonk_desk_unpin(desk, &p1);
    assert(gpu_offs2[0] != UINT64_MAX && gpu_offs2[1] != UINT64_MAX);
    for (uint32_t e = 2u; e < 8u; ++e) assert(gpu_offs2[e] == UINT64_MAX);

    /* Shrinking desk to 4 slots must invalidate evicted suffix entries in gpu_offs2. */
    assert(chonk_desk_set_active_slots(desk, 4u) == CHONK_DESK_OK);
    uint32_t live_cnt = 0;
    for (uint32_t e = 0; e < TEST_EXPERTS; ++e) {
        if (gpu_offs2[e] != UINT64_MAX) {
            assert(gpu_offs2[e] < 4u * SLOT_STRIDE);
            live_cnt++;
        }
    }
    assert(live_cnt <= 4u);

    /* 10. chonk_desk_set_decode_protect + chonk_desk_set_drive_bw */
    chonk_desk_set_decode_protect(NULL, 1);
    chonk_desk_set_decode_protect(desk, 0);
    chonk_desk_set_decode_protect(desk, 1);
    assert(chonk_desk_set_active_slots(desk, 8u) == CHONK_DESK_OK);
    assert(chonk_desk_add_drive(desk, 1u, fd1) == CHONK_DESK_OK);

    /* Invalid ratios are ignored safely; skewed 0.9 / 0.1 must favor drive 0. */
    chonk_desk_set_drive_bw(NULL, 0.5f, 0.5f);
    chonk_desk_set_drive_bw(desk, 0.0f, 0.5f);
    chonk_desk_set_drive_bw(desk, 0.95f, 0.05f);
    assert(chonk_desk_get_stats(desk, &st_before) == CHONK_DESK_OK);
    for (uint32_t iter = 0; iter < 16u; ++iter) {
        uint32_t one[1] = { iter % TEST_EXPERTS };
        chonk_desk_plan_t pbw;
        assert(chonk_desk_lookup_and_fetch(desk, (iter / 4u) % TEST_LAYERS, one, 1u, &pbw) == CHONK_DESK_OK);
        assert(chonk_desk_wait(desk, &pbw) == CHONK_DESK_OK);
        chonk_desk_unpin(desk, &pbw);
    }
    assert(chonk_desk_get_stats(desk, &st_after) == CHONK_DESK_OK);
    uint64_t d0 = st_after.drive_reads[0] - st_before.drive_reads[0];
    uint64_t d1 = st_after.drive_reads[1] - st_before.drive_reads[1];
    assert(d0 > d1);

    chonk_desk_set_gpu_offs(desk, NULL);
    chonk_desk_destroy(desk);
    free(pool);
}

int main(void) {
    char p0[] = "/tmp/chonk_desk_test0_XXXXXX";
    char p1[] = "/tmp/chonk_desk_test1_XXXXXX";
    int fd0 = create_synth_file(p0);
    int fd1 = create_synth_file(p1);

    void *pool_raw = NULL;
    assert(posix_memalign(&pool_raw, 16384u, 8u * SLOT_STRIDE) == 0);
    uint8_t *pool = (uint8_t *)pool_raw;

    /* 1. 1-drive exactness & pure LRU */
    chonk_desk_t *desk = chonk_desk_init(pool, 8u, SLOT_STRIDE, TEST_LAYERS, TEST_EXPERTS, 4u);
    assert(desk != NULL);
    assert(chonk_desk_add_drive(desk, 0u, fd0) == CHONK_DESK_OK);
    register_all(desk);

    uint32_t batch_a[4] = {0, 1, 2, 3};
    chonk_desk_plan_t pa;
    assert(chonk_desk_lookup_and_fetch(desk, 0u, batch_a, 4u, &pa) == CHONK_DESK_OK);
    assert(pa.n_hits == 0u && pa.n_misses == 4u);
    assert(chonk_desk_wait(desk, &pa) == CHONK_DESK_OK);
    for (uint32_t i = 0; i < 4u; ++i) verify_slot(pool, pa.miss_slots[i], 0u, pa.miss_experts[i]);
    chonk_desk_unpin(desk, &pa);

    /* Repeat lookup must be 100% hit */
    assert(chonk_desk_lookup_and_fetch(desk, 0u, batch_a, 4u, &pa) == CHONK_DESK_OK);
    assert(pa.n_hits == 4u && pa.n_misses == 0u);
    chonk_desk_unpin(desk, &pa);

    /* 2. Pin protection (desk-first safety) */
    uint32_t pin6[6] = {0, 1, 2, 3, 4, 5};
    chonk_desk_plan_t pp;
    assert(chonk_desk_lookup_and_fetch(desk, 0u, pin6, 6u, &pp) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &pp) == CHONK_DESK_OK);
    uint32_t extra2[2] = {6, 7};
    chonk_desk_plan_t pe;
    assert(chonk_desk_lookup_and_fetch(desk, 0u, extra2, 2u, &pe) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &pe) == CHONK_DESK_OK);
    /* Pinned 0..5 must still be intact; fetching 8 now should evict only from unpinned 6..7 */
    chonk_desk_unpin(desk, &pe);
    uint32_t e8[1] = {8};
    chonk_desk_plan_t p8;
    assert(chonk_desk_lookup_and_fetch(desk, 0u, e8, 1u, &p8) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &p8) == CHONK_DESK_OK);
    verify_slot(pool, p8.miss_slots[0], 0u, 8u);
    for (uint32_t i = 0; i < pp.n_hits; ++i) verify_slot(pool, pp.hit_slots[i], 0u, pp.hit_experts[i]);
    for (uint32_t i = 0; i < pp.n_misses; ++i) verify_slot(pool, pp.miss_slots[i], 0u, pp.miss_experts[i]);
    chonk_desk_unpin(desk, &p8);
    chonk_desk_unpin(desk, &pp);

    /* 3. Dynamic capacity shrink/grow (KV slab lending) */
    assert(chonk_desk_set_active_slots(desk, 4u) == CHONK_DESK_OK);
    uint32_t b_small[4] = {10, 11, 12, 13};
    chonk_desk_plan_t ps;
    assert(chonk_desk_lookup_and_fetch(desk, 1u, b_small, 4u, &ps) == CHONK_DESK_OK);
    assert(chonk_desk_wait(desk, &ps) == CHONK_DESK_OK);
    for (uint32_t i = 0; i < ps.n_misses; ++i) {
        assert(ps.miss_slots[i] < 4u);
        verify_slot(pool, ps.miss_slots[i], 1u, ps.miss_experts[i]);
    }
    chonk_desk_unpin(desk, &ps);
    assert(chonk_desk_set_active_slots(desk, 8u) == CHONK_DESK_OK);

    /* 4. 2-drive dynamic striping */
    assert(chonk_desk_add_drive(desk, 1u, fd1) == CHONK_DESK_OK);
    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t b4[4] = { (g * 4u) % TEST_EXPERTS, (g * 4u + 1u) % TEST_EXPERTS,
                           (g * 4u + 2u) % TEST_EXPERTS, (g * 4u + 3u) % TEST_EXPERTS };
        chonk_desk_plan_t pd;
        assert(chonk_desk_lookup_and_fetch(desk, g % TEST_LAYERS, b4, 4u, &pd) == CHONK_DESK_OK);
        assert(chonk_desk_wait(desk, &pd) == CHONK_DESK_OK);
        for (uint32_t i = 0; i < pd.n_misses; ++i)
            verify_slot(pool, pd.miss_slots[i], g % TEST_LAYERS, pd.miss_experts[i]);
        chonk_desk_unpin(desk, &pd);
    }

    /* 5. Multi-thread TSan concurrency stress */
    pthread_t th[4];
    stress_arg_t args[4];
    for (uint32_t t = 0; t < 4u; ++t) {
        args[t] = (stress_arg_t){ .desk = desk, .pool = pool, .tid = t };
        assert(pthread_create(&th[t], NULL, stress_worker, &args[t]) == 0);
    }
    for (uint32_t t = 0; t < 4u; ++t) assert(pthread_join(th[t], NULL) == 0);

    /* 6. Cyclic-sweep MRU eviction test (prevents Belady/LRU 0% thrashing on prefill) */
    {
        const uint32_t C_SLOTS = 128u; /* 4 layers * 32 experts = 128; sweep 5 layers = 160 */
        uint8_t *cpool = NULL;
        assert(posix_memalign((void **)&cpool, 16384u, (size_t)C_SLOTS * SLOT_STRIDE) == 0);
        chonk_desk_t *cdesk = chonk_desk_init(cpool, C_SLOTS, SLOT_STRIDE, 5u, 32u, 2u);
        assert(cdesk != NULL);
        assert(chonk_desk_add_drive(cdesk, 0u, fd0) == CHONK_DESK_OK);
        for (uint32_t l = 0; l < 5u; ++l) {
            for (uint32_t e = 0; e < 32u; ++e) {
                /* Reuse existing synthetic file extents cyclically */
                uint64_t off = (uint64_t)(((l % TEST_LAYERS) * TEST_EXPERTS + (e % TEST_EXPERTS)) *
                               SLOT_STRIDE);
                chonk_expert_loc_t loc = { .up_offset = off, .up_bytes = EXT_BYTES,
                                           .down_offset = off + EXT_BYTES, .down_bytes = EXT_BYTES };
                assert(chonk_desk_map_expert(cdesk, l, e, &loc) == CHONK_DESK_OK);
            }
        }
        uint32_t all32[32];
        for (uint32_t e = 0; e < 32u; ++e) all32[e] = e;
        /* Pass 0: warm cache; Passes 1..3: measure steady-state cyclic hit rate (Belady OPT = 128/160 = 80%) */
        uint64_t steady_hits = 0, steady_total = 0;
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            for (uint32_t l = 0; l < 5u; ++l) {
                chonk_desk_plan_t cp;
                assert(chonk_desk_lookup_and_fetch(cdesk, l, all32, 32u, &cp) == CHONK_DESK_OK);
                assert(chonk_desk_wait(cdesk, &cp) == CHONK_DESK_OK);
                if (pass >= 1u) {
                    steady_hits += cp.n_hits;
                    steady_total += 32u;
                }
                chonk_desk_unpin(cdesk, &cp);
            }
        }
        /* Under pure LRU, 5 layers in 4-layer cache = 0% hits! Under MRU = 80% hits! */
        assert(steady_hits * 100u >= steady_total * 75u);

        /* 7. Decode-hot protection: decode experts touched before an MRU prefill sweep
         *    must NOT be evicted by the prefill sweep! */
        uint32_t dec_exps[4] = { 0u, 1u, 2u, 3u };
        chonk_desk_plan_t dp0;
        assert(chonk_desk_lookup_and_fetch(cdesk, 0u, dec_exps, 4u, &dp0) == CHONK_DESK_OK);
        assert(chonk_desk_wait(cdesk, &dp0) == CHONK_DESK_OK);
        chonk_desk_unpin(cdesk, &dp0);
        /* Now run a prefill sweep across layers 1..4 (forces evictions in 128-slot cache). */
        for (uint32_t l = 1u; l < 5u; ++l) {
            chonk_desk_plan_t cp;
            assert(chonk_desk_lookup_and_fetch(cdesk, l, all32, 32u, &cp) == CHONK_DESK_OK);
            assert(chonk_desk_wait(cdesk, &cp) == CHONK_DESK_OK);
            chonk_desk_unpin(cdesk, &cp);
        }
        /* Re-touch decode experts on layer 0: ALL 4 must still be 100% RAM hits! */
        chonk_desk_plan_t dp1;
        assert(chonk_desk_lookup_and_fetch(cdesk, 0u, dec_exps, 4u, &dp1) == CHONK_DESK_OK);
        assert(dp1.n_hits == 4u && dp1.n_misses == 0u);
        chonk_desk_unpin(cdesk, &dp1);

        chonk_desk_destroy(cdesk);
        free(cpool);
    }

    /* 8. Full-desk shrink evicts the suffix; regrow restores exact fresh data. */
    shrink_regrow_scenario(fd0);

    /* 8a. Shrink via MADV_FREE_REUSABLE immediately drops macOS phys_footprint. */
    {
        const uint32_t n_slots = 16u;
        const size_t big_stride = 1024u * 1024u; /* 1 MiB/slot -> 16 MiB pool */
        const size_t pool_bytes = (size_t)n_slots * big_stride;
        uint8_t *mpool = (uint8_t *)mmap(NULL, pool_bytes, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(mpool != MAP_FAILED);
        /* Fault all 16 MiB of pages first. */
        memset(mpool, 0x5Au, pool_bytes);

        chonk_desk_t *mdesk = chonk_desk_init(mpool, n_slots, big_stride,
                                              TEST_LAYERS, TEST_EXPERTS, 2u);
        assert(mdesk != NULL);
        assert(chonk_desk_add_drive(mdesk, 0u, fd0) == CHONK_DESK_OK);
        register_all(mdesk);

        /* Load all 16 slots so suffix [8..15] holds real resident expert data. */
        uint32_t all16[16];
        for (uint32_t e = 0; e < 16u; ++e) all16[e] = e;
        chonk_desk_plan_t mp;
        assert(chonk_desk_lookup_and_fetch(mdesk, 0u, all16, 16u, &mp) == CHONK_DESK_OK);
        assert(chonk_desk_wait(mdesk, &mp) == CHONK_DESK_OK);
        chonk_desk_unpin(mdesk, &mp);

#if defined(__APPLE__) && !defined(__SANITIZE_ADDRESS__)
        bool is_asan = false;
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        is_asan = true;
#endif
#endif
        task_vm_info_data_t before_vm = {0}, after_vm = {0};
        mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
        kern_return_t kr0 = task_info(mach_task_self(), TASK_VM_INFO,
                                      (task_info_t)&before_vm, &cnt);
        assert(chonk_desk_set_active_slots(mdesk, 8u) == CHONK_DESK_OK);
        cnt = TASK_VM_INFO_COUNT;
        kern_return_t kr1 = task_info(mach_task_self(), TASK_VM_INFO,
                                      (task_info_t)&after_vm, &cnt);
        if (!is_asan && kr0 == KERN_SUCCESS && kr1 == KERN_SUCCESS) {
            /* Shrinking 8 MiB must drop phys_footprint immediately (>= 6 MiB slack). */
            assert(before_vm.phys_footprint > after_vm.phys_footprint);
            assert(before_vm.phys_footprint - after_vm.phys_footprint >= 6u * 1024u * 1024u);
        }
#else
        assert(chonk_desk_set_active_slots(mdesk, 8u) == CHONK_DESK_OK);
#endif
        /* Regrow back to 16 slots and verify freshly loaded tail slots match byte-for-byte. */
        assert(chonk_desk_set_active_slots(mdesk, 16u) == CHONK_DESK_OK);
        assert(chonk_desk_lookup_and_fetch(mdesk, 1u, all16, 16u, &mp) == CHONK_DESK_OK);
        assert(chonk_desk_wait(mdesk, &mp) == CHONK_DESK_OK);
        for (uint32_t i = 0; i < mp.n_misses; ++i) {
            uint8_t exp_buf[EXT_BYTES];
            const uint8_t *slot_p = mpool + (size_t)mp.miss_slots[i] * big_stride;
            fill_pattern(exp_buf, 1u, mp.miss_experts[i], 0u);
            assert(memcmp(slot_p, exp_buf, EXT_BYTES) == 0);
            fill_pattern(exp_buf, 1u, mp.miss_experts[i], 1u);
            assert(memcmp(slot_p + EXT_BYTES, exp_buf, EXT_BYTES) == 0);
        }
        chonk_desk_unpin(mdesk, &mp);
        chonk_desk_destroy(mdesk);
        munmap(mpool, pool_bytes);
    }

    /* 8b. Cold-start first-fault pacing throttles EMPTY faults, not warm reloads. */
    cold_fault_pacing_scenario(fd0);

    /* 9+10. GPU offset table, GPU hit touching, decode_protect, and drive_bw. */
    gpu_offs_and_policy_scenarios(fd0, fd1);

    chonk_desk_stats_t st;
    assert(chonk_desk_get_stats(desk, &st) == CHONK_DESK_OK);
    assert(st.io_errors == 0u);
    assert(st.drive_reads[0] > 0u && st.drive_reads[1] > 0u);
    printf("test_desk: ALL PASSED (hits=%llu misses=%llu evictions=%llu d0=%llu d1=%llu)\n",
           (unsigned long long)st.hits, (unsigned long long)st.misses,
           (unsigned long long)st.evictions, (unsigned long long)st.drive_reads[0],
           (unsigned long long)st.drive_reads[1]);

    chonk_desk_destroy(desk);
    free(pool);
    close(fd0);
    close(fd1);
    unlink(p0);
    unlink(p1);
    return 0;
}
