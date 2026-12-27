/*
 * chonk_desk.c — global pure-LRU routed-expert RAM desk (see chonk_desk.h).
 *
 * Pure C11 + pthreads. The desk owns:
 *   - per-slot metadata (layer, expert_id, pin_count, state, LRU links),
 *   - an O(1) slot_of[n_layers * n_experts_per_layer] residency table,
 *   - two priority job queues (0 = demand miss, 1 = carousel prefetch) and a
 *     pool of pread workers running at QOS_CLASS_USER_INTERACTIVE on macOS,
 *   - _Atomic int in_flight[2] per-drive counters for dynamic lowest-in-flight
 *     dispatch across 1 or 2 byte-identical F_NOCACHE drive copies.
 *
 * Invariants:
 *   - A slot with a job in flight is LOADING and can never be evicted or
 *     reassigned until the worker completes it (single job per slot).
 *   - Demand-miss slots are pinned (pin_count >= 1) until chonk_desk_unpin;
 *     prefetch slots are unpinned but LOADING, so LRU victims skip them.
 *   - Eviction only takes unpinned, non-LOADING slots with idx < active_slots.
 */
#include "chonk_desk.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <sys/qos.h>
#endif

#define CHONK_DESK_LRU_NONE (-1)

enum {
    CHONK_SLOT_EMPTY   = 0,
    CHONK_SLOT_LOADING = 1,
    CHONK_SLOT_READY   = 2
};

typedef struct chonk_slot {
    int32_t layer;       /* valid when mapping != CHONK_DESK_LRU_NONE-ish:
                            tracked via slot_of; kept for debugging        */
    int32_t expert_id;
    int32_t pin_count;
    int32_t state;       /* chonk_slot_state */
    int32_t io_err;      /* last fetch failed (sticky until next load)     */
    int32_t parts_left;  /* remaining extent jobs (1=combined, 2=split)    */
    int32_t part_err;    /* sticky extent error across split jobs          */
    int32_t lru_prev;    /* index or CHONK_DESK_LRU_NONE                   */
    int32_t lru_next;
    uint64_t last_decode_gen; /* decode generation when last used by decode */
    uint8_t  faulted;    /* 1 once physical RAM pages have been faulted    */
    uint8_t  reusable;   /* 1 after MADV_FREE_REUSABLE until next claim    */
} chonk_slot_t;

typedef struct chonk_job {
    struct chonk_job *next;
    uint32_t priority;   /* 0 = demand, 1 = prefetch carousel              */
    uint32_t slot_idx;
    uint32_t layer;
    uint32_t expert_id;
    uint32_t extent_mode; /* 0 = up+down, 1 = up only, 2 = down only       */
} chonk_job_t;

struct chonk_desk {
    /* caller-provided backing store */
    uint8_t *pool_base;
    size_t   pool_bytes;
    size_t   slot_stride_bytes;

    /* geometry */
    uint32_t max_slots;
    uint32_t active_slots;
    uint32_t empty_slots;
    uint32_t n_layers;
    uint32_t n_experts_per_layer;
    uint32_t n_workers;

    /* desk-owned metadata */
    chonk_slot_t      *slots;
    int32_t           *slot_of;   /* [n_layers * n_experts_per_layer]      */
    uint64_t          *gpu_offs;  /* optional unified GPU offset mirror    */
    chonk_expert_loc_t *locs;     /* same shape as slot_of                 */

    /* LRU list over ALL slots (head = MRU, tail = LRU); sentinel indices */
    int32_t lru_head;
    int32_t lru_tail;
    uint64_t decode_gen; /* monotonic counter incremented on decode lookups */
    int      decode_protect; /* non-zero when decode is active during prefill */

    /* job queues (demand first, then prefetch) + fixed job pool */
    chonk_job_t *demand_q;        /* head pointer                           */
    chonk_job_t *demand_q_tail;
    chonk_job_t *prefetch_q;
    chonk_job_t *prefetch_q_tail;
    chonk_job_t *job_pool;
    uint32_t     job_cap;
    uint32_t     job_free_top;    /* stack of free job indices              */
    uint32_t    *job_free;

    pthread_mutex_t mtx;
    pthread_cond_t  work_cv;      /* job pushed / shutdown                  */
    pthread_cond_t  state_cv;     /* slot state transition                  */

    /* drives: fds[drive_idx][split_idx] (-1 if unset) */
    int      fds[2][CHONK_DESK_MAX_SPLITS];
    uint32_t n_drives;
    float    drive_bw[2];         /* tie-break weights (default 0.53/0.47)  */
    _Atomic int in_flight[2];

    /* stats */
    _Atomic uint64_t st_hits, st_misses, st_evictions, st_bytes_read;
    _Atomic uint64_t st_drive_reads[2];
    _Atomic uint64_t st_io_errors;
    _Atomic uint64_t batch_counter;
    _Atomic uint64_t dispatch_seq; /* seed for deterministic tie-break RNG */

    /* workers */
    pthread_t  *threads;
    _Atomic int quit;
    int         mtx_ready; /* mutex/conds initialized (for safe destroy) */

    /* cold-start first-fault pacing (0 = disabled; protected by mtx) */
    uint64_t cold_pace_bps;
    uint64_t cold_pace_next_ns;
};

/* ------------------------------------------------------------------ */
/* small helpers                                                       */

static void job_q_push(chonk_job_t **head, chonk_job_t **tail, chonk_job_t *job) {
    job->next = NULL;
    if (*tail != NULL) {
        (*tail)->next = job;
    } else {
        *head = job;
    }
    *tail = job;
}

static chonk_job_t *job_q_pop(chonk_job_t **head, chonk_job_t **tail) {
    chonk_job_t *job = *head;
    if (job != NULL) {
        *head = job->next;
        if (*head == NULL) {
            *tail = NULL;
        }
    }
    return job;
}

static void lru_unlink(chonk_desk_t *desk, int32_t idx) {
    chonk_slot_t *s = &desk->slots[idx];
    if (s->lru_prev != CHONK_DESK_LRU_NONE) {
        desk->slots[s->lru_prev].lru_next = s->lru_next;
    } else {
        desk->lru_head = s->lru_next;
    }
    if (s->lru_next != CHONK_DESK_LRU_NONE) {
        desk->slots[s->lru_next].lru_prev = s->lru_prev;
    } else {
        desk->lru_tail = s->lru_prev;
    }
    s->lru_prev = s->lru_next = CHONK_DESK_LRU_NONE;
}

/* Move slot idx to the MRU end (head). */
static void lru_touch(chonk_desk_t *desk, int32_t idx) {
    chonk_slot_t *s = &desk->slots[idx];
    if (desk->lru_head == idx) {
        return;
    }
    lru_unlink(desk, idx);
    s->lru_prev = CHONK_DESK_LRU_NONE;
    s->lru_next = desk->lru_head;
    if (desk->lru_head != CHONK_DESK_LRU_NONE) {
        desk->slots[desk->lru_head].lru_prev = idx;
    }
    desk->lru_head = idx;
    if (desk->lru_tail == CHONK_DESK_LRU_NONE) {
        desk->lru_tail = idx;
    }
}

/* Move slot idx to the LRU end (tail): used for evicted / released slots so
 * they become the first eviction candidates again. */
static void lru_to_tail(chonk_desk_t *desk, int32_t idx) {
    chonk_slot_t *s = &desk->slots[idx];
    if (desk->lru_tail == idx) {
        return;
    }
    lru_unlink(desk, idx);
    s->lru_prev = desk->lru_tail;
    s->lru_next = CHONK_DESK_LRU_NONE;
    if (desk->lru_tail != CHONK_DESK_LRU_NONE) {
        desk->slots[desk->lru_tail].lru_next = idx;
    }
    desk->lru_tail = idx;
    if (desk->lru_head == CHONK_DESK_LRU_NONE) {
        desk->lru_head = idx;
    }
}

/* Drop a slot's resident mapping (caller holds mtx). */
static void slot_release(chonk_desk_t *desk, int32_t idx, int count_eviction) {
    chonk_slot_t *s = &desk->slots[idx];
    if (s->state != CHONK_SLOT_EMPTY) {
        int32_t map_idx = s->layer * desk->n_experts_per_layer + s->expert_id;
        if (map_idx >= 0 && map_idx < (int32_t)(desk->n_layers * desk->n_experts_per_layer) &&
            desk->slot_of[map_idx] == idx) {
            desk->slot_of[map_idx] = -1;
            if (desk->gpu_offs) desk->gpu_offs[map_idx] = UINT64_MAX;
        }
        if (count_eviction) {
            atomic_fetch_add_explicit(&desk->st_evictions, 1, memory_order_relaxed);
        }
        desk->empty_slots++;
    }
    s->state = CHONK_SLOT_EMPTY;
    s->io_err = 0;
    s->last_decode_gen = 0;
    /* keep the slot in the LRU list at the tail: first candidate again */
    lru_to_tail(desk, idx);
}

/*
 * Pick a drive for one extent: fewest reads in flight wins; ties broken by
 * the configured bandwidth weights (0.53/0.47 default) via a deterministic
 * xorshift stream seeded from the global dispatch counter.
 */
static uint32_t desk_pick_drive(chonk_desk_t *desk, uint32_t n_drives,
                                float bw_a, float bw_b) {
    if (n_drives <= 1) {
        return 0;
    }
    int a = atomic_load_explicit(&desk->in_flight[0], memory_order_relaxed);
    int b = atomic_load_explicit(&desk->in_flight[1], memory_order_relaxed);
    if (a < b) {
        return 0;
    }
    if (b < a) {
        return 1;
    }
    uint64_t seed = atomic_fetch_add_explicit(&desk->dispatch_seq, 1,
                                              memory_order_relaxed) *
                  UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    seed ^= seed >> 33;
    seed *= UINT64_C(0xff51afd7ed558ccd);
    seed ^= seed >> 33;
    double pa = (double)bw_a;
    double pb = (double)bw_b;
    double total = pa + pb;
    double thresh = (total > 0.0) ? (pa / total) : 0.5;
    double r = (double)(seed >> 11) / 9007199254740991.0; /* 53-bit uniform */
    return (r < thresh) ? 0u : 1u;
}

/* Full-read pread with EINTR retry. Returns 0 or -1. */
static int pread_full(int fd, void *buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, (char *)buf + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (r == 0) {
            return -1; /* unexpected EOF */
        }
        done += (size_t)r;
    }
    return 0;
}

/* Monotonic clock in nanoseconds for cold-fault pacing. */
static uint64_t desk_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

/* Sleep up to `ns` nanoseconds in short slices so shutdown stays instant. */
static void desk_sleep_ns(chonk_desk_t *desk, uint64_t ns) {
    const uint64_t deadline = desk_now_ns() + ns;
    for (;;) {
        if (atomic_load_explicit(&desk->quit, memory_order_relaxed) != 0) {
            break;
        }
        uint64_t now = desk_now_ns();
        if (now >= deadline) {
            break;
        }
        uint64_t rem = deadline - now;
        if (rem > UINT64_C(20000000)) {
            rem = UINT64_C(20000000); /* 20 ms max slice */
        }
        struct timespec req;
        req.tv_sec = (time_t)(rem / UINT64_C(1000000000));
        req.tv_nsec = (long)(rem % UINT64_C(1000000000));
        (void)nanosleep(&req, NULL);
    }
}

/* ------------------------------------------------------------------ */
/* worker pool                                                         */

static void desk_run_job(chonk_desk_t *desk, chonk_job_t *job) {
    uint32_t slot_idx = job->slot_idx;
    uint32_t map_idx = job->layer * desk->n_experts_per_layer + job->expert_id;
    uint8_t *slot_base = desk->pool_base + (size_t)slot_idx * desk->slot_stride_bytes;
    chonk_expert_loc_t loc;
    int up_fds[2] = { -1, -1 };
    int dn_fds[2] = { -1, -1 };
    uint32_t n_drives;
    float bw_a, bw_b;
    uint64_t cold_sleep_ns = 0;

    /* Snapshot everything the mutex protects before doing I/O. */
    pthread_mutex_lock(&desk->mtx);
    loc = desk->locs[map_idx];
    if (loc.up_split < CHONK_DESK_MAX_SPLITS) {
        up_fds[0] = desk->fds[0][loc.up_split];
        up_fds[1] = desk->fds[1][loc.up_split];
    }
    if (loc.down_split < CHONK_DESK_MAX_SPLITS) {
        dn_fds[0] = desk->fds[0][loc.down_split];
        dn_fds[1] = desk->fds[1][loc.down_split];
    }
    n_drives = desk->n_drives;
    bw_a = desk->drive_bw[0];
    bw_b = desk->drive_bw[1];
    if (desk->cold_pace_bps > 0 && !desk->slots[slot_idx].faulted) {
        desk->slots[slot_idx].faulted = 1;
        uint64_t now_ns = desk_now_ns();
        uint64_t step_ns = (uint64_t)(((__uint128_t)desk->slot_stride_bytes *
                                       UINT64_C(1000000000)) /
                                      desk->cold_pace_bps);
        if (step_ns == 0) {
            step_ns = 1;
        }
        if (desk->cold_pace_next_ns < now_ns) {
            desk->cold_pace_next_ns = now_ns;
        }
        uint64_t target_ns = desk->cold_pace_next_ns;
        desk->cold_pace_next_ns = target_ns + step_ns;
        if (target_ns > now_ns) {
            cold_sleep_ns = target_ns - now_ns;
        }
    }
    pthread_mutex_unlock(&desk->mtx);

    if (cold_sleep_ns > 0) {
        desk_sleep_ns(desk, cold_sleep_ns);
    }

    const uint32_t emode = job->extent_mode;
    int rc = 0;
    uint64_t bytes = 0;

    /* up extent (mode 0 or 1) */
    if (rc == 0 && (emode == 0u || emode == 1u)) {
        uint32_t drv = desk_pick_drive(desk, n_drives, bw_a, bw_b);
        if (up_fds[drv] < 0) drv = (drv == 0) ? 1u : 0u;
        atomic_fetch_add_explicit(&desk->in_flight[drv], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&desk->st_drive_reads[drv], 1, memory_order_relaxed);
        if (up_fds[drv] < 0 || pread_full(up_fds[drv], slot_base, loc.up_bytes, loc.up_offset) != 0) {
            rc = -1;
        } else {
            bytes += loc.up_bytes;
        }
        atomic_fetch_sub_explicit(&desk->in_flight[drv], 1, memory_order_relaxed);
    }
    /* down extent, packed directly after up within the slot (mode 0 or 2) */
    if (rc == 0 && (emode == 0u || emode == 2u)) {
        uint32_t drv = desk_pick_drive(desk, n_drives, bw_a, bw_b);
        if (dn_fds[drv] < 0) drv = (drv == 0) ? 1u : 0u;
        atomic_fetch_add_explicit(&desk->in_flight[drv], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&desk->st_drive_reads[drv], 1, memory_order_relaxed);
        if (dn_fds[drv] < 0 || pread_full(dn_fds[drv], slot_base + loc.up_bytes, loc.down_bytes,
                                          loc.down_offset) != 0) {
            rc = -1;
        } else {
            bytes += loc.down_bytes;
        }
        atomic_fetch_sub_explicit(&desk->in_flight[drv], 1, memory_order_relaxed);
    }

    pthread_mutex_lock(&desk->mtx);
    chonk_slot_t *s = &desk->slots[slot_idx];
    if (bytes > 0) {
        atomic_fetch_add_explicit(&desk->st_bytes_read, bytes, memory_order_relaxed);
    }
    if (rc != 0) {
        s->part_err = 1;
        atomic_fetch_add_explicit(&desk->st_io_errors, 1, memory_order_relaxed);
    }
    if (s->parts_left > 0) s->parts_left--;
    if (desk->job_free_top < desk->job_cap) {
        desk->job_free[desk->job_free_top++] = (uint32_t)(job - desk->job_pool);
    }
    if (s->parts_left == 0) {
        if (s->part_err == 0) {
            s->state = CHONK_SLOT_READY;
            s->io_err = 0;
            if (desk->gpu_offs) {
                atomic_thread_fence(memory_order_release);
                desk->gpu_offs[map_idx] = (uint64_t)slot_idx * desk->slot_stride_bytes;
            }
        } else {
            s->io_err = 1;
            slot_release(desk, (int32_t)slot_idx, 0);
        }
        pthread_cond_broadcast(&desk->state_cv);
    }
    pthread_mutex_unlock(&desk->mtx);
}

static void *desk_worker(void *arg) {
    chonk_desk_t *desk = (chonk_desk_t *)arg;
#ifdef __APPLE__
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    for (;;) {
        pthread_mutex_lock(&desk->mtx);
        while (desk->demand_q == NULL && desk->prefetch_q == NULL &&
               atomic_load_explicit(&desk->quit, memory_order_relaxed) == 0) {
            pthread_cond_wait(&desk->work_cv, &desk->mtx);
        }
        if (atomic_load_explicit(&desk->quit, memory_order_relaxed) != 0 &&
            desk->demand_q == NULL && desk->prefetch_q == NULL) {
            pthread_mutex_unlock(&desk->mtx);
            break;
        }
        chonk_job_t *job = job_q_pop(&desk->demand_q, &desk->demand_q_tail);
        if (job == NULL) {
            job = job_q_pop(&desk->prefetch_q, &desk->prefetch_q_tail);
        }
        pthread_mutex_unlock(&desk->mtx);
        if (job != NULL) {
            desk_run_job(desk, job);
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* job enqueue (caller holds mtx)                                      */

static int desk_enqueue_job(chonk_desk_t *desk, uint32_t priority,
                            uint32_t slot_idx, uint32_t layer, uint32_t expert,
                            uint32_t extent_mode) {
    if (desk->job_free_top == 0) {
        return -1;
    }
    uint32_t ji = desk->job_free[--desk->job_free_top];
    chonk_job_t *job = &desk->job_pool[ji];
    job->priority = priority;
    job->slot_idx = slot_idx;
    job->layer = layer;
    job->expert_id = expert;
    job->extent_mode = extent_mode;
    if (priority == 0) {
        job_q_push(&desk->demand_q, &desk->demand_q_tail, job);
    } else {
        job_q_push(&desk->prefetch_q, &desk->prefetch_q_tail, job);
    }
    pthread_cond_signal(&desk->work_cv);
    return 0;
}

/*
 * Find a slot for a demand miss:
 *   1) If empty_slots > 0, return the first unpinned EMPTY slot within
 *      active_slots (O(1) since released/empty slots sit at lru_tail).
 *   2) Otherwise, pick the first unpinned, non-LOADING slot within
 *      active_slots:
 *        - mru_victim == 0 (decode / small batch): walk from lru_tail (LRU).
 *        - mru_victim != 0 (prefill sweep, n_unique >= 32): walk from lru_head
 *          (MRU — Belady-optimal for cyclic layer sweeps larger than RAM desk,
 *          preventing pure-LRU 0% cyclic thrashing!).
 * Caller holds mtx.
 */
static int32_t desk_find_victim(chonk_desk_t *desk, int mru_victim) {
    if (desk->empty_slots > 0) {
        for (int32_t idx = desk->lru_tail; idx != CHONK_DESK_LRU_NONE;) {
            chonk_slot_t *s = &desk->slots[idx];
            int32_t next = s->lru_prev;
            if (idx < (int32_t)desk->active_slots && s->pin_count == 0 &&
                s->state == CHONK_SLOT_EMPTY) {
                return idx;
            }
            idx = next;
        }
    }
    if (mru_victim) {
        if (desk->decode_protect) {
            /* First pass (only when active decoders are interleaved with prefill!):
             * Belady-optimal MRU eviction of prior-layer prefill slots, while
             * protecting experts touched by recent decode steps (~60 steps =
             * 2048 MoE-layer calls) so concurrent prefill never thrashes active decode! */
            for (int32_t idx = desk->lru_head; idx != CHONK_DESK_LRU_NONE;) {
                chonk_slot_t *s = &desk->slots[idx];
                int32_t next = s->lru_next; /* walk MRU -> LRU */
                if (idx < (int32_t)desk->active_slots && s->pin_count == 0 &&
                    s->state != CHONK_SLOT_LOADING &&
                    !(s->last_decode_gen > 0 && (desk->decode_gen - s->last_decode_gen) < 2048u)) {
                    return idx;
                }
                idx = next;
            }
        }
        /* Pure prefill (decode_protect==0) or fallback if every unpinned slot is decode-hot. */
        for (int32_t idx = desk->lru_head; idx != CHONK_DESK_LRU_NONE;) {
            chonk_slot_t *s = &desk->slots[idx];
            int32_t next = s->lru_next;
            if (idx < (int32_t)desk->active_slots && s->pin_count == 0 &&
                s->state != CHONK_SLOT_LOADING) {
                return idx;
            }
            idx = next;
        }
    } else {
        for (int32_t idx = desk->lru_tail; idx != CHONK_DESK_LRU_NONE;) {
            chonk_slot_t *s = &desk->slots[idx];
            int32_t next = s->lru_prev; /* walk LRU -> MRU */
            if (idx < (int32_t)desk->active_slots && s->pin_count == 0 &&
                s->state != CHONK_SLOT_LOADING) {
                return idx;
            }
            idx = next;
        }
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* public API                                                          */

chonk_desk_t *chonk_desk_init(uint8_t *pool_base,
                              uint32_t max_slots, size_t slot_stride_bytes,
                              uint32_t n_layers, uint32_t n_experts_per_layer,
                              uint32_t n_workers) {
    if (pool_base == NULL || max_slots == 0 ||
        slot_stride_bytes == 0 || n_layers == 0 || n_experts_per_layer == 0 ||
        n_workers == 0) {
        return NULL;
    }
    if ((slot_stride_bytes & 0x3FFFu) != 0) {
        return NULL; /* keep slots 16 KiB aligned for F_NOCACHE */
    }

    chonk_desk_t *desk = (chonk_desk_t *)calloc(1, sizeof(*desk));
    if (desk == NULL) {
        return NULL;
    }
    desk->pool_base = pool_base;
    desk->pool_bytes = (size_t)max_slots * slot_stride_bytes;
    desk->slot_stride_bytes = slot_stride_bytes;
    desk->max_slots = max_slots;
    desk->active_slots = max_slots;
    desk->empty_slots = max_slots;
    desk->n_layers = n_layers;
    desk->n_experts_per_layer = n_experts_per_layer;
    desk->n_workers = 0; /* grows one-by-one as threads are created */
    for (uint32_t d = 0; d < 2; d++) {
        for (uint32_t sp = 0; sp < CHONK_DESK_MAX_SPLITS; sp++) {
            desk->fds[d][sp] = -1;
        }
    }
    desk->drive_bw[0] = 0.53f;
    desk->drive_bw[1] = 0.47f;
    desk->decode_protect = 1;

    const uint64_t n_maps = (uint64_t)n_layers * n_experts_per_layer;
    desk->job_cap = max_slots * 2u;
    desk->slots = (chonk_slot_t *)calloc(max_slots, sizeof(chonk_slot_t));
    desk->slot_of = (int32_t *)malloc(n_maps * sizeof(int32_t));
    desk->locs = (chonk_expert_loc_t *)calloc(n_maps, sizeof(chonk_expert_loc_t));
    desk->job_pool = (chonk_job_t *)calloc(desk->job_cap, sizeof(chonk_job_t));
    desk->job_free = (uint32_t *)malloc(desk->job_cap * sizeof(uint32_t));
    desk->threads = (pthread_t *)calloc(n_workers, sizeof(pthread_t));
    if (desk->slots == NULL || desk->slot_of == NULL || desk->locs == NULL ||
        desk->job_pool == NULL || desk->job_free == NULL ||
        desk->threads == NULL) {
        chonk_desk_destroy(desk);
        return NULL;
    }
    for (uint64_t i = 0; i < n_maps; i++) {
        desk->slot_of[i] = -1;
    }
    for (uint32_t i = 0; i < max_slots; i++) {
        desk->slots[i].state = CHONK_SLOT_EMPTY;
        desk->slots[i].lru_prev = CHONK_DESK_LRU_NONE;
        desk->slots[i].lru_next = CHONK_DESK_LRU_NONE;
    }
    for (uint32_t i = 0; i < desk->job_cap; i++) {
        desk->job_free[i] = i;
    }
    desk->job_free_top = desk->job_cap;
    /* LRU order: index 0 = MRU head, max_slots - 1 = LRU tail */
    desk->lru_head = 0;
    desk->lru_tail = max_slots - 1;
    for (uint32_t i = 0; i + 1 < max_slots; i++) {
        desk->slots[i].lru_next = (int32_t)i + 1;
        desk->slots[i + 1].lru_prev = (int32_t)i;
    }

    if (pthread_mutex_init(&desk->mtx, NULL) != 0 ||
        pthread_cond_init(&desk->work_cv, NULL) != 0 ||
        pthread_cond_init(&desk->state_cv, NULL) != 0) {
        chonk_desk_destroy(desk);
        return NULL;
    }
    desk->mtx_ready = 1;

    uint32_t created = 0;
    for (; created < n_workers; created++) {
        if (pthread_create(&desk->threads[created], NULL, desk_worker, desk) != 0) {
            break;
        }
        desk->n_workers = created + 1; /* destroy joins exactly these */
    }
    if (created == 0) {
        chonk_desk_destroy(desk);
        return NULL;
    }
    return desk;
}

int chonk_desk_add_drive_split(chonk_desk_t *desk, uint32_t drive_idx,
                               uint32_t split_idx, int fd) {
    if (desk == NULL || drive_idx > 1 || split_idx >= CHONK_DESK_MAX_SPLITS || fd < 0) {
        return CHONK_DESK_EINVAL;
    }
    if (fcntl(fd, F_NOCACHE, 1) == -1) {
        return CHONK_DESK_EINVAL;
    }
    pthread_mutex_lock(&desk->mtx);
    desk->fds[drive_idx][split_idx] = fd;
    if (drive_idx + 1 > desk->n_drives) {
        desk->n_drives = drive_idx + 1;
    }
    pthread_mutex_unlock(&desk->mtx);
    return CHONK_DESK_OK;
}

int chonk_desk_add_drive(chonk_desk_t *desk, uint32_t drive_idx, int fd) {
    return chonk_desk_add_drive_split(desk, drive_idx, 0u, fd);
}

void chonk_desk_set_drive_bw(chonk_desk_t *desk, float ratio_a, float ratio_b) {
    if (desk == NULL || ratio_a < 0.0f || ratio_b < 0.0f) {
        return;
    }
    pthread_mutex_lock(&desk->mtx);
    desk->drive_bw[0] = ratio_a;
    desk->drive_bw[1] = ratio_b;
    pthread_mutex_unlock(&desk->mtx);
}

int chonk_desk_map_expert(chonk_desk_t *desk, uint32_t layer,
                          uint32_t expert_id, const chonk_expert_loc_t *loc) {
    if (desk == NULL || loc == NULL || layer >= desk->n_layers ||
        expert_id >= desk->n_experts_per_layer) {
        return CHONK_DESK_EINVAL;
    }
    if (loc->up_bytes == 0 || loc->down_bytes == 0 ||
        loc->up_bytes + loc->down_bytes > desk->slot_stride_bytes) {
        return CHONK_DESK_EINVAL;
    }
    pthread_mutex_lock(&desk->mtx);
    desk->locs[(uint64_t)layer * desk->n_experts_per_layer + expert_id] = *loc;
    pthread_mutex_unlock(&desk->mtx);
    return CHONK_DESK_OK;
}

/* Page-aligned madvise helper over [first_slot, end_slot). Returns 1 if an
 * advise call was issued on at least one full OS page, 0 otherwise. */
static int desk_advise_slot_range(const chonk_desk_t *desk, uint32_t first_slot,
                                  uint32_t end_slot, int advice) {
    if (desk == NULL || desk->pool_base == NULL || advice == 0 || first_slot >= end_slot) {
        return 0;
    }
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return 0;
    }
    const size_t page = (size_t)page_size;
    const size_t start_off = (size_t)first_slot * desk->slot_stride_bytes;
    const size_t end_off = (size_t)end_slot * desk->slot_stride_bytes;
    if (end_off > desk->pool_bytes) {
        return 0;
    }
    const uintptr_t start = (uintptr_t)desk->pool_base + start_off;
    const uintptr_t end = (uintptr_t)desk->pool_base + end_off;
    const uintptr_t aligned_start = (start + page - 1) & ~((uintptr_t)page - 1);
    const uintptr_t aligned_end = end & ~((uintptr_t)page - 1);
    if (aligned_start >= aligned_end) {
        return 0;
    }
    (void)madvise((void *)aligned_start, aligned_end - aligned_start, advice);
    return 1;
}

static void desk_mark_slot_reuse(chonk_desk_t *desk, uint32_t slot_idx) {
    if (!desk->slots[slot_idx].reusable) {
        return;
    }
    desk->slots[slot_idx].reusable = 0;
#if defined(MADV_FREE_REUSE)
    (void)desk_advise_slot_range(desk, slot_idx, slot_idx + 1u, MADV_FREE_REUSE);
#endif
}

int chonk_desk_set_active_slots(chonk_desk_t *desk, uint32_t new_active) {
    if (desk == NULL || new_active > desk->max_slots) {
        return CHONK_DESK_EINVAL;
    }
    pthread_mutex_lock(&desk->mtx);
    if (new_active < desk->active_slots) {
        const uint32_t old_active = desk->active_slots;
        /* Evict unpinned LRU slots with index >= new_active so idle KV slabs
         * can lend / reclaim desk memory cleanly. */
        for (int32_t idx = desk->lru_tail; idx != CHONK_DESK_LRU_NONE;) {
            chonk_slot_t *s = &desk->slots[idx];
            int32_t next = s->lru_prev;
            if (idx >= (int32_t)new_active && s->pin_count == 0 &&
                s->state != CHONK_SLOT_LOADING && s->state != CHONK_SLOT_EMPTY) {
                slot_release(desk, idx, 1);
            }
            idx = next;
        }

        /* Only a completely idle suffix is safe to advise.  A pinned or
         * loading slot stops the scan: never discard pages belonging to an
         * active slot, even when an earlier tail slot is clean. */
        uint32_t first_clean_tail = old_active;
        while (first_clean_tail > new_active) {
            chonk_slot_t *s = &desk->slots[first_clean_tail - 1];
            if (s->pin_count != 0 || s->state == CHONK_SLOT_LOADING) {
                break;
            }
            first_clean_tail--;
        }
        if (first_clean_tail < old_active) {
#if defined(MADV_FREE_REUSABLE)
            /* macOS XNU: MADV_FREE is lazy (stays in phys_footprint until global
             * pressure); MADV_FREE_REUSABLE drops phys_footprint immediately,
             * even on live Metal newBufferWithBytesNoCopy buffers. */
            const int advice = MADV_FREE_REUSABLE;
#elif defined(MADV_FREE)
            const int advice = MADV_FREE;
#elif defined(MADV_DONTNEED)
            const int advice = MADV_DONTNEED;
#else
            const int advice = 0;
#endif
            if (desk_advise_slot_range(desk, first_clean_tail, old_active, advice)) {
                for (uint32_t fi = first_clean_tail; fi < old_active; fi++) {
                    desk->slots[fi].faulted = 0;
#if defined(MADV_FREE_REUSABLE)
                    desk->slots[fi].reusable = 1;
#endif
                }
            }
        }
    }
    desk->active_slots = new_active;
    pthread_mutex_unlock(&desk->mtx);
    return CHONK_DESK_OK;
}

void chonk_desk_set_decode_protect(chonk_desk_t *desk, int enable) {
    if (desk == NULL) return;
    pthread_mutex_lock(&desk->mtx);
    desk->decode_protect = enable ? 1 : 0;
    pthread_mutex_unlock(&desk->mtx);
}

void chonk_desk_set_cold_fault_mbps(chonk_desk_t *desk, uint32_t mbps) {
    if (desk == NULL) return;
    pthread_mutex_lock(&desk->mtx);
    desk->cold_pace_bps = (uint64_t)mbps * UINT64_C(1024) * UINT64_C(1024);
    desk->cold_pace_next_ns = 0;
    pthread_mutex_unlock(&desk->mtx);
}

int chonk_desk_lookup_and_fetch(chonk_desk_t *desk, uint32_t layer,
                                const uint32_t *unique_experts,
                                uint32_t n_unique, chonk_desk_plan_t *out_plan) {
    if (desk == NULL || unique_experts == NULL || out_plan == NULL ||
        layer >= desk->n_layers || n_unique > CHONK_DESK_MAX_BATCH) {
        return CHONK_DESK_EINVAL;
    }

    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->layer = layer;

    pthread_mutex_lock(&desk->mtx);
    /* Prefill sweep (n_unique >= 96 on 512-expert models, or >= 50% of experts
     * on tiny test tables) uses MRU eviction while decode/batched-MTP (T<=8,
     * n_unique <= 80) stays on pure LRU and marks experts decode-hot! */
    const int use_mru = (n_unique >= 96u ||
                         (n_unique >= 32u && n_unique * 2u >= desk->n_experts_per_layer)) ? 1 : 0;
    const int is_decode = !use_mru;
    if (is_decode) {
        desk->decode_gen++;
    }
    int rc = CHONK_DESK_OK;
    for (uint32_t i = 0; i < n_unique; i++) {
        uint32_t expert = unique_experts[i];
        if (expert >= desk->n_experts_per_layer) {
            rc = CHONK_DESK_EINVAL;
            break;
        }
        int32_t map_idx = (int32_t)((uint64_t)layer * desk->n_experts_per_layer + expert);
        int32_t slot_idx = desk->slot_of[map_idx];

        if (slot_idx >= 0) {
            chonk_slot_t *s = &desk->slots[slot_idx];
            if (s->state == CHONK_SLOT_READY) {
                s->pin_count++;
                if (is_decode) s->last_decode_gen = desk->decode_gen;
                if (!use_mru || !desk->decode_protect ||
                    !(s->last_decode_gen > 0 &&
                      (desk->decode_gen - s->last_decode_gen) < 2048u)) {
                    lru_touch(desk, slot_idx);
                }
                atomic_fetch_add_explicit(&desk->st_hits, 1, memory_order_relaxed);
                out_plan->hit_experts[out_plan->n_hits] = expert;
                out_plan->hit_slots[out_plan->n_hits] = (uint32_t)slot_idx;
                out_plan->n_hits++;
                continue;
            }
            if (s->state == CHONK_SLOT_LOADING) {
                s->pin_count++;
                if (is_decode) s->last_decode_gen = desk->decode_gen;
                lru_touch(desk, slot_idx);
                atomic_fetch_add_explicit(&desk->st_misses, 1, memory_order_relaxed);
                out_plan->miss_experts[out_plan->n_misses] = expert;
                out_plan->miss_slots[out_plan->n_misses] = (uint32_t)slot_idx;
                out_plan->n_misses++;
                continue;
            }
        }

        /* Not resident: claim a slot (EMPTY first, else MRU on prefill sweep / LRU on decode). */
        int32_t victim = desk_find_victim(desk, use_mru);
        if (victim < 0) {
            rc = CHONK_DESK_ENOSPC;
            break;
        }
        chonk_slot_t *v = &desk->slots[victim];
        if (v->state != CHONK_SLOT_EMPTY) {
            slot_release(desk, victim, 1); /* evict the old mapping */
        }
        if (desk->empty_slots > 0) desk->empty_slots--;
        desk_mark_slot_reuse(desk, (uint32_t)victim);
        v->layer = (int32_t)layer;
        v->expert_id = (int32_t)expert;
        v->state = CHONK_SLOT_LOADING;
        v->io_err = 0;
        v->part_err = 0;
        v->pin_count = 1;
        v->last_decode_gen = is_decode ? desk->decode_gen : 0;
        desk->slot_of[map_idx] = victim;
        lru_touch(desk, victim);
        atomic_fetch_add_explicit(&desk->st_misses, 1, memory_order_relaxed);
        out_plan->miss_experts[out_plan->n_misses] = expert;
        out_plan->miss_slots[out_plan->n_misses] = (uint32_t)victim;
        out_plan->n_misses++;
        /* R4-4: Parallel up || down NVMe pread for low-QD decode misses (1.35x faster 1-exp miss)! */
        const int split_ud = (is_decode && desk->n_workers >= 2u && desk->job_free_top >= 2u);
        v->parts_left = split_ud ? 2 : 1;
        if (split_ud) {
            (void)desk_enqueue_job(desk, 0, (uint32_t)victim, layer, expert, 1u);
            (void)desk_enqueue_job(desk, 0, (uint32_t)victim, layer, expert, 2u);
        } else if (desk_enqueue_job(desk, 0, (uint32_t)victim, layer, expert, 0u) != 0) {
            /* No free job slot: roll the claim back. */
            v->pin_count = 0;
            v->parts_left = 0;
            slot_release(desk, victim, 0);
            out_plan->n_misses--;
            atomic_fetch_sub_explicit(&desk->st_misses, 1, memory_order_relaxed);
            rc = CHONK_DESK_ENOMEM;
            break;
        }
    }
    out_plan->batch_id =
        atomic_fetch_add_explicit(&desk->batch_counter, 1, memory_order_relaxed) + 1;
    pthread_mutex_unlock(&desk->mtx);
    return rc;
}

int chonk_desk_wait(chonk_desk_t *desk, const chonk_desk_plan_t *plan) {
    if (desk == NULL || plan == NULL) {
        return CHONK_DESK_EINVAL;
    }
    int err = 0;
    pthread_mutex_lock(&desk->mtx);
    for (uint32_t i = 0; i < plan->n_misses; i++) {
        uint32_t slot_idx = plan->miss_slots[i];
        if (slot_idx >= desk->max_slots) {
            err = CHONK_DESK_EINVAL;
            continue;
        }
        chonk_slot_t *s = &desk->slots[slot_idx];
        while (s->state == CHONK_SLOT_LOADING) {
            pthread_cond_wait(&desk->state_cv, &desk->mtx);
        }
        if (s->state != CHONK_SLOT_READY || s->io_err != 0) {
            err = CHONK_DESK_EIO;
        }
    }
    pthread_mutex_unlock(&desk->mtx);
    return err;
}

void chonk_desk_unpin(chonk_desk_t *desk, const chonk_desk_plan_t *plan) {
    if (desk == NULL || plan == NULL) {
        return;
    }
    pthread_mutex_lock(&desk->mtx);
    for (uint32_t i = 0; i < plan->n_hits; i++) {
        uint32_t slot_idx = plan->hit_slots[i];
        if (slot_idx < desk->max_slots && desk->slots[slot_idx].pin_count > 0) {
            desk->slots[slot_idx].pin_count--;
        }
    }
    for (uint32_t i = 0; i < plan->n_misses; i++) {
        uint32_t slot_idx = plan->miss_slots[i];
        if (slot_idx < desk->max_slots && desk->slots[slot_idx].pin_count > 0) {
            desk->slots[slot_idx].pin_count--;
        }
    }
    pthread_mutex_unlock(&desk->mtx);
}

int chonk_desk_prefetch_carousel(chonk_desk_t *desk, uint32_t layer,
                                 const uint32_t *experts, uint32_t n_experts) {
    if (desk == NULL || experts == NULL || layer >= desk->n_layers ||
        n_experts > CHONK_DESK_MAX_BATCH) {
        return CHONK_DESK_EINVAL;
    }
    int enqueued = 0;
    pthread_mutex_lock(&desk->mtx);
    for (uint32_t i = 0; i < n_experts; i++) {
        uint32_t expert = experts[i];
        if (expert >= desk->n_experts_per_layer) {
            continue; /* best effort: skip unknown experts */
        }
        int32_t map_idx = (int32_t)((uint64_t)layer * desk->n_experts_per_layer + expert);
        int32_t slot_idx = desk->slot_of[map_idx];
        if (slot_idx >= 0) {
            continue; /* already READY or LOADING */
        }
        /* Best effort: only free EMPTY slots inside active_slots; never
         * evict, so priority-0 demand misses are never starved. */
        int32_t victim = -1;
        for (int32_t idx = desk->lru_tail; idx != CHONK_DESK_LRU_NONE;) {
            chonk_slot_t *s = &desk->slots[idx];
            int32_t next = s->lru_prev;
            if (idx < (int32_t)desk->active_slots && s->pin_count == 0 &&
                s->state == CHONK_SLOT_EMPTY) {
                victim = idx;
                break;
            }
            idx = next;
        }
        if (victim < 0) {
            continue;
        }
        chonk_slot_t *v = &desk->slots[victim];
        if (desk->empty_slots > 0) desk->empty_slots--;
        desk_mark_slot_reuse(desk, (uint32_t)victim);
        v->layer = (int32_t)layer;
        v->expert_id = (int32_t)expert;
        v->state = CHONK_SLOT_LOADING;
        v->io_err = 0;
        v->part_err = 0;
        v->parts_left = 1;
        v->pin_count = 0; /* unpinned best-effort; LOADING blocks eviction */
        desk->slot_of[map_idx] = victim;
        lru_touch(desk, victim);
        if (desk_enqueue_job(desk, 1, (uint32_t)victim, layer, expert, 0u) != 0) {
            v->pin_count = 0;
            v->parts_left = 0;
            slot_release(desk, victim, 0);
            continue;
        }
        enqueued++;
    }
    pthread_mutex_unlock(&desk->mtx);
    return enqueued;
}

int chonk_desk_get_stats(chonk_desk_t *desk, chonk_desk_stats_t *out) {
    if (desk == NULL || out == NULL) {
        return CHONK_DESK_EINVAL;
    }
    out->hits = atomic_load_explicit(&desk->st_hits, memory_order_relaxed);
    out->misses = atomic_load_explicit(&desk->st_misses, memory_order_relaxed);
    out->evictions = atomic_load_explicit(&desk->st_evictions, memory_order_relaxed);
    out->bytes_read = atomic_load_explicit(&desk->st_bytes_read, memory_order_relaxed);
    out->drive_reads[0] = atomic_load_explicit(&desk->st_drive_reads[0],
                                               memory_order_relaxed);
    out->drive_reads[1] = atomic_load_explicit(&desk->st_drive_reads[1],
                                               memory_order_relaxed);
    out->io_errors = atomic_load_explicit(&desk->st_io_errors, memory_order_relaxed);
    return CHONK_DESK_OK;
}

void chonk_desk_set_gpu_offs(chonk_desk_t *desk, uint64_t *gpu_offs) {
    if (!desk) return;
    pthread_mutex_lock(&desk->mtx);
    desk->gpu_offs = gpu_offs;
    if (gpu_offs) {
        uint64_t n_maps = (uint64_t)desk->n_layers * desk->n_experts_per_layer;
        for (uint64_t i = 0; i < n_maps; i++) {
            int32_t si = desk->slot_of[i];
            if (si >= 0 && desk->slots[si].state == CHONK_SLOT_READY) {
                gpu_offs[i] = (uint64_t)si * desk->slot_stride_bytes;
            } else {
                gpu_offs[i] = UINT64_MAX;
            }
        }
    }
    pthread_mutex_unlock(&desk->mtx);
}

uint32_t chonk_desk_touch_gpu_hits(chonk_desk_t *desk,
                                   const uint32_t *layers, uint32_t n_layers,
                                   const int32_t *all_topk_ids,
                                   uint32_t per_layer_n) {
    if (!desk || !layers || n_layers == 0 || !all_topk_ids || per_layer_n == 0) return 0u;
    uint32_t total_hits = 0u;
    pthread_mutex_lock(&desk->mtx);
    for (uint32_t li = 0; li < n_layers; li++) {
        uint32_t layer = layers[li];
        if (layer >= desk->n_layers) continue;
        desk->decode_gen++;
        const int32_t *ids = all_topk_ids + (size_t)layer * per_layer_n;
        uint64_t seen[8] = {0};
        uint32_t layer_hits = 0u;
        for (uint32_t i = 0; i < per_layer_n; i++) {
            uint32_t e = (uint32_t)ids[i];
            if (e >= desk->n_experts_per_layer) continue;
            if (e < 512u) {
                uint64_t bit = UINT64_C(1) << (e & 63u);
                if (seen[e >> 6] & bit) continue;
                seen[e >> 6] |= bit;
            }
            int32_t si = desk->slot_of[(size_t)layer * desk->n_experts_per_layer + e];
            if (si >= 0 && desk->slots[si].state == CHONK_SLOT_READY) {
                desk->slots[si].last_decode_gen = desk->decode_gen;
                lru_touch(desk, si);
                layer_hits++;
            }
        }
        total_hits += layer_hits;
    }
    if (total_hits > 0u) {
        atomic_fetch_add_explicit(&desk->st_hits, total_hits, memory_order_relaxed);
    }
    pthread_mutex_unlock(&desk->mtx);
    return total_hits;
}

void chonk_desk_destroy(chonk_desk_t *desk) {
    if (desk == NULL) {
        return;
    }
    if (desk->mtx_ready) {
        if (desk->threads != NULL && desk->n_workers > 0) {
            atomic_store_explicit(&desk->quit, 1, memory_order_relaxed);
            pthread_mutex_lock(&desk->mtx);
            pthread_cond_broadcast(&desk->work_cv);
            pthread_mutex_unlock(&desk->mtx);
            for (uint32_t i = 0; i < desk->n_workers; i++) {
                pthread_join(desk->threads[i], NULL);
            }
        }
        pthread_mutex_destroy(&desk->mtx);
        pthread_cond_destroy(&desk->work_cv);
        pthread_cond_destroy(&desk->state_cv);
    }
    free(desk->slots);
    free(desk->slot_of);
    free(desk->locs);
    free(desk->job_pool);
    free(desk->job_free);
    free(desk->threads);
    free(desk);
}