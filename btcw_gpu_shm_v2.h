#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace btcw_gpu {

static constexpr const char* SHM_NAME = "/shared_mem";
static constexpr uint32_t SHM_MAGIC = 0x32574342u; // "BCW2" in little-endian
static constexpr uint32_t SHM_VERSION = 2u;

static constexpr uint32_t CTX_SIZE_BYTES = 8u * 20u;
static constexpr uint32_t KEY_SIZE_BYTES = 32u;
static constexpr uint32_t HASH_NO_SIG_SIZE_BYTES = 32u;
static constexpr uint32_t TOTAL_BYTES_SEND = CTX_SIZE_BYTES + KEY_SIZE_BYTES + HASH_NO_SIG_SIZE_BYTES;
static constexpr uint32_t CANDIDATE_QUEUE_SIZE = 256u;

struct alignas(8) CandidateSlot {
    uint64_t nonce;
    uint64_t job_sequence;
    uint32_t gpu_id;
    uint32_t reserved;
};

struct alignas(8) SharedDataV2 {
    uint32_t magic;
    uint32_t version;
    uint32_t struct_size;
    uint32_t queue_size;

    volatile uint64_t job_sequence;          // odd while node writes data, even when stable
    volatile uint64_t candidate_write_index; // miner-owned monotonically increasing index
    volatile uint64_t candidate_read_index;  // node-owned monotonically increasing index

    volatile uint64_t node_candidates_seen;
    volatile uint64_t node_candidates_stale;
    volatile uint64_t node_candidates_rejected;
    volatile uint64_t node_blocks_found;

    uint8_t data[TOTAL_BYTES_SEND];
    CandidateSlot candidates[CANDIDATE_QUEUE_SIZE];
};

static_assert(sizeof(CandidateSlot) == 24, "CandidateSlot ABI changed");
static_assert(offsetof(SharedDataV2, data) == 72, "SharedDataV2 header ABI changed");
static_assert(sizeof(SharedDataV2) == 6440, "SharedDataV2 ABI changed");

inline uint64_t load_u64(const volatile uint64_t* ptr) {
#ifdef _WIN32
    return static_cast<uint64_t>(InterlockedCompareExchange64(
        reinterpret_cast<volatile LONG64*>(const_cast<volatile uint64_t*>(ptr)), 0, 0));
#else
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#endif
}

inline void store_u64(volatile uint64_t* ptr, uint64_t value) {
#ifdef _WIN32
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(ptr), static_cast<LONG64>(value));
#else
    __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
#endif
}

inline uint64_t fetch_add_u64(volatile uint64_t* ptr, uint64_t value) {
#ifdef _WIN32
    return static_cast<uint64_t>(InterlockedExchangeAdd64(
        reinterpret_cast<volatile LONG64*>(ptr), static_cast<LONG64>(value)));
#else
    return __atomic_fetch_add(ptr, value, __ATOMIC_ACQ_REL);
#endif
}

inline void release_fence() {
#ifdef _WIN32
    MemoryBarrier();
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

inline void acquire_fence() {
#ifdef _WIN32
    MemoryBarrier();
#else
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}

inline bool valid_header(const volatile SharedDataV2* shared) {
    return shared != nullptr &&
           shared->magic == SHM_MAGIC &&
           shared->version == SHM_VERSION &&
           shared->struct_size == sizeof(SharedDataV2) &&
           shared->queue_size == CANDIDATE_QUEUE_SIZE;
}

inline void initialize(volatile SharedDataV2* shared) {
    std::memset(const_cast<SharedDataV2*>(shared), 0, sizeof(SharedDataV2));
    shared->magic = SHM_MAGIC;
    shared->version = SHM_VERSION;
    shared->struct_size = static_cast<uint32_t>(sizeof(SharedDataV2));
    shared->queue_size = CANDIDATE_QUEUE_SIZE;
    store_u64(&shared->job_sequence, 0);
    store_u64(&shared->candidate_write_index, 0);
    store_u64(&shared->candidate_read_index, 0);
}

// Node-side seqlock publication. Returns the stable even job sequence.
inline uint64_t publish_job(volatile SharedDataV2* shared, const uint8_t* job_data) {
    uint64_t seq = load_u64(&shared->job_sequence);
    if (seq & 1u) ++seq;
    const uint64_t writing_seq = seq + 1u;
    const uint64_t stable_seq = seq + 2u;
    store_u64(&shared->job_sequence, writing_seq);
    release_fence();
    std::memcpy(const_cast<uint8_t*>(shared->data), job_data, TOTAL_BYTES_SEND);
    release_fence();
    store_u64(&shared->job_sequence, stable_seq);
    return stable_seq;
}

inline uint64_t publish_empty_job(volatile SharedDataV2* shared) {
    uint8_t zeros[TOTAL_BYTES_SEND]{};
    return publish_job(shared, zeros);
}

// Miner-side stable snapshot. Returns false while a write is in progress or no job exists.
inline bool read_job_snapshot(const volatile SharedDataV2* shared,
                              uint8_t* out_data,
                              uint64_t& out_sequence) {
    const uint64_t seq1 = load_u64(&shared->job_sequence);
    if (seq1 == 0 || (seq1 & 1u)) return false;
    acquire_fence();
    std::memcpy(out_data, const_cast<const uint8_t*>(shared->data), TOTAL_BYTES_SEND);
    acquire_fence();
    const uint64_t seq2 = load_u64(&shared->job_sequence);
    if (seq1 != seq2 || (seq2 & 1u)) return false;
    out_sequence = seq2;
    return true;
}

// Single-producer (miner publisher thread) queue push.
inline bool try_push_candidate(volatile SharedDataV2* shared, const CandidateSlot& candidate) {
    const uint64_t write_index = load_u64(&shared->candidate_write_index);
    const uint64_t read_index = load_u64(&shared->candidate_read_index);
    if (write_index - read_index >= CANDIDATE_QUEUE_SIZE) return false;

    CandidateSlot* slot = const_cast<CandidateSlot*>(
        &shared->candidates[write_index % CANDIDATE_QUEUE_SIZE]);
    slot->nonce = candidate.nonce;
    slot->job_sequence = candidate.job_sequence;
    slot->gpu_id = candidate.gpu_id;
    slot->reserved = 0;
    release_fence();
    store_u64(&shared->candidate_write_index, write_index + 1u);
    return true;
}

// Single-consumer (node GPU polling thread) queue pop.
inline bool try_pop_candidate(volatile SharedDataV2* shared, CandidateSlot& candidate) {
    const uint64_t read_index = load_u64(&shared->candidate_read_index);
    const uint64_t write_index = load_u64(&shared->candidate_write_index);
    if (read_index == write_index) return false;

    acquire_fence();
    const CandidateSlot* slot = const_cast<const CandidateSlot*>(
        &shared->candidates[read_index % CANDIDATE_QUEUE_SIZE]);
    candidate = *slot;
    acquire_fence();
    store_u64(&shared->candidate_read_index, read_index + 1u);
    return true;
}

} // namespace btcw_gpu
