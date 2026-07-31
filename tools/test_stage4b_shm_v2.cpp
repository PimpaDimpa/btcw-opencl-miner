#include "../btcw_gpu_shm_v2.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

int main() {
    btcw_gpu::SharedDataV2 shared{};
    btcw_gpu::initialize(&shared);
    assert(btcw_gpu::valid_header(&shared));

    uint8_t job[btcw_gpu::TOTAL_BYTES_SEND]{};
    for (uint32_t i = 0; i < btcw_gpu::TOTAL_BYTES_SEND; ++i) job[i] = static_cast<uint8_t>(i ^ 0x5a);
    const uint64_t job_seq = btcw_gpu::publish_job(&shared, job);
    assert(job_seq != 0 && (job_seq & 1u) == 0);

    uint8_t snapshot[btcw_gpu::TOTAL_BYTES_SEND]{};
    uint64_t read_seq = 0;
    assert(btcw_gpu::read_job_snapshot(&shared, snapshot, read_seq));
    assert(read_seq == job_seq);
    assert(std::memcmp(job, snapshot, sizeof(job)) == 0);

    constexpr uint64_t count = 200000;
    std::atomic<bool> producer_done{false};
    std::thread producer([&] {
        for (uint64_t i = 0; i < count; ++i) {
            btcw_gpu::CandidateSlot candidate{
                0x0100000000000000ULL | i,
                job_seq,
                static_cast<uint32_t>((i % 10) + 1),
                0
            };
            while (!btcw_gpu::try_push_candidate(&shared, candidate)) std::this_thread::yield();
        }
        producer_done.store(true, std::memory_order_release);
    });

    uint64_t expected = 0;
    while (expected < count) {
        btcw_gpu::CandidateSlot candidate{};
        if (!btcw_gpu::try_pop_candidate(&shared, candidate)) {
            assert(!producer_done.load(std::memory_order_acquire) || expected == count);
            std::this_thread::yield();
            continue;
        }
        assert(candidate.nonce == (0x0100000000000000ULL | expected));
        assert(candidate.job_sequence == job_seq);
        assert(candidate.gpu_id == static_cast<uint32_t>((expected % 10) + 1));
        ++expected;
    }
    producer.join();

    assert(btcw_gpu::load_u64(&shared.candidate_write_index) == count);
    assert(btcw_gpu::load_u64(&shared.candidate_read_index) == count);
    std::cout << "PASS: shm v2 seqlock snapshot and SPSC queue, candidates=" << count << "\n";
    return 0;
}
