// =============================================================================
// BTCW OpenCL GPU Miner - Stage 5A Turing/CMP50HX host
// =============================================================================
// One Linux process owns all selected OpenCL GPUs. GPU worker threads feed a
// single host candidate broker, and one publisher writes an SPSC ring in the
// BTCW node's shared-memory v2 protocol. The Stage 4B lossless multi-GPU transport is retained. Mode 9 adds a
// Turing/CMP50HX comb8 specialization and requires Local=256.
//
// Usage:
//   ./btcw_opencl_miner 1-10
//   ./btcw_opencl_miner 1-10 --retune
//   ./btcw_opencl_miner 1-10 --retune --tune-only
//   ./btcw_opencl_miner all 524288 256 4 9
//   ./btcw_opencl_miner 1-10 524288 256 4 9
//   ./btcw_opencl_miner 1,3,5 524288 256 4 9
//   ./btcw_opencl_miner 1 524288 256 4 9
// =============================================================================

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdarg>
#include <chrono>
#include <ctime>
#include <thread>
#include <atomic>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <stdexcept>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <set>
#include <memory>
#include <iomanip>
#include <map>
#include <cmath>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include "btcw_gpu_shm_v2.h"

static std::atomic<bool> g_running{true};
static std::mutex g_print_mutex;

static void signal_handler(int) {
    g_running.store(false, std::memory_order_release);
}

static void print_timestamp_unlocked() {
    const time_t now = time(nullptr);
    struct tm tm_buf{};
    localtime_r(&now, &tm_buf);
    char buf[16];
    strftime(buf, sizeof(buf), "%H:%M:%S", &tm_buf);
    std::printf("[%s] ", buf);
}

static void log_line(const char* fmt, ...) {
    std::lock_guard<std::mutex> lock(g_print_mutex);
    print_timestamp_unlocked();
    va_list args;
    va_start(args, fmt);
    std::vprintf(fmt, args);
    va_end(args);
    std::fflush(stdout);
}

static uint64_t diagnostic_job_id(const uint8_t* data, size_t size) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < size; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static bool all_zero(const uint8_t* data, size_t size) {
    uint8_t v = 0;
    for (size_t i = 0; i < size; ++i) v |= data[i];
    return v == 0;
}

static const char* cl_err_str(cl_int err) {
    switch (err) {
        case CL_SUCCESS: return "CL_SUCCESS";
        case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
        case CL_DEVICE_NOT_AVAILABLE: return "CL_DEVICE_NOT_AVAILABLE";
        case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
        case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
        case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
        case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
        case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
        case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
        case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
        case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
        case CL_INVALID_PROGRAM: return "CL_INVALID_PROGRAM";
        case CL_INVALID_PROGRAM_EXECUTABLE: return "CL_INVALID_PROGRAM_EXECUTABLE";
        case CL_INVALID_KERNEL_NAME: return "CL_INVALID_KERNEL_NAME";
        case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
        case CL_INVALID_ARG_INDEX: return "CL_INVALID_ARG_INDEX";
        case CL_INVALID_ARG_VALUE: return "CL_INVALID_ARG_VALUE";
        case CL_INVALID_ARG_SIZE: return "CL_INVALID_ARG_SIZE";
        case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
        case CL_INVALID_WORK_DIMENSION: return "CL_INVALID_WORK_DIMENSION";
        case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
        case CL_INVALID_WORK_ITEM_SIZE: return "CL_INVALID_WORK_ITEM_SIZE";
        case CL_INVALID_GLOBAL_OFFSET: return "CL_INVALID_GLOBAL_OFFSET";
        case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
        default: return "UNKNOWN_CL_ERROR";
    }
}

static void cl_check(cl_int err, const char* operation) {
    if (err != CL_SUCCESS) {
        std::ostringstream ss;
        ss << operation << " failed: " << cl_err_str(err) << " (" << err << ")";
        throw std::runtime_error(ss.str());
    }
}

static std::string read_file_to_string(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) throw std::runtime_error("Cannot open file: " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct DeviceEntry {
    cl_platform_id platform{};
    cl_device_id device{};
    std::string name;
    std::string vendor;
    cl_uint compute_units{};
    cl_ulong global_mem{};
    size_t max_wg_size{};
    unsigned global_index{}; // 1-based; also encoded in nonce upper byte
};

struct PendingCandidate {
    uint64_t nonce{};
    uint64_t job_sequence{};
    uint32_t gpu_id{};
};

class CandidateBroker {
public:
    bool push(const PendingCandidate& candidate) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_not_full.wait(lock, [&] { return !g_running.load() || m_queue.size() < MAX_PENDING; });
        if (!g_running.load()) return false;
        m_queue.push_back(candidate);
        m_not_empty.notify_one();
        return true;
    }

    bool pop(PendingCandidate& candidate) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_not_empty.wait_for(lock, std::chrono::milliseconds(100), [&] {
            return !g_running.load() || !m_queue.empty();
        });
        if (m_queue.empty()) return false;
        candidate = m_queue.front();
        m_queue.pop_front();
        m_not_full.notify_one();
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_queue.size();
    }

    void wake_all() {
        m_not_empty.notify_all();
        m_not_full.notify_all();
    }

private:
    static constexpr size_t MAX_PENDING = 4096;
    mutable std::mutex m_mutex;
    std::condition_variable m_not_empty;
    std::condition_variable m_not_full;
    std::deque<PendingCandidate> m_queue;
};

struct GlobalCounters {
    std::atomic<uint64_t> generated{0};
    std::atomic<uint64_t> submitted{0};
    std::atomic<uint64_t> stale_before_submit{0};
    std::atomic<uint64_t> queue_full_waits{0};
};

struct WorkerStats {
    std::atomic<double> gpu_mh{0.0};
    std::atomic<double> wall_mh{0.0};
    std::atomic<double> kernel_ms{0.0};
    std::atomic<uint64_t> candidates{0};
    std::atomic<uint64_t> stale{0};
    std::atomic<uint64_t> job_sequence{0};
    std::atomic<uint64_t> job_id{0};
    std::atomic<uint64_t> job_updates{0};
    std::atomic<bool> ready{false};
    std::atomic<bool> active{false};
};

class GpuWorker {
public:
    GpuWorker(const DeviceEntry& device,
              size_t requested_global,
              size_t requested_local,
              int nonces_per_thread,
              int ecmult_mode,
              const std::string& combined_source,
              CandidateBroker& broker,
              GlobalCounters& counters,
              volatile btcw_gpu::SharedDataV2* shared)
        : m_device(device),
          m_requested_global(requested_global),
          m_requested_local(requested_local),
          m_nonces_per_thread(nonces_per_thread),
          m_ecmult_mode(ecmult_mode),
          m_source(combined_source),
          m_broker(broker),
          m_counters(counters),
          m_shared(shared) {}

    ~GpuWorker() { cleanup(); }

    WorkerStats& stats() { return m_stats; }
    const DeviceEntry& device() const { return m_device; }
    size_t global_size() const { return m_global_size; }
    size_t local_size() const { return m_local_size; }
    cl_ulong private_mem() const { return m_private_mem; }

    double benchmark(unsigned rounds = 3) {
        const std::vector<uint8_t> key(btcw_gpu::KEY_SIZE_BYTES, 0x42);
        const std::vector<uint8_t> hash(btcw_gpu::HASH_NO_SIG_SIZE_BYTES, 0x24);
        const cl_uint zero = 0;
        const cl_uint gpu_id = m_device.global_index;
        cl_ulong nonce_base = 0;
        cl_check(clEnqueueWriteBuffer(m_queue, m_key_data, CL_TRUE, 0, key.size(),
                                      key.data(), 0, nullptr, nullptr), "autotune key");
        cl_check(clEnqueueWriteBuffer(m_queue, m_hash_no_sig, CL_TRUE, 0, hash.size(),
                                      hash.data(), 0, nullptr, nullptr), "autotune hash");
        cl_check(clSetKernelArg(m_kernel, 0, sizeof(cl_mem), &m_key_data), "autotune arg0");
        cl_check(clSetKernelArg(m_kernel, 1, sizeof(cl_mem), &m_hash_no_sig), "autotune arg1");
        cl_check(clSetKernelArg(m_kernel, 2, sizeof(cl_mem), &m_result_nonce), "autotune arg2");
        cl_check(clSetKernelArg(m_kernel, 3, sizeof(cl_mem), &m_result_found), "autotune arg3");
        cl_check(clSetKernelArg(m_kernel, 5, sizeof(cl_uint), &gpu_id), "autotune arg5");
        cl_check(clSetKernelArg(m_kernel, 6, sizeof(cl_mem), &m_ecmult_table), "autotune arg6");

        uint64_t total_ns = 0;
        for (unsigned i = 0; i <= rounds; ++i) {
            cl_check(clEnqueueWriteBuffer(m_queue, m_result_found, CL_TRUE, 0, sizeof(zero),
                                          &zero, 0, nullptr, nullptr), "autotune reset");
            cl_check(clSetKernelArg(m_kernel, 4, sizeof(cl_ulong), &nonce_base), "autotune arg4");
            cl_event event = nullptr;
            cl_check(clEnqueueNDRangeKernel(m_queue, m_kernel, 1, nullptr, &m_global_size,
                                            &m_local_size, 0, nullptr, &event), "autotune kernel");
            cl_check(clWaitForEvents(1, &event), "autotune wait");
            cl_ulong start_ns = 0, end_ns = 0;
            cl_check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START,
                                             sizeof(start_ns), &start_ns, nullptr), "autotune start");
            cl_check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END,
                                             sizeof(end_ns), &end_ns, nullptr), "autotune end");
            clReleaseEvent(event);
            if (i > 0 && end_ns > start_ns) total_ns += static_cast<uint64_t>(end_ns - start_ns);
            nonce_base += m_global_size * static_cast<uint64_t>(m_nonces_per_thread);
        }
        if (total_ns == 0) throw std::runtime_error("OpenCL profiler returned zero autotune time");
        const double nonces = static_cast<double>(m_global_size) * m_nonces_per_thread * rounds;
        return nonces / (static_cast<double>(total_ns) * 1.0e-9) / 1.0e6;
    }

    void initialize() {
        cl_int err = CL_SUCCESS;
        m_context = clCreateContext(nullptr, 1, &m_device.device, nullptr, nullptr, &err);
        cl_check(err, "clCreateContext");
        m_queue = clCreateCommandQueue(m_context, m_device.device, CL_QUEUE_PROFILING_ENABLE, &err);
        cl_check(err, "clCreateCommandQueue");

        const std::string build_opts = "-cl-std=CL1.2 -DNONCES_PER_THREAD=" +
            std::to_string(m_nonces_per_thread) + " -DECMULT_MODE=" + std::to_string(m_ecmult_mode);

        std::string safe_name = m_device.name;
        for (char& c : safe_name) {
            if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_')) c = '_';
        }
        uint64_t source_hash = 0;
        for (unsigned char c : m_source) source_hash = source_hash * 131 + c;
        for (unsigned char c : build_opts) source_hash = source_hash * 131 + c;

        const std::string cache_dir = "kernel_cache";
        const std::string cache_file = cache_dir + "/btcw_mine_" + safe_name + "_npt" +
            std::to_string(m_nonces_per_thread) + "_m" + std::to_string(m_ecmult_mode) + ".bin";

        bool loaded = false;
        {
            std::ifstream cf(cache_file, std::ios::binary);
            if (cf.good()) {
                uint64_t stored_hash = 0;
                cf.read(reinterpret_cast<char*>(&stored_hash), sizeof(stored_hash));
                if (cf.good() && stored_hash == source_hash) {
                    std::string binary((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                    if (!binary.empty()) {
                        const unsigned char* ptr = reinterpret_cast<const unsigned char*>(binary.data());
                        const size_t len = binary.size();
                        cl_int binary_status = CL_SUCCESS;
                        m_program = clCreateProgramWithBinary(m_context, 1, &m_device.device,
                                                              &len, &ptr, &binary_status, &err);
                        if (err == CL_SUCCESS && binary_status == CL_SUCCESS &&
                            clBuildProgram(m_program, 1, &m_device.device, build_opts.c_str(), nullptr, nullptr) == CL_SUCCESS) {
                            loaded = true;
                            log_line("GPU%u loaded cached kernel binary.\n", m_device.global_index);
                        } else {
                            if (m_program) clReleaseProgram(m_program);
                            m_program = nullptr;
                        }
                    }
                }
            }
        }

        if (!loaded) {
            const char* src = m_source.c_str();
            const size_t len = m_source.size();
            m_program = clCreateProgramWithSource(m_context, 1, &src, &len, &err);
            cl_check(err, "clCreateProgramWithSource");
            log_line("GPU%u compiling OpenCL kernel...\n", m_device.global_index);
            err = clBuildProgram(m_program, 1, &m_device.device, build_opts.c_str(), nullptr, nullptr);
            if (err != CL_SUCCESS) {
                size_t log_size = 0;
                clGetProgramBuildInfo(m_program, m_device.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
                std::vector<char> log(log_size + 1, 0);
                clGetProgramBuildInfo(m_program, m_device.device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
                throw std::runtime_error(std::string("OpenCL build failed on GPU") +
                                         std::to_string(m_device.global_index) + ":\n" + log.data());
            }
            log_line("GPU%u OpenCL kernel compiled.\n", m_device.global_index);

            size_t binary_size = 0;
            clGetProgramInfo(m_program, CL_PROGRAM_BINARY_SIZES, sizeof(binary_size), &binary_size, nullptr);
            if (binary_size > 0) {
                std::vector<unsigned char> binary(binary_size);
                unsigned char* ptr = binary.data();
                clGetProgramInfo(m_program, CL_PROGRAM_BINARIES, sizeof(ptr), &ptr, nullptr);
                mkdir(cache_dir.c_str(), 0755);
                std::ofstream cf(cache_file, std::ios::binary | std::ios::trunc);
                if (cf.good()) {
                    cf.write(reinterpret_cast<const char*>(&source_hash), sizeof(source_hash));
                    cf.write(reinterpret_cast<const char*>(binary.data()), binary.size());
                }
            }
        }

        m_kernel = clCreateKernel(m_program, "btcw_mine", &err);
        cl_check(err, "clCreateKernel(btcw_mine)");
        cl_kernel precomp = clCreateKernel(m_program, "precompute_ecmult_gen_table", &err);
        cl_check(err, "clCreateKernel(precompute_ecmult_gen_table)");

        size_t kernel_max_wg = 0;
        size_t preferred = 0;
        cl_ulong local_mem = 0;
        cl_check(clGetKernelWorkGroupInfo(m_kernel, m_device.device, CL_KERNEL_WORK_GROUP_SIZE,
                                          sizeof(kernel_max_wg), &kernel_max_wg, nullptr), "CL_KERNEL_WORK_GROUP_SIZE");
        cl_check(clGetKernelWorkGroupInfo(m_kernel, m_device.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                                          sizeof(preferred), &preferred, nullptr), "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
        cl_check(clGetKernelWorkGroupInfo(m_kernel, m_device.device, CL_KERNEL_PRIVATE_MEM_SIZE,
                                          sizeof(m_private_mem), &m_private_mem, nullptr), "CL_KERNEL_PRIVATE_MEM_SIZE");
        cl_check(clGetKernelWorkGroupInfo(m_kernel, m_device.device, CL_KERNEL_LOCAL_MEM_SIZE,
                                          sizeof(local_mem), &local_mem, nullptr), "CL_KERNEL_LOCAL_MEM_SIZE");

        m_kernel_max_wg = kernel_max_wg;
        m_preferred_wg_multiple = preferred;
        const size_t allowed_max = std::min(m_device.max_wg_size, kernel_max_wg);
        if (m_ecmult_mode == 9 && m_requested_local != 0 && m_requested_local != 256) {
            throw std::runtime_error("Turing comb8 mode 9 requires Local=256");
        }
        if (m_requested_local > 0) {
            m_local_size = m_requested_local;
            if (m_local_size > allowed_max) {
                std::ostringstream ss;
                ss << "Requested local size " << m_local_size
                   << " exceeds device/kernel maximum " << allowed_max;
                throw std::runtime_error(ss.str());
            }
        } else if (m_ecmult_mode == 9) {
            m_local_size = 256;
            if (m_local_size > allowed_max) {
                std::ostringstream ss;
                ss << "Turing comb8 mode 9 requires Local=256, but kernel maximum is " << allowed_max;
                throw std::runtime_error(ss.str());
            }
        } else {
            m_local_size = std::min<size_t>(64, allowed_max);
            if (preferred > 0 && m_local_size >= preferred) m_local_size = (m_local_size / preferred) * preferred;
            if (m_local_size == 0) m_local_size = 1;
        }

        if (m_requested_global > 0) {
            m_global_size = m_requested_global;
        } else {
            m_global_size = static_cast<size_t>(m_device.compute_units) * m_local_size * 32;
            m_global_size = std::max<size_t>(65536, std::min<size_t>(4194304, m_global_size));
        }
        if (m_global_size % m_local_size != 0) {
            m_global_size = ((m_global_size / m_local_size) + 1) * m_local_size;
        }

        const size_t entries = (m_ecmult_mode == 8 || m_ecmult_mode == 9) ? 256u :
                               ((m_ecmult_mode == 4) ? (64u * 16u) : (128u * 4u));
        const size_t table_bytes = entries * 8u * sizeof(cl_ulong);
        m_ecmult_table = clCreateBuffer(m_context, CL_MEM_READ_WRITE, table_bytes, nullptr, &err);
        cl_check(err, "clCreateBuffer(ecmult_table)");
        m_key_data = clCreateBuffer(m_context, CL_MEM_READ_ONLY, btcw_gpu::KEY_SIZE_BYTES, nullptr, &err);
        cl_check(err, "clCreateBuffer(key_data)");
        m_hash_no_sig = clCreateBuffer(m_context, CL_MEM_READ_ONLY, btcw_gpu::HASH_NO_SIG_SIZE_BYTES, nullptr, &err);
        cl_check(err, "clCreateBuffer(hash_no_sig)");
        m_result_nonce = clCreateBuffer(m_context, CL_MEM_READ_WRITE, sizeof(cl_ulong), nullptr, &err);
        cl_check(err, "clCreateBuffer(result_nonce)");
        m_result_found = clCreateBuffer(m_context, CL_MEM_READ_WRITE, sizeof(cl_uint), nullptr, &err);
        cl_check(err, "clCreateBuffer(result_found)");

        cl_check(clSetKernelArg(precomp, 0, sizeof(cl_mem), &m_ecmult_table), "clSetKernelArg(precomp)");
        size_t one = 1;
        cl_check(clEnqueueNDRangeKernel(m_queue, precomp, 1, nullptr, &one, &one, 0, nullptr, nullptr),
                 "clEnqueueNDRangeKernel(precomp)");
        cl_check(clFinish(m_queue), "clFinish(precomp)");
        clReleaseKernel(precomp);

        log_line("GPU%u ready: %s | Global=%zu Local=%zu NPT=%d mode=%s private=%llu B "
                 "table=%zuKB KernelMaxWG=%zu PreferredWG=%zu\n",
                 m_device.global_index, m_device.name.c_str(), m_global_size, m_local_size,
                 m_nonces_per_thread, mode_name(),
                 static_cast<unsigned long long>(m_private_mem), table_bytes / 1024,
                 m_kernel_max_wg, m_preferred_wg_multiple);
        m_stats.ready.store(true);
    }

    void start() { m_thread = std::thread(&GpuWorker::run, this); }
    void join() { if (m_thread.joinable()) m_thread.join(); }

private:
    const char* mode_name() const {
        return m_ecmult_mode == 9 ? "comb8-turing" : (m_ecmult_mode == 8 ? "comb8" : (m_ecmult_mode == 4 ? "fixed4" : "fixed2"));
    }

    void upload_job(const uint8_t* data, uint64_t sequence) {
        cl_check(clEnqueueWriteBuffer(m_queue, m_key_data, CL_FALSE, 0, btcw_gpu::KEY_SIZE_BYTES,
                                      data, 0, nullptr, nullptr), "clEnqueueWriteBuffer(key)");
        cl_check(clEnqueueWriteBuffer(m_queue, m_hash_no_sig, CL_FALSE, 0, btcw_gpu::HASH_NO_SIG_SIZE_BYTES,
                                      data + btcw_gpu::KEY_SIZE_BYTES + btcw_gpu::CTX_SIZE_BYTES,
                                      0, nullptr, nullptr), "clEnqueueWriteBuffer(hash)");
        cl_check(clFinish(m_queue), "clFinish(upload_job)");
        m_job_sequence = sequence;
        m_nonce_base = 0;
        const uint64_t id = diagnostic_job_id(data + btcw_gpu::KEY_SIZE_BYTES + btcw_gpu::CTX_SIZE_BYTES,
                                              btcw_gpu::HASH_NO_SIG_SIZE_BYTES);
        m_stats.job_sequence.store(sequence);
        m_stats.job_id.store(id);
        m_stats.job_updates.fetch_add(1);
        m_stats.active.store(true);
        log_line("GPU%u new job seq=%llu id=%08llx\n", m_device.global_index,
                 static_cast<unsigned long long>(sequence),
                 static_cast<unsigned long long>(id & 0xffffffffULL));
    }

    void run() {
        try {
            uint8_t snapshot[btcw_gpu::TOTAL_BYTES_SEND]{};
            auto rate_start = std::chrono::steady_clock::now();
            uint64_t interval_nonces = 0;
            uint64_t interval_gpu_ns = 0;
            uint64_t interval_launches = 0;

            while (g_running.load(std::memory_order_acquire)) {
                uint64_t stable_sequence = 0;
                if (btcw_gpu::read_job_snapshot(m_shared, snapshot, stable_sequence)) {
                    const uint8_t* hash = snapshot + btcw_gpu::KEY_SIZE_BYTES + btcw_gpu::CTX_SIZE_BYTES;
                    if (stable_sequence != m_job_sequence) {
                        if (all_zero(hash, btcw_gpu::HASH_NO_SIG_SIZE_BYTES)) {
                            m_job_sequence = stable_sequence;
                            m_stats.job_sequence.store(stable_sequence);
                            m_stats.active.store(false);
                            m_stats.gpu_mh.store(0.0);
                            m_stats.wall_mh.store(0.0);
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                            continue;
                        }
                        upload_job(snapshot, stable_sequence);
                        rate_start = std::chrono::steady_clock::now();
                        interval_nonces = interval_gpu_ns = interval_launches = 0;
                    }
                }

                if (!m_stats.active.load() || m_job_sequence == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    continue;
                }

                const cl_uint zero = 0;
                cl_check(clEnqueueWriteBuffer(m_queue, m_result_found, CL_FALSE, 0, sizeof(zero),
                                              &zero, 0, nullptr, nullptr), "reset result_found");
                const cl_uint gpu_id = m_device.global_index;
                cl_check(clSetKernelArg(m_kernel, 0, sizeof(cl_mem), &m_key_data), "arg0");
                cl_check(clSetKernelArg(m_kernel, 1, sizeof(cl_mem), &m_hash_no_sig), "arg1");
                cl_check(clSetKernelArg(m_kernel, 2, sizeof(cl_mem), &m_result_nonce), "arg2");
                cl_check(clSetKernelArg(m_kernel, 3, sizeof(cl_mem), &m_result_found), "arg3");
                cl_check(clSetKernelArg(m_kernel, 4, sizeof(cl_ulong), &m_nonce_base), "arg4");
                cl_check(clSetKernelArg(m_kernel, 5, sizeof(cl_uint), &gpu_id), "arg5");
                cl_check(clSetKernelArg(m_kernel, 6, sizeof(cl_mem), &m_ecmult_table), "arg6");

                cl_event event = nullptr;
                cl_check(clEnqueueNDRangeKernel(m_queue, m_kernel, 1, nullptr, &m_global_size,
                                                &m_local_size, 0, nullptr, &event), "mine kernel");
                cl_uint found = 0;
                cl_check(clEnqueueReadBuffer(m_queue, m_result_found, CL_TRUE, 0, sizeof(found),
                                             &found, 0, nullptr, nullptr), "read result_found");

                cl_ulong start_ns = 0, end_ns = 0;
                if (clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start_ns), &start_ns, nullptr) == CL_SUCCESS &&
                    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end_ns), &end_ns, nullptr) == CL_SUCCESS &&
                    end_ns > start_ns) {
                    interval_gpu_ns += static_cast<uint64_t>(end_ns - start_ns);
                    interval_launches++;
                }
                clReleaseEvent(event);

                const uint64_t batch = m_global_size * static_cast<uint64_t>(m_nonces_per_thread);
                interval_nonces += batch;
                m_nonce_base = (m_nonce_base + batch) & 0x00FFFFFFFFFFFFFFULL;

                if (found) {
                    cl_ulong nonce = 0;
                    cl_check(clEnqueueReadBuffer(m_queue, m_result_nonce, CL_TRUE, 0, sizeof(nonce),
                                                 &nonce, 0, nullptr, nullptr), "read result_nonce");
                    m_counters.generated.fetch_add(1);
                    m_stats.candidates.fetch_add(1);

                    const uint64_t current_shared_sequence = btcw_gpu::load_u64(&m_shared->job_sequence);
                    if (current_shared_sequence == m_job_sequence && !(current_shared_sequence & 1u)) {
                        PendingCandidate candidate{static_cast<uint64_t>(nonce), m_job_sequence, m_device.global_index};
                        if (!m_broker.push(candidate)) break;
                    } else {
                        m_counters.stale_before_submit.fetch_add(1);
                        m_stats.stale.fetch_add(1);
                    }
                }

                const auto now = std::chrono::steady_clock::now();
                const double wall_seconds = std::chrono::duration<double>(now - rate_start).count();
                if (wall_seconds >= 2.0) {
                    const double gpu_seconds = static_cast<double>(interval_gpu_ns) * 1.0e-9;
                    m_stats.gpu_mh.store(gpu_seconds > 0.0 ? interval_nonces / gpu_seconds / 1.0e6 : 0.0);
                    m_stats.wall_mh.store(interval_nonces / wall_seconds / 1.0e6);
                    m_stats.kernel_ms.store(interval_launches > 0 ?
                        static_cast<double>(interval_gpu_ns) / 1.0e6 / interval_launches : 0.0);
                    rate_start = now;
                    interval_nonces = interval_gpu_ns = interval_launches = 0;
                }
            }
        } catch (const std::exception& e) {
            log_line("GPU%u worker stopped with error: %s\n", m_device.global_index, e.what());
            g_running.store(false);
            m_broker.wake_all();
        }
        m_stats.active.store(false);
    }

    void cleanup() {
        if (m_result_found) clReleaseMemObject(m_result_found);
        if (m_result_nonce) clReleaseMemObject(m_result_nonce);
        if (m_hash_no_sig) clReleaseMemObject(m_hash_no_sig);
        if (m_key_data) clReleaseMemObject(m_key_data);
        if (m_ecmult_table) clReleaseMemObject(m_ecmult_table);
        if (m_kernel) clReleaseKernel(m_kernel);
        if (m_program) clReleaseProgram(m_program);
        if (m_queue) clReleaseCommandQueue(m_queue);
        if (m_context) clReleaseContext(m_context);
        m_result_found = nullptr;
        m_result_nonce = nullptr;
        m_hash_no_sig = nullptr;
        m_key_data = nullptr;
        m_ecmult_table = nullptr;
        m_kernel = nullptr;
        m_program = nullptr;
        m_queue = nullptr;
        m_context = nullptr;
    }

    DeviceEntry m_device;
    size_t m_requested_global{};
    size_t m_requested_local{};
    int m_nonces_per_thread{};
    int m_ecmult_mode{};
    std::string m_source;
    CandidateBroker& m_broker;
    GlobalCounters& m_counters;
    volatile btcw_gpu::SharedDataV2* m_shared{};
    WorkerStats m_stats;
    std::thread m_thread;

    cl_context m_context{};
    cl_command_queue m_queue{};
    cl_program m_program{};
    cl_kernel m_kernel{};
    cl_mem m_ecmult_table{};
    cl_mem m_key_data{};
    cl_mem m_hash_no_sig{};
    cl_mem m_result_nonce{};
    cl_mem m_result_found{};
    cl_ulong m_private_mem{};
    size_t m_kernel_max_wg{};
    size_t m_preferred_wg_multiple{};
    size_t m_global_size{};
    size_t m_local_size{};
    cl_ulong m_nonce_base{};
    uint64_t m_job_sequence{};
};

static std::vector<DeviceEntry> enumerate_devices() {
    cl_uint platform_count = 0;
    cl_check(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs(count)");
    if (platform_count == 0) throw std::runtime_error("No OpenCL platforms found");
    std::vector<cl_platform_id> platforms(platform_count);
    cl_check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");

    std::vector<DeviceEntry> devices;
    {
        std::lock_guard<std::mutex> lock(g_print_mutex);
        print_timestamp_unlocked();
        std::printf("BTCW.SPACE OpenCL GPU Miner v26.5.6-stage5a-autotune\n");
        print_timestamp_unlocked();
        std::printf("Found %u OpenCL platform(s):\n", platform_count);
        for (cl_uint pi = 0; pi < platform_count; ++pi) {
            char platform_name[256]{};
            clGetPlatformInfo(platforms[pi], CL_PLATFORM_NAME, sizeof(platform_name), platform_name, nullptr);
            std::printf("  Platform %u: %s\n", pi, platform_name);
            cl_uint device_count = 0;
            const cl_int count_err = clGetDeviceIDs(platforms[pi], CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count);
            if (count_err == CL_DEVICE_NOT_FOUND || device_count == 0) continue;
            cl_check(count_err, "clGetDeviceIDs(count)");
            std::vector<cl_device_id> ids(device_count);
            cl_check(clGetDeviceIDs(platforms[pi], CL_DEVICE_TYPE_GPU, device_count, ids.data(), nullptr),
                     "clGetDeviceIDs");
            for (cl_device_id id : ids) {
                DeviceEntry e;
                e.platform = platforms[pi];
                e.device = id;
                char name[256]{}, vendor[256]{};
                clGetDeviceInfo(id, CL_DEVICE_NAME, sizeof(name), name, nullptr);
                clGetDeviceInfo(id, CL_DEVICE_VENDOR, sizeof(vendor), vendor, nullptr);
                clGetDeviceInfo(id, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(e.compute_units), &e.compute_units, nullptr);
                clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(e.global_mem), &e.global_mem, nullptr);
                clGetDeviceInfo(id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(e.max_wg_size), &e.max_wg_size, nullptr);
                e.name = name;
                e.vendor = vendor;
                e.global_index = static_cast<unsigned>(devices.size() + 1);
                std::printf("    GPU%u: %s (%s) CUs=%u Mem=%lluMB MaxWG=%zu\n",
                            e.global_index, e.name.c_str(), e.vendor.c_str(), e.compute_units,
                            static_cast<unsigned long long>(e.global_mem / (1024 * 1024)), e.max_wg_size);
                devices.push_back(e);
            }
        }
        std::fflush(stdout);
    }
    if (devices.empty()) throw std::runtime_error("No OpenCL GPU devices found");
    return devices;
}

static std::vector<unsigned> parse_gpu_selection(const std::string& text, unsigned count) {
    if (text == "all" || text == "ALL" || text == "0") {
        std::vector<unsigned> all;
        for (unsigned i = 1; i <= count; ++i) all.push_back(i);
        return all;
    }

    std::set<unsigned> selected;
    std::stringstream ss(text);
    std::string token;
    while (std::getline(ss, token, ',')) {
        const auto dash = token.find('-');
        if (dash == std::string::npos) {
            const int id = std::stoi(token);
            if (id < 1 || static_cast<unsigned>(id) > count) throw std::runtime_error("GPU selection out of range: " + token);
            selected.insert(static_cast<unsigned>(id));
        } else {
            const int first = std::stoi(token.substr(0, dash));
            const int last = std::stoi(token.substr(dash + 1));
            if (first < 1 || last < first || static_cast<unsigned>(last) > count) {
                throw std::runtime_error("Invalid GPU range: " + token);
            }
            for (int id = first; id <= last; ++id) selected.insert(static_cast<unsigned>(id));
        }
    }
    if (selected.empty()) throw std::runtime_error("No GPUs selected");
    return std::vector<unsigned>(selected.begin(), selected.end());
}

static volatile btcw_gpu::SharedDataV2* map_shared_memory(int& fd_out) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    int fd = -1;
    while (g_running.load() && std::chrono::steady_clock::now() < deadline) {
        fd = shm_open(btcw_gpu::SHM_NAME, O_RDWR, 0666);
        if (fd >= 0) break;
        log_line("Waiting for BTCW node shared memory v2...\n");
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    if (fd < 0) throw std::runtime_error("Cannot open /shared_mem. Start the Stage 4B node with -emergencymining=1");

    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw std::runtime_error("fstat(/shared_mem) failed");
    }
    if (st.st_size < static_cast<off_t>(sizeof(btcw_gpu::SharedDataV2))) {
        close(fd);
        throw std::runtime_error("Old shared-memory ABI detected. Install/restart the Stage 4B node (shm v2)");
    }

    void* mapped = mmap(nullptr, sizeof(btcw_gpu::SharedDataV2), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap(/shared_mem) failed");
    }
    auto* shared = static_cast<volatile btcw_gpu::SharedDataV2*>(mapped);
    const auto header_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (g_running.load() && !btcw_gpu::valid_header(shared) &&
           std::chrono::steady_clock::now() < header_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!btcw_gpu::valid_header(shared)) {
        munmap(mapped, sizeof(btcw_gpu::SharedDataV2));
        close(fd);
        throw std::runtime_error("Shared-memory header/version mismatch. Required BTCW GPU shm v2");
    }
    fd_out = fd;
    return shared;
}

struct TuneProfile {
    size_t global_size{};
    size_t local_size{};
    int nonces_per_thread{4};
    int ecmult_mode{8};
    double mh_s{};
};

static std::string profile_key(const DeviceEntry& device) {
    std::ostringstream ss;
    ss << device.vendor << "|" << device.name << "|" << device.compute_units << "|"
       << static_cast<unsigned long long>(device.global_mem);
    std::string key = ss.str();
    std::replace(key.begin(), key.end(), '\n', ' ');
    std::replace(key.begin(), key.end(), '\r', ' ');
    return key;
}

static std::map<std::string, TuneProfile> load_tune_profiles(const std::string& path) {
    std::map<std::string, TuneProfile> profiles;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t split = line.find('\t');
        if (split == std::string::npos) continue;
        std::istringstream values(line.substr(split + 1));
        TuneProfile p;
        if (values >> p.global_size >> p.local_size >> p.nonces_per_thread >> p.ecmult_mode >> p.mh_s) {
            profiles[line.substr(0, split)] = p;
        }
    }
    return profiles;
}

static void save_tune_profiles(const std::string& path,
                               const std::map<std::string, TuneProfile>& profiles) {
    const std::string temporary = path + ".tmp";
    std::ofstream out(temporary, std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot write autotune profile: " + temporary);
    out << "# BTCW OpenCL autotune profiles v1\n";
    out << "# device<TAB>global local nonces_per_thread ecmult_mode MH/s\n";
    out << std::setprecision(10);
    for (const auto& item : profiles) {
        out << item.first << '\t' << item.second.global_size << ' ' << item.second.local_size << ' '
            << item.second.nonces_per_thread << ' ' << item.second.ecmult_mode << ' '
            << item.second.mh_s << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("Cannot finish autotune profile: " + temporary);
    if (std::rename(temporary.c_str(), path.c_str()) != 0) {
        std::remove(path.c_str());
        if (std::rename(temporary.c_str(), path.c_str()) != 0) {
            throw std::runtime_error("Cannot replace autotune profile: " + path);
        }
    }
}

static TuneProfile autotune_device(const DeviceEntry& device,
                                   const std::string& combined_source) {
    const size_t global_candidates[] = {524288, 1048576, 2097152};
    const size_t local_candidates[] = {32, 64, 128, 256};
    const int npt_candidates[] = {1, 2, 4};
    const int mode_candidates[] = {8, 9};
    CandidateBroker broker;
    GlobalCounters counters;
    TuneProfile best;
    log_line("AUTOTUNE GPU%u %s: short benchmark started.\n",
             device.global_index, device.name.c_str());

    for (int mode : mode_candidates) {
        for (int npt : npt_candidates) {
            for (size_t local : local_candidates) {
                if (mode == 9 && local != 256) continue;
                for (size_t global : global_candidates) {
                    try {
                        GpuWorker probe(device, global, local, npt, mode, combined_source,
                                        broker, counters, nullptr);
                        probe.initialize();
                        const double score = probe.benchmark();
                        log_line("AUTOTUNE GPU%u Global=%zu Local=%zu NPT=%d mode=%d => %.3f MH/s\n",
                                 device.global_index, global, local, npt, mode, score);
                        if (std::isfinite(score) && score > best.mh_s) {
                            best = TuneProfile{global, local, npt, mode, score};
                        }
                    } catch (const std::exception& e) {
                        log_line("AUTOTUNE GPU%u skip Global=%zu Local=%zu NPT=%d mode=%d: %s\n",
                                 device.global_index, global, local, npt, mode, e.what());
                    }
                }
            }
        }
    }
    if (best.mh_s <= 0.0) throw std::runtime_error("Autotune found no working OpenCL configuration");
    log_line("AUTOTUNE GPU%u BEST Global=%zu Local=%zu NPT=%d mode=%d => %.3f MH/s\n",
             device.global_index, best.global_size, best.local_size,
             best.nonces_per_thread, best.ecmult_mode, best.mh_s);
    return best;
}

int main(int argc, char** argv) {
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    try {
        const std::string selection_text = argc >= 2 ? argv[1] : "1";
        bool retune = false;
        bool tune_only = false;
        std::vector<std::string> numeric_args;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--retune") retune = true;
            else if (arg == "--tune-only") tune_only = true;
            else if (!arg.empty() && arg[0] == '-') throw std::runtime_error("Unknown option: " + arg);
            else numeric_args.push_back(arg);
        }
        const bool manual = !numeric_args.empty();
        if (manual && numeric_args.size() != 4) {
            throw std::runtime_error("Manual mode requires: Global Local NONCES_PER_THREAD ECMULT_MODE");
        }
        if (manual && (retune || tune_only)) {
            throw std::runtime_error("Manual parameters cannot be combined with --retune or --tune-only");
        }
        const size_t manual_global = manual ? static_cast<size_t>(std::stoull(numeric_args[0])) : 0;
        const size_t manual_local = manual ? static_cast<size_t>(std::stoull(numeric_args[1])) : 0;
        const int manual_npt = manual ? std::stoi(numeric_args[2]) : 4;
        const int manual_mode = manual ? std::stoi(numeric_args[3]) : 8;
        if (manual_npt != 1 && manual_npt != 2 && manual_npt != 4) {
            throw std::runtime_error("nonces_per_thread must be 1, 2, or 4");
        }
        if (manual_mode != 2 && manual_mode != 4 && manual_mode != 8 && manual_mode != 9) {
            throw std::runtime_error("ecmult_mode must be 2, 4, 8, or 9");
        }

        const auto devices = enumerate_devices();
        const auto selection = parse_gpu_selection(selection_text, static_cast<unsigned>(devices.size()));
        for (unsigned id : selection) {
            if (id > 255) throw std::runtime_error("GPU IDs above 255 cannot be encoded in nonce");
        }

        const std::string combined_source =
            read_file_to_string("kernels/secp256k1_field.cl") + "\n" +
            read_file_to_string("kernels/secp256k1_point.cl") + "\n" +
            read_file_to_string("kernels/mining_kernel.cl");

        const std::string profile_path = "autotune_profiles.conf";
        auto profiles = load_tune_profiles(profile_path);
        std::map<std::string, TuneProfile> selected_profiles;
        for (unsigned id : selection) {
            const DeviceEntry& device = devices[id - 1];
            const std::string key = profile_key(device);
            if (manual) {
                selected_profiles[key] = TuneProfile{manual_global, manual_local,
                                                     manual_npt, manual_mode, 0.0};
                continue;
            }
            auto existing = profiles.find(key);
            if (!retune && existing != profiles.end()) {
                selected_profiles[key] = existing->second;
                log_line("AUTOTUNE GPU%u loaded profile: Global=%zu Local=%zu NPT=%d mode=%d (%.3f MH/s)\n",
                         id, existing->second.global_size, existing->second.local_size,
                         existing->second.nonces_per_thread, existing->second.ecmult_mode,
                         existing->second.mh_s);
                continue;
            }
            auto already_tuned = selected_profiles.find(key);
            if (already_tuned != selected_profiles.end()) {
                log_line("AUTOTUNE GPU%u reuses identical-GPU profile from this run.\n", id);
                continue;
            }
            TuneProfile tuned = autotune_device(device, combined_source);
            profiles[key] = tuned;
            selected_profiles[key] = tuned;
            save_tune_profiles(profile_path, profiles);
        }
        if (tune_only) {
            log_line("Autotune profiles saved to %s. Mining was not started (--tune-only).\n",
                     profile_path.c_str());
            return 0;
        }

        int shm_fd = -1;
        volatile btcw_gpu::SharedDataV2* shared = map_shared_memory(shm_fd);
        log_line("Shared memory v2 mapped: size=%u queue=%u\n",
                 shared->struct_size, shared->queue_size);

        const uint64_t base_seen = btcw_gpu::load_u64(&shared->node_candidates_seen);
        const uint64_t base_stale = btcw_gpu::load_u64(&shared->node_candidates_stale);
        const uint64_t base_rejected = btcw_gpu::load_u64(&shared->node_candidates_rejected);
        const uint64_t base_blocks = btcw_gpu::load_u64(&shared->node_blocks_found);

        CandidateBroker broker;
        GlobalCounters counters;
        std::vector<std::unique_ptr<GpuWorker>> workers;
        workers.reserve(selection.size());

        log_line("Selected GPUs: %s | parameter source: %s\n",
                 selection_text.c_str(), manual ? "manual" : "autotune profile");

        // Initialize sequentially so identical cards safely reuse one compiled binary cache.
        for (unsigned id : selection) {
            const TuneProfile& p = selected_profiles.at(profile_key(devices[id - 1]));
            auto worker = std::make_unique<GpuWorker>(devices[id - 1], p.global_size, p.local_size,
                                                      p.nonces_per_thread, p.ecmult_mode,
                                                      combined_source, broker, counters, shared);
            worker->initialize();
            workers.push_back(std::move(worker));
        }

        std::thread publisher([&] {
            PendingCandidate pending;
            while (g_running.load(std::memory_order_acquire)) {
                if (!broker.pop(pending)) continue;
                while (g_running.load()) {
                    const uint64_t current_job = btcw_gpu::load_u64(&shared->job_sequence);
                    if (current_job != pending.job_sequence || (current_job & 1u)) {
                        counters.stale_before_submit.fetch_add(1);
                        break;
                    }
                    btcw_gpu::CandidateSlot slot{pending.nonce, pending.job_sequence, pending.gpu_id, 0};
                    if (btcw_gpu::try_push_candidate(shared, slot)) {
                        counters.submitted.fetch_add(1);
                        break;
                    }
                    counters.queue_full_waits.fetch_add(1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }
        });

        for (auto& worker : workers) worker->start();
        const auto session_start = std::chrono::steady_clock::now();

        while (g_running.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            if (!g_running.load()) break;

            double total_gpu = 0.0;
            double total_wall = 0.0;
            {
                std::lock_guard<std::mutex> lock(g_print_mutex);
                for (const auto& worker : workers) {
                    auto& st = worker->stats();
                    const double gpu = st.gpu_mh.load();
                    const double wall = st.wall_mh.load();
                    total_gpu += gpu;
                    total_wall += wall;
                    print_timestamp_unlocked();
                    std::printf("GPU%u | GPU %.3f MH/s | Wall %.3f MH/s | Kernel %.2f ms | "
                                "Job %08llx/%llu | Candidates %llu | Stale %llu\n",
                                worker->device().global_index, gpu, wall, st.kernel_ms.load(),
                                static_cast<unsigned long long>(st.job_id.load() & 0xffffffffULL),
                                static_cast<unsigned long long>(st.job_updates.load()),
                                static_cast<unsigned long long>(st.candidates.load()),
                                static_cast<unsigned long long>(st.stale.load()));
                }

                const uint64_t write_index = btcw_gpu::load_u64(&shared->candidate_write_index);
                const uint64_t read_index = btcw_gpu::load_u64(&shared->candidate_read_index);
                const auto uptime = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - session_start).count();
                const int h = static_cast<int>(uptime / 3600);
                const int m = static_cast<int>((uptime % 3600) / 60);
                const int s = static_cast<int>(uptime % 60);
                print_timestamp_unlocked();
                std::printf("TOTAL | GPU %.3f MH/s | Wall %.3f MH/s | Generated %llu | Submitted %llu | "
                            "NodeSeen %llu | NodeRejected %llu | NodeStale %llu | Blocks %llu | "
                            "Pending %zu | SHM %llu/%u | FullWaits %llu | Up %02d:%02d:%02d\n",
                            total_gpu, total_wall,
                            static_cast<unsigned long long>(counters.generated.load()),
                            static_cast<unsigned long long>(counters.submitted.load()),
                            static_cast<unsigned long long>(btcw_gpu::load_u64(&shared->node_candidates_seen) - base_seen),
                            static_cast<unsigned long long>(btcw_gpu::load_u64(&shared->node_candidates_rejected) - base_rejected),
                            static_cast<unsigned long long>(btcw_gpu::load_u64(&shared->node_candidates_stale) - base_stale),
                            static_cast<unsigned long long>(btcw_gpu::load_u64(&shared->node_blocks_found) - base_blocks),
                            broker.size(),
                            static_cast<unsigned long long>(write_index - read_index),
                            btcw_gpu::CANDIDATE_QUEUE_SIZE,
                            static_cast<unsigned long long>(counters.queue_full_waits.load()),
                            h, m, s);
                print_timestamp_unlocked();
                std::printf("FLOW  | LocalStale %llu | Generated-Submitted %llu | Submitted-NodeSeen %lld\n",
                            static_cast<unsigned long long>(counters.stale_before_submit.load()),
                            static_cast<unsigned long long>(counters.generated.load() - counters.submitted.load()),
                            static_cast<long long>(counters.submitted.load()) -
                                static_cast<long long>(btcw_gpu::load_u64(&shared->node_candidates_seen) - base_seen));
                std::fflush(stdout);
            }
        }

        broker.wake_all();
        for (auto& worker : workers) worker->join();
        if (publisher.joinable()) publisher.join();

        munmap(const_cast<btcw_gpu::SharedDataV2*>(shared), sizeof(btcw_gpu::SharedDataV2));
        close(shm_fd);
        log_line("Goodbye.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Fatal: %s\n", e.what());
        return 1;
    }
}
