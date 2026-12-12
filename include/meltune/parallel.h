#pragma once

/*
 * meltune - parallelism
 *
 * a small pool of std::jthread workers that stays alive for the whole tuning (no openmp needed).
 * every parallel loop in meltune has the same shape: split a range of positions into one contiguous chunk per thread,
 * let each thread accumulate into its own buffer and combine the buffers afterwards. this keeps
 * the results deterministic for a given thread count and avoids any locking in the hot loops.
 *
 *   meltune::setThreads(8);                     // optional - defaults to all hardware threads
 *   const double sum = meltune::parallelSum(0, n, [&](size_t i) { return f(i); });
 *   meltune::forEachChunk(0, n, [&](size_t thread, size_t first, size_t last) { ... });
 */

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace meltune {

class ThreadPool {
public:
    explicit ThreadPool(size_t threads)
        : m_size(std::max<size_t>(threads, 1))
    {
        /* the calling thread works as thread 0 - so only size - 1 workers are started */
        for (size_t i = 1; i < m_size; i++) {
            m_workers.emplace_back([this, i] { work(i); });
        }
    }

    ~ThreadPool()
    {
        m_stop.store(true, std::memory_order_relaxed);
        m_generation.fetch_add(1, std::memory_order_release);
        m_generation.notify_all();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const
    {
        return m_size;
    }

    /* runs job(thread) on every thread and returns when all of them are done */
    void run(const std::function<void(size_t)>& job)
    {
        if (m_size == 1) {
            job(0);
            return;
        }

        m_job = &job;
        m_pending.store(m_size - 1, std::memory_order_relaxed);
        m_generation.fetch_add(1, std::memory_order_release);
        m_generation.notify_all();

        job(0);

        size_t pending = 0;
        while ((pending = spinUntilChanged<size_t>(m_pending, 0, true)) != 0) {
            m_pending.wait(pending, std::memory_order_acquire);
        }
    }

private:
    /* mini-batches are short, so a sleeping thread would spend a large part of each batch waking up.
     * threads spin for a short while (as openmp does) before they sleep on the atomic */
    template<typename T>
    static T spinUntilChanged(const std::atomic<T>& value, T reference, bool untilEqual)
    {
        for (int i = 0; i < (1 << 16); i++) {
            const T current = value.load(std::memory_order_acquire);
            if ((current == reference) == untilEqual) {
                return current;
            }

            if (i > (1 << 12)) {
                std::this_thread::yield();
            }
        }

        return value.load(std::memory_order_acquire);
    }

    void work(size_t index)
    {
        uint64_t seen = 0;

        while (true) {
            uint64_t generation = spinUntilChanged(m_generation, seen, false);
            while (generation == seen) {
                m_generation.wait(seen, std::memory_order_acquire);
                generation = m_generation.load(std::memory_order_acquire);
            }

            seen = generation;
            if (m_stop.load(std::memory_order_relaxed)) {
                return;
            }

            (*m_job)(index);

            if (m_pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                m_pending.notify_one();
            }
        }
    }

    size_t m_size;
    const std::function<void(size_t)>* m_job {};
    std::atomic<uint64_t> m_generation { 0 };
    std::atomic<size_t> m_pending { 0 };
    std::atomic<bool> m_stop { false };
    std::vector<std::jthread> m_workers; /* last - joined before the members above are destroyed */
};

namespace detail {

inline std::unique_ptr<ThreadPool>& poolStorage()
{
    static std::unique_ptr<ThreadPool> pool;
    return pool;
}

}

/* 0 = all hardware threads */
inline void setThreads(size_t threads)
{
    if (threads == 0) {
        threads = std::max(1u, std::thread::hardware_concurrency());
    }

    auto& pool = detail::poolStorage();
    if (!pool || pool->size() != threads) {
        pool = std::make_unique<ThreadPool>(threads);
    }
}

inline ThreadPool& threadPool()
{
    if (!detail::poolStorage()) {
        setThreads(0);
    }

    return *detail::poolStorage();
}

inline size_t threadCount()
{
    return threadPool().size();
}

/* calls fn(thread, first, last) with one contiguous chunk of [begin, end) per thread */
template<typename Fn>
void forEachChunk(size_t begin, size_t end, Fn&& fn)
{
    auto& pool = threadPool();
    const size_t threads = pool.size();
    const size_t count = end > begin ? end - begin : 0;

    pool.run([&](size_t thread) {
        const size_t first = begin + count * thread / threads;
        const size_t last = begin + count * (thread + 1) / threads;
        if (first < last) {
            fn(thread, first, last);
        }
    });
}

/* sum of fn(i) over [begin, end) - deterministic for a given thread count */
template<typename Fn>
double parallelSum(size_t begin, size_t end, Fn&& fn)
{
    struct alignas(64) Partial {
        double value = 0.0;
    };

    std::vector<Partial> partials(threadCount());
    forEachChunk(begin, end, [&](size_t thread, size_t first, size_t last) {
        double sum = 0.0;
        for (size_t i = first; i < last; i++) {
            sum += fn(i);
        }
        partials[thread].value = sum;
    });

    double total = 0.0;
    for (const auto& p : partials) {
        total += p.value;
    }

    return total;
}

}
