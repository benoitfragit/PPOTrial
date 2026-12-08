/**
 * @file PPOKit/src/runtime/step_pool.cpp
 * @brief Threads that share the environments of a collection step.
 */
#include "ppokit/runtime/step_pool.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace ppokit::runtime {

namespace {

/**
 * @brief How long a thread watches for its next work before it sleeps.
 * @details Longer than what the caller does between two Runs of a collection (the learner's
 * decisions and records), so the threads stay awake from one step to the next; short enough
 * to cost nothing during an update, when no Run comes for a long time.
 */
constexpr std::chrono::microseconds ActiveWait{200};
/** @brief Looks between two readings of the clock. */
constexpr int LooksPerClockReading = 32;

/** @brief Tells the processor that the thread is waiting in a loop. */
inline void Relax() noexcept
{
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

/**
 * @brief Watches `ready` for at most ActiveWait, without sleeping.
 * @return Whether it became true.
 */
template<typename Ready>
bool WatchFor(Ready const& ready) noexcept
{
    auto const deadline = std::chrono::steady_clock::now() + ActiveWait;
    for (;;)
    {
        for (int look = 0; look < LooksPerClockReading; ++look)
        {
            if (ready())
            {
                return true;
            }
            Relax();
        }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            return ready();
        }
    }
}

} // namespace

std::size_t CollectionThreads(std::size_t requested, std::size_t environments) noexcept
{
    // hardware_concurrency may be 0 (unknown): one thread is then the safe choice.
    std::size_t const hardware = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    std::size_t const wanted = requested == 0 ? hardware : requested;
    return std::max<std::size_t>(1, std::min(wanted, environments));
}

StepPool::StepPool(std::size_t items, std::size_t threads)
    : items_(items), threads_(std::min(threads, items)), failures_(items),
      // Threads that outnumber the processors would watch for work in place of those that have some.
      watches_(threads_ <= std::thread::hardware_concurrency())
{
    if (items == 0 || threads == 0)
    {
        throw std::invalid_argument("PPOKit step pool: at least one environment and one thread are required");
    }
    // Thread 0 is the caller's: one thread creates none.
    workers_.reserve(threads_ - 1);
    try
    {
        for (std::size_t thread = 1; thread < threads_; ++thread)
        {
            workers_.emplace_back(&StepPool::Work, this, thread);
        }
    }
    catch (...)
    {
        // A thread could not start: stop those that did, as the destructor would.
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            stopping_.store(true, std::memory_order_release);
        }
        start_.notify_all();
        for (std::thread& worker : workers_)
        {
            worker.join();
        }
        throw;
    }
}

StepPool::~StepPool()
{
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        stopping_.store(true, std::memory_order_release);
    }
    start_.notify_all();
    for (std::thread& worker : workers_)
    {
        worker.join();
    }
}

void StepPool::Run(Job job, void* context)
{
    if (workers_.empty())
    {
        for (std::size_t item = 0; item < items_; ++item)
        {
            job(context, item);
        }
        return;
    }
    job_ = job;
    context_ = context;
    pending_.store(workers_.size(), std::memory_order_release);
    {
        // The run number changes under the mutex: a worker that just read it under the mutex
        // and is about to sleep cannot miss the notification that follows.
        std::lock_guard<std::mutex> const lock(mutex_);
        run_.store(run_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }
    start_.notify_all();
    RunShare(0);
    auto const done = [this] { return pending_.load(std::memory_order_acquire) == 0; };
    if (!(watches_ && WatchFor(done)))
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, done);
    }
    RethrowFirstFailure();
}

void StepPool::RunShare(std::size_t thread) noexcept
{
    // job_ and context_ were written before the run number that started this share, and do
    // not change until every share is done.
    for (std::size_t item = thread; item < items_; item += threads_)
    {
        try
        {
            job_(context_, item);
        }
        catch (...)
        {
            failures_[item] = std::current_exception();
        }
    }
}

void StepPool::Work(std::size_t thread)
{
    std::uint64_t seen = 0;
    auto const called = [this, &seen] {
        return stopping_.load(std::memory_order_acquire) || run_.load(std::memory_order_acquire) != seen;
    };
    for (;;)
    {
        if (!(watches_ && WatchFor(called)))
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_.wait(lock, called);
        }
        if (stopping_.load(std::memory_order_acquire))
        {
            return;
        }
        seen = run_.load(std::memory_order_acquire);
        RunShare(thread);
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            // The caller may be about to sleep on done_: notifying under the mutex cannot be missed.
            std::lock_guard<std::mutex> const lock(mutex_);
            done_.notify_one();
        }
    }
}

void StepPool::RethrowFirstFailure()
{
    std::exception_ptr first;
    for (std::exception_ptr& failure : failures_)
    {
        if (failure && !first)
        {
            first = failure;
        }
        failure = nullptr;
    }
    if (first)
    {
        std::rethrow_exception(first);
    }
}

} // namespace ppokit::runtime
