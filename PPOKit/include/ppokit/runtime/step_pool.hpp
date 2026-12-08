/**
 * @file PPOKit/include/ppokit/runtime/step_pool.hpp
 * @brief Runs one job on every environment of a collection step, on a fixed set of threads.
 * @details A training run that collects from several environments steps them together: the
 * same job (reset, step) runs once per environment, each on its own buffers, and the run
 * goes on when all of them are done. The pool only spreads those calls over threads; it
 * changes no result, because a job touches nothing but its environment.
 *
 * @code
 * StepPool pool(environments.size(), threads);
 * pool.Run(&StepEnvironment, &collection);   // StepEnvironment(&collection, index) for each index
 * @endcode
 *
 * - Item `i` runs on thread `i % Threads()`; thread 0 is the caller's. An item is never run
 *   by two threads at once. (Between two Runs the caller may itself call an environment
 *   that a worker steps: never at the same time, since Run returns only when all are done.)
 * - With one thread no thread is created: Run is a plain loop on the caller's thread.
 * - A thread that has finished watches for the next Run for a short time before it sleeps
 *   (and so does the caller for the end of a Run): the steps of a collection follow each
 *   other closely, and waking a sleeping thread costs more than many environments' steps.
 *   Threads that outnumber the processors sleep at once.
 * - Run returns once every item is done, even when one failed. It then throws the failure of
 *   the lowest failing item, so the error a run reports does not depend on timing.
 * - Nothing is allocated by Run on success. The destructor stops and joins the threads.
 */
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ppokit::runtime {

/** @brief Threads of a collection: `requested`, or as many as useful when it is 0 ("auto"). */
std::size_t CollectionThreads(std::size_t requested, std::size_t environments) noexcept;

class StepPool final
{
public:
    /** @brief A job: `context` is the caller's, `item` the environment to work on. */
    using Job = void (*)(void* context, std::size_t item);

    /**
     * @param items Environments a Run works on.
     * @param threads Threads that share them, the caller's included; more than `items` are not used.
     * @throws std::invalid_argument without items or threads.
     */
    StepPool(std::size_t items, std::size_t threads);
    ~StepPool();
    StepPool(StepPool const&) = delete;
    StepPool& operator=(StepPool const&) = delete;

    std::size_t Items() const noexcept { return items_; }
    /** @brief Threads that run the items, the caller's included. */
    std::size_t Threads() const noexcept { return threads_; }

    /**
     * @brief Runs `job(context, item)` for every item and waits for all of them.
     * @throws Whatever the lowest failing item threw, after every item has run (with one
     *         thread: at once, the following items do not run).
     */
    void Run(Job job, void* context);

private:
    /** @brief The items of thread `thread`, in increasing order; a failure is kept for its item. */
    void RunShare(std::size_t thread) noexcept;
    /** @brief Body of a worker thread: its share of every Run, until the pool is destroyed. */
    void Work(std::size_t thread);
    /** @brief Throws the failure of the lowest failing item of the last Run, if any, and forgets them all. */
    void RethrowFirstFailure();

    std::size_t items_;
    std::size_t threads_;
    std::vector<std::thread> workers_;
    /** @brief One slot per item: what its job threw during the Run in progress. */
    std::vector<std::exception_ptr> failures_;
    /** @brief Whether a waiting thread watches for a short time before it sleeps. */
    bool watches_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    /** @brief The job of the Run in progress: written before run_ changes, read after. */
    Job job_ = nullptr;
    void* context_ = nullptr;
    /** @brief Number of the Run in progress; changes under mutex_, so that a sleeping worker is woken. */
    std::atomic<std::uint64_t> run_{0};
    /** @brief Workers that have not finished the Run in progress. */
    std::atomic<std::size_t> pending_{0};
    /** @brief Set under mutex_ by the destructor. */
    std::atomic<bool> stopping_{false};
};

} // namespace ppokit::runtime
