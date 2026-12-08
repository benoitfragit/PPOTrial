/**
 * @file PPOKit/tests/step_pool_tests.cpp
 * @brief StepPool: every item runs once per Run, always on the same thread and never on two
 *        at once; one thread creates none; a failure is thrown after the barrier, the lowest
 *        failing item first; the pool is reusable and stops cleanly.
 */
#include "ppokit/runtime/step_pool.hpp"

#include <atomic>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using ppokit::runtime::CollectionThreads;
using ppokit::runtime::StepPool;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief What the jobs of a test record: one slot per item, written by its job only. */
struct Record final
{
    explicit Record(std::size_t items) : runs(items, 0), threads(items), inside(items) {}

    /** @brief Runs of each item so far. */
    std::vector<int> runs;
    /** @brief Thread that last ran each item. */
    std::vector<std::thread::id> threads;
    /** @brief Calls in progress on each item: never above one. */
    std::vector<std::atomic<int>> inside;
    /** @brief Set when an item was entered while already in progress. */
    std::atomic<bool> overlapped{false};
    /** @brief Items whose job throws. */
    std::vector<std::size_t> failing;
};

/** @brief Marks one run of `item`; throws for a failing item, after having marked it. */
void Mark(void* context, std::size_t item)
{
    Record& record = *static_cast<Record*>(context);
    if (record.inside[item].fetch_add(1) != 0)
    {
        record.overlapped = true;
    }
    ++record.runs[item];
    record.threads[item] = std::this_thread::get_id();
    record.inside[item].fetch_sub(1);
    for (std::size_t const failing : record.failing)
    {
        if (failing == item)
        {
            throw std::runtime_error("item " + std::to_string(item));
        }
    }
}

/** @brief One thread: a plain loop on the caller's thread, in item order, no thread created. */
void OneThreadIsTheCaller()
{
    StepPool pool(5, 1);
    Record record(5);
    pool.Run(&Mark, &record);
    bool onCaller = true;
    for (std::size_t item = 0; item < 5; ++item)
    {
        onCaller = onCaller && record.runs[item] == 1 && record.threads[item] == std::this_thread::get_id();
    }
    Check(pool.Threads() == 1 && onCaller, "one thread: every item runs once, on the caller's thread");

    // The first failure stops the loop at once, as a plain loop does.
    Record failing(5);
    failing.failing = {1, 3};
    std::string message;
    try
    {
        pool.Run(&Mark, &failing);
    }
    catch (std::exception const& error)
    {
        message = error.what();
    }
    Check(message == "item 1" && failing.runs[2] == 0, "one thread: the first failing item throws at once");
}

/** @brief Several threads: each item once per Run, on a thread that never changes, never two at once. */
void ItemsKeepTheirThread()
{
    constexpr std::size_t Items = 7;
    constexpr std::size_t Threads = 3;
    StepPool pool(Items, Threads);
    Record record(Items);
    pool.Run(&Mark, &record);
    std::vector<std::thread::id> const first = record.threads;
    constexpr int Runs = 200;
    bool sameThread = true;
    for (int run = 1; run < Runs; ++run)
    {
        pool.Run(&Mark, &record);
        sameThread = sameThread && record.threads == first;
    }
    bool once = true;
    bool shared = true;
    for (std::size_t item = 0; item < Items; ++item)
    {
        once = once && record.runs[item] == Runs;
        // Item i runs on thread i % Threads, the caller's for thread 0.
        shared = shared && first[item] == first[item % Threads];
    }
    Check(pool.Threads() == Threads && once && !record.overlapped, "pool: every item runs exactly once per Run");
    Check(sameThread && shared && first[0] == std::this_thread::get_id() && first[1] != first[0]
            && first[2] != first[0] && first[1] != first[2],
        "pool: an item always runs on the same thread (item % threads), thread 0 being the caller's");
}

/** @brief A failing job: every item still runs, then the lowest failing item's error is thrown; the pool goes on. */
void LowestFailureIsThrownAfterTheBarrier()
{
    constexpr std::size_t Items = 6;
    StepPool pool(Items, 3);
    Record record(Items);
    record.failing = {4, 2, 5};
    std::string message;
    try
    {
        pool.Run(&Mark, &record);
    }
    catch (std::exception const& error)
    {
        message = error.what();
    }
    bool allRan = true;
    for (std::size_t item = 0; item < Items; ++item)
    {
        allRan = allRan && record.runs[item] == 1;
    }
    Check(message == "item 2" && allRan, "pool: every item runs, then the lowest failing item's error is thrown");

    // The failures of a Run are forgotten: the next one succeeds.
    record.failing.clear();
    bool threw = false;
    try
    {
        pool.Run(&Mark, &record);
    }
    catch (std::exception const&)
    {
        threw = true;
    }
    Check(!threw && record.runs[2] == 2, "pool: a failed Run leaves the pool usable");
}

/** @brief More threads than items are not created; invalid sizes are refused; "auto" is bounded. */
void SizesAreChecked()
{
    StepPool pool(2, 8);
    Check(pool.Threads() == 2 && pool.Items() == 2, "pool: no more threads than items");
    for (auto const& sizes : {std::pair<std::size_t, std::size_t>{0, 1}, std::pair<std::size_t, std::size_t>{1, 0}})
    {
        bool refused = false;
        try
        {
            StepPool invalid(sizes.first, sizes.second);
        }
        catch (std::invalid_argument const&)
        {
            refused = true;
        }
        Check(refused, "pool: at least one item and one thread");
    }
    Check(CollectionThreads(3, 8) == 3 && CollectionThreads(16, 4) == 4 && CollectionThreads(1, 4) == 1,
        "collection threads: the requested number, at most one per environment");
    std::size_t const automatic = CollectionThreads(0, 64);
    Check(automatic >= 1 && automatic <= 64 && CollectionThreads(0, 1) == 1,
        "collection threads: automatic is at least one and at most one per environment");
}

/** @brief Pools are created and destroyed without a Run, and after many: no thread is left waiting. */
void StopsCleanly()
{
    for (int round = 0; round < 50; ++round)
    {
        StepPool pool(4, 4);
        if (round % 2 == 0)
        {
            Record record(4);
            pool.Run(&Mark, &record);
        }
    }
    Check(true, "pool: destruction joins its threads");
}

} // namespace

int main()
{
    OneThreadIsTheCaller();
    ItemsKeepTheirThread();
    LowestFailureIsThrownAfterTheBarrier();
    SizesAreChecked();
    StopsCleanly();
    if (failures != 0)
    {
        std::cerr << failures << " step pool check(s) failed\n";
        return 1;
    }
    std::cout << "step pool tests passed\n";
    return 0;
}
