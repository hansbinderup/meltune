/* the thread pool and the parallel loops */

#include "helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <atomic>
#include <thread>

TEST_CASE("parallel loops cover every index exactly once", "[parallel]")
{
    const size_t threads = GENERATE(1, 2, 3, 8);
    meltune::setThreads(threads);
    REQUIRE(meltune::threadCount() == threads);

    for (const size_t n : { size_t { 0 }, size_t { 1 }, size_t { 5 }, size_t { 1000 }, size_t { 100003 } }) {
        /* catch2 assertions aren't thread safe: the workers only record, the checks come after */
        std::vector<std::atomic<int>> seen(n);
        std::atomic<bool> badChunk = false;
        meltune::forEachChunk(0, n, [&](size_t thread, size_t first, size_t last) {
            if (thread >= threads || first > last) {
                badChunk = true;
            }
            for (size_t i = first; i < last; i++) {
                seen[i]++;
            }
        });
        REQUIRE_FALSE(badChunk);
        for (size_t i = 0; i < n; i++) {
            REQUIRE(seen[i] == 1);
        }

        const double sum = meltune::parallelSum(0, n, [](size_t i) { return static_cast<double>(i); });
        CHECK(sum == static_cast<double>(n) * (static_cast<double>(n) - 1.0) / 2.0);
    }

    meltune::setThreads(0);
}

TEST_CASE("ranges that don't start at 0", "[parallel]")
{
    meltune::setThreads(4);
    const double sum = meltune::parallelSum(10, 20, [](size_t i) { return static_cast<double>(i); });
    CHECK(sum == 145.0);
    meltune::setThreads(0);
}

TEST_CASE("the pool survives many small jobs", "[parallel]")
{
    meltune::setThreads(4);
    double total = 0.0;
    for (int round = 0; round < 20000; round++) {
        total += meltune::parallelSum(0, 7, [](size_t) { return 1.0; });
    }
    CHECK(total == 140000.0);
    meltune::setThreads(0);
}

TEST_CASE("0 threads means all hardware threads", "[parallel]")
{
    meltune::setThreads(0);
    CHECK(meltune::threadCount() == std::max(1u, std::thread::hardware_concurrency()));
}

TEST_CASE("tuning is reproducible", "[parallel][tuner]")
{
    auto [data, hidden] = test::linearDataset(20000);
    auto config = test::fastConfig(5);

    const auto run = [&](int threads) {
        config.threads = threads;
        meltune::Observer silent;
        meltune::Tuner tuner(data, config);
        return tuner.run(silent);
    };

    SECTION("the same thread count gives the same result bit for bit")
    {
        const auto a = run(3);
        const auto b = run(3);
        CHECK(a.params == b.params);
        CHECK(a.validationLoss == b.validationLoss);
    }

    SECTION("other thread counts only differ by rounding")
    {
        const auto a = run(1);
        const auto b = run(4);
        for (size_t i = 0; i < a.params.size(); i++) {
            CHECK(std::abs(a.params[i] - b.params[i]) < 1e-6 * std::max(1.0, std::abs(a.params[i])));
        }
    }

    meltune::setThreads(0);
}
