/* meltune spsa simulation: tunes a simulated engine whose strength is a known function of its parameters
 * and compares the methods at the same number of games. also used as a test (adam must not lose to openbench) */

#include "meltune/spsa.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Engine {
    std::vector<double> optimum;
    std::vector<double> sensitivity; /* elo lost at one full range away from the optimum */
    std::vector<double> range;

    double elo(const std::vector<double>& theta) const
    {
        double e = 0.0;
        for (size_t i = 0; i < theta.size(); i++) {
            const double x = (theta[i] - optimum[i]) / range[i];
            e -= sensitivity[i] * x * x;
        }
        return e;
    }
};

/* a game pair with the same opening (an opening bias that cancels between the colours) */
meltune::spsa::Outcome playPairs(const Engine& engine, const std::vector<double>& plus, const std::vector<double>& minus, size_t pairs, std::mt19937_64& rng)
{
    const double diff = engine.elo(plus) - engine.elo(minus);
    std::normal_distribution<double> opening(0.0, 150.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    constexpr double drawRate = 0.5;

    meltune::spsa::Outcome out;
    for (size_t p = 0; p < pairs; p++) {
        const double bias = opening(rng);
        for (const double d : { diff + bias, diff - bias }) {
            const double expected = 1.0 / (1.0 + std::pow(10.0, -d / 400.0));
            const double win = std::clamp(expected - drawRate / 2.0, 0.0, 1.0 - drawRate);
            const double u = unit(rng);
            if (u < win)
                out.wins++;
            else if (u < win + drawRate)
                out.draws++;
            else
                out.losses++;
        }
    }

    return out;
}

double run(meltune::spsa::Method method, size_t games, uint64_t seed, size_t perturbations, double lr = 0.25)
{
    std::mt19937_64 rng(seed);
    constexpr size_t n = 30;

    Engine engine;
    std::vector<meltune::spsa::Parameter> params;
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (size_t i = 0; i < n; i++) {
        const double range = 100.0 + 400.0 * unit(rng);
        const double opt = range * (0.25 + 0.5 * unit(rng));
        engine.optimum.push_back(opt);
        engine.range.push_back(range);
        engine.sensitivity.push_back(20.0 + 180.0 * unit(rng));

        /* start off by up to 20% of the range - as a guessed value would be */
        const double start = std::clamp(opt + range * (unit(rng) - 0.5) * 0.4, 0.0, range);
        params.push_back({ .name = "p" + std::to_string(i), .isInteger = true, .value = std::round(start), .min = 0.0, .max = range, .cEnd = range / 20.0, .rEnd = 0.002 });
    }

    meltune::spsa::Config config;
    config.method = method;
    config.pairs = 8;
    config.perturbations = method == meltune::spsa::Method::OpenBench ? 1 : perturbations;
    config.iterations = games / (2 * config.pairs * config.perturbations);
    config.seed = seed;
    config.adamLearningRate = lr;

    const double startElo = engine.elo([&] { std::vector<double> v; for (auto& p : params) v.push_back(p.value); return v; }());

    meltune::spsa::Optimizer opt(params, config);
    for (size_t it = 0; it < config.iterations; it++) {
        const auto perts = opt.nextPerturbations();
        std::vector<meltune::spsa::Outcome> outcomes;
        for (const auto& p : perts) {
            outcomes.push_back(playPairs(engine, p.plus, p.minus, config.pairs, rng));
        }
        opt.update(perts, outcomes);
    }

    auto final = opt.values();
    for (size_t i = 0; i < final.size(); i++) {
        final[i] = std::round(final[i]);
    }

    if (std::getenv("CEIL"))
        return -startElo;
    return engine.elo(final) - startElo; /* elo gained */
}

}

int main(int argc, char** argv)
{
    if (argc > 1 && std::strcmp(argv[1], "--grid") == 0) { /* compares step sizes and perturbation counts */
        for (size_t games : { 5000, 20000, 80000 }) {
            for (size_t pert : { 2, 4, 8 }) {
                for (double lr : { 0.125, 0.25, 0.5 }) {
                    double a = 0, r = 0, o = 0;
                    for (uint64_t s = 1; s <= 8; s++) {
                        a += run(meltune::spsa::Method::Adam, games, s, pert, lr);
                        r += run(meltune::spsa::Method::Rspsa, games, s, pert, lr);
                        if (pert == 1 && lr == 0.5)
                            o += run(meltune::spsa::Method::OpenBench, games, s, 1);
                    }
                    std::printf("games %6zu pert %zu lr %.3f  adam %+6.1f rspsa %+6.1f %s\n", games, pert, lr, a / 8, r / 8, (pert == 1 && lr == 0.5) ? std::to_string(o / 8).c_str() : "");
                }
            }
        }
        return 0;
    }
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    const std::vector<size_t> budgets = quick ? std::vector<size_t> { 20000 } : std::vector<size_t> { 5000, 20000, 80000 };
    const size_t seeds = quick ? 4 : 8;

    double obTotal = 0.0, adamTotal = 0.0;

    std::printf("%-10s %12s %12s %12s %12s\n", "games", "openbench", "adam (x4)", "rspsa (x4)", "adam (x8)");
    for (const size_t games : budgets) {
        double ob = 0.0, adam = 0.0, rspsa = 0.0, adam8 = 0.0;
        for (uint64_t s = 1; s <= seeds; s++) {
            ob += run(meltune::spsa::Method::OpenBench, games, s, 1);
            adam += run(meltune::spsa::Method::Adam, games, s, 4);
            rspsa += run(meltune::spsa::Method::Rspsa, games, s, 4);
            adam8 += run(meltune::spsa::Method::Adam, games, s, 8);
        }
        const double d = static_cast<double>(seeds);
        std::printf("%-10zu %+12.1f %+12.1f %+12.1f %+12.1f\n", games, ob / d, adam / d, rspsa / d, adam8 / d);
        obTotal += ob;
        adamTotal += adam;
    }

    std::printf("(elo gained vs the start values, average over %zu simulated engines)\n", seeds);
    return adamTotal >= obTotal ? 0 : 1;
}
