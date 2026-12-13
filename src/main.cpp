/*
 * meltune - standalone tuner for traced evaluations
 *
 *   meltune info <data.mlt>              data set summary, trace check and fitted K
 *   meltune tune <data.mlt> [options]    tune and write the results as json
 */

#include "meltune/meltune.h"
#include "spsa_command.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {

void printUsage()
{
    std::printf("usage:\n"
                "  meltune info <data.mlt> [--positions N]\n"
                "  meltune tune <data.mlt> [options]\n"
                "  meltune spsa --engine <path> [options]    (see meltune spsa --help)\n\n%s",
        meltune::s_optionsHelp.data());
}

int info(const std::string& path, const meltune::Options& options)
{
    const auto data = meltune::Dataset::load(path, options.maxPositions);
    const auto check = meltune::checkTraces(data);
    const auto coverage = meltune::computeCoverage(data);

    size_t wins = 0, draws = 0, losses = 0, scored = 0;
    for (size_t i = 0; i < data.size(); i++) {
        wins += data.result[i] > 0.75f;
        draws += data.result[i] > 0.25f && data.result[i] < 0.75f;
        losses += data.result[i] < 0.25f;
        scored += !std::isnan(data.score[i]);
    }

    size_t unused = 0;
    for (const auto c : coverage) {
        unused += c == 0;
    }

    const double n = static_cast<double>(std::max<size_t>(data.size(), 1));
    std::printf("positions:     %zu (%zu with a score)\n", data.size(), scored);
    std::printf("results:       %.1f%% white wins | %.1f%% draws | %.1f%% black wins\n", 100.0 * wins / n, 100.0 * draws / n, 100.0 * losses / n);
    std::printf("parameters:    %zu in %zu tables (%zu never used)\n", data.parameters(), data.layout.tables.size(), unused);
    std::printf("coefficients:  %.1f per position\n", static_cast<double>(data.coefficients.size()) / n);
    if (!data.layout.groups.empty()) {
        std::printf("groups:        %.2f instances per position\n", static_cast<double>(data.instances.size()) / n);
        const auto describe = [](const meltune::Transform& t) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%g * clamp(x, %g, %g)^%d / %g", t.scale, t.low, t.high, t.power, t.divisor);
            return std::string(buf);
        };
        for (const auto& group : data.layout.groups) {
            std::printf("  %-20s mg: %s\n  %-20s eg: %s\n", group.name.c_str(), describe(group.mg).c_str(), "", describe(group.eg).c_str());
        }
    }
    if (data.hasComplexity()) {
        const auto describe = [](const char* phase, const meltune::ComplexityPhase& c) {
            if (c.enabled) {
                std::printf("  %s: s += sign(s) * clamp(c, -|s|, %g)\n", phase, c.high);
            }
        };
        std::printf("complexity:    %.1f coefficients per position\n", static_cast<double>(data.complexityCoefficients.size()) / n);
        describe("mg", data.layout.complexity.mg);
        describe("eg", data.layout.complexity.eg);
    }
    std::printf("trace check:   avg deviation %.3f | max %.3f (position %zu)\n", check.averageDeviation, check.maxDeviation, check.worstPosition);

    for (const auto loss : { meltune::Loss::Mse, meltune::Loss::Bce }) {
        const double K = meltune::fitK(data, loss);
        const auto targets = meltune::computeTargets(data, K, 1.0);
        std::printf("fitted K (%s): %.4f (loss %.8f)\n", meltune::toString(loss).data(), K, meltune::staticEvalLoss(data, targets, K, loss));
    }

    std::printf("\n%-28s %6s %14s %10s\n", "table", "size", "avg used", "unused");
    for (const auto& table : data.layout.tables) {
        double used = 0.0;
        size_t never = 0;
        for (uint32_t k = 0; k < table.size; k++) {
            used += static_cast<double>(coverage[table.offset + k]);
            never += coverage[table.offset + k] == 0;
        }
        std::printf("%-28s %6u %14.0f %10zu\n", table.name.c_str(), table.size, used / table.size, never);
    }

    return 0;
}

int tune(const std::string& path, const meltune::Options& options)
{
    std::printf("loading %s..\n", path.c_str());
    auto data = meltune::Dataset::load(path, options.maxPositions);
    const auto layout = data.layout;

    meltune::Dashboard dashboard({ .title = "meltune", .plain = options.plain });
    std::vector<meltune::Observer*> observers { &dashboard };

    std::optional<meltune::JsonlLogger> logger;
    if (!options.logOutput.empty()) {
        observers.push_back(&logger.emplace(options.logOutput));
    }

    /* write the results at every checkpoint, so an interrupted run still leaves something useful */
    const std::string jsonPath = options.jsonOutput.empty() ? std::string("meltune-results.json") : options.jsonOutput;
    struct JsonWriter : meltune::Observer {
        const meltune::Layout& layout;
        std::string path;
        JsonWriter(const meltune::Layout& l, std::string p)
            : layout(l)
            , path(std::move(p))
        {
        }
        void onCheckpoint(const meltune::Result& r) override { meltune::writeJson(path, layout, r); }
    } jsonWriter(layout, jsonPath);
    observers.push_back(&jsonWriter);

    meltune::Observers all(observers);
    meltune::Tuner tuner(std::move(data), options.config);
    const auto result = tuner.run(all);

    meltune::writeReport(stdout, layout, result);
    std::printf("\nresults written to %s\n", jsonPath.c_str());
    return 0;
}

}

int main(int argc, char** argv)
{
    std::vector<std::string> args(argv + 1, argv + argc);

    try {
        if (!args.empty() && args[0] == "spsa") {
            return spsa_command::runSpsa({ args.begin() + 1, args.end() });
        }

        if (std::ranges::any_of(args, [](const auto& a) { return a == "help" || a == "--help" || a == "-h"; })) {
            printUsage();
            return 0;
        }

        meltune::Options options;
        const auto rest = meltune::parseOptions(args, options);

        for (const auto& arg : rest) {
            if (arg.starts_with("--")) {
                std::fprintf(stderr, "error: unknown option %s\n", arg.c_str());
                return 1;
            }
        }

        if (rest.size() == 2 && rest[0] == "info") {
            return info(rest[1], options);
        }

        if (rest.size() == 2 && rest[0] == "tune") {
            return tune(rest[1], options);
        }

        printUsage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
