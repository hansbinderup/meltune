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
    meltune::writeDatasetInfo(stdout, meltune::Dataset::load(path, options.maxPositions));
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
