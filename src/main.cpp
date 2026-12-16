/*
 * meltune - standalone tuner for traced evaluations
 *
 *   meltune info <data.mlt>              data set summary, trace check and fitted K
 *   meltune tune <data.mlt> [options]    tune and write the results as json
 *
 *   meltune tune --engine <exe> [book] [options]    the engine traces the book (see meltune/uci.h), then tune it
 *                                                   and write the engine's source file like its own tuner would
 *   meltune info --engine <exe> [book]
 */

#include "meltune/meltune.h"
#include "spsa_command.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void printUsage()
{
    std::printf("usage:\n"
                "  meltune info <data.mlt> [--positions N]\n"
                "  meltune tune <data.mlt> [options]\n"
                "  meltune info --engine <exe> [book]\n"
                "  meltune tune --engine <exe> [book] [options] [--output FILE] [--traces FILE]\n"
                "      the engine traces the book with 'meltune export' (see meltune/uci.h) and the tuned values\n"
                "      are written to its source file. --traces keeps the traces to tune them again later\n"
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

/* the engine side of a tuning: its traces and its description */
struct EngineTraces {
    std::string path;
    meltune::EngineTuner engine;
    bool keep = false;

    EngineTraces() = default;
    EngineTraces(const EngineTraces&) = delete;
    EngineTraces& operator=(const EngineTraces&) = delete;

    ~EngineTraces()
    {
        if (!keep && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
            std::filesystem::remove(meltune::engineDescriptionPath(path), ec);
        }
    }
};

/* lets the engine trace the book (or its default book) into path with 'meltune export' */
void exportWithEngine(const std::string& engine, const std::string& book, EngineTraces& traces)
{
    std::string command = "meltune export";
    if (!book.empty()) {
        command += " " + meltune::detail::quoteCommandWord(std::filesystem::absolute(book).string());
    }
    command += " " + meltune::detail::quoteCommandWord(std::filesystem::absolute(traces.path).string());

    std::printf("tracing %s with %s..\n", book.empty() ? "the engine's default book" : book.c_str(), engine.c_str());
    std::fflush(stdout);

    const auto output = spsa_command::run("printf '%s\\nquit\\n' " + spsa_command::quote(command) + " | " + spsa_command::quote(engine));
    if (!output) {
        throw std::runtime_error("could not run " + engine);
    }

    const size_t exported = output->find("meltune exported ");
    if (exported == std::string::npos) {
        const size_t error = output->find("meltune error ");
        if (error != std::string::npos) {
            const size_t end = output->find('\n', error);
            throw std::runtime_error("the engine could not trace: " + output->substr(error + 14, end - error - 14));
        }
        throw std::runtime_error(engine + " didn't answer 'meltune export' - is it a tracing build that calls meltune::handleUciCommand?");
    }

    traces.engine = meltune::parseEngineDescription(spsa_command::readFile(meltune::engineDescriptionPath(traces.path)));
    std::printf("traced %s positions\n", output->substr(exported + 17, output->find('\n', exported) - exported - 17).c_str());
}

/* meltune tune|info --engine <exe> [book] [options] */
int withEngine(const std::string& command, const std::vector<std::string>& args)
{
    std::string engine;
    std::string output;
    bool outputGiven = false;
    EngineTraces traces;
    std::vector<std::string> rest;
    for (size_t i = 0; i < args.size(); i++) {
        const bool hasValue = i + 1 < args.size();
        if (args[i] == "--engine" && hasValue) {
            engine = args[++i];
        } else if (args[i] == "--output" && hasValue) {
            output = args[++i];
            outputGiven = true;
        } else if (args[i] == "--traces" && hasValue) {
            traces.path = args[++i];
            traces.keep = true;
        } else {
            rest.push_back(args[i]);
        }
    }

    meltune::Options options;
    std::vector<std::string> positional;
    const auto parseUserOptions = [&] {
        positional.clear();
        for (const auto& arg : meltune::parseOptions(rest, options)) {
            if (arg.starts_with("--")) {
                throw std::invalid_argument("unknown option " + arg);
            }
            positional.push_back(arg);
        }
    };

    /* check the arguments before the engine traces for minutes */
    parseUserOptions();
    if (positional.size() > 1) {
        printUsage();
        return 1;
    }

    if (traces.path.empty()) {
        traces.path = (std::filesystem::temp_directory_path() / std::format("meltune-{}.mlt", getpid())).string();
    }

    exportWithEngine(engine, positional.empty() ? std::string() : positional[0], traces);

    /* the engine's defaults first, then the command line on top */
    options = {};
    for (const auto& arg : meltune::parseOptions(traces.engine.defaultArgs, options)) {
        throw std::invalid_argument("unknown default argument from the engine: " + arg);
    }
    parseUserOptions();
    meltune::setThreads(static_cast<size_t>(std::max(options.config.threads, 0)));

    if (command == "info") {
        meltune::writeDatasetInfo(stdout, meltune::Dataset::load(traces.path, options.maxPositions));
        return 0;
    }

    return meltune::detail::engineTune(traces.engine, traces.path, options, outputGiven ? output : traces.engine.output);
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

        if (args.size() >= 2 && (args[0] == "tune" || args[0] == "info") && std::ranges::find(args, "--engine") != args.end()) {
            return withEngine(args[0], { args.begin() + 1, args.end() });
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
