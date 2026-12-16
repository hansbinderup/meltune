#pragma once

/*
 * meltune - a complete tuner for an engine in one call
 *
 * the engine provides its terms, how to trace one position and how its tuned values look as source code.
 * meltune provides the rest: book reading (all common formats), tracing on all cores, the dashboard, statistics,
 * json / jsonl output and every tuning option. the engine's tuner main becomes:
 *
 *   int main(int argc, char** argv)
 *   {
 *       meltune::EngineTuner tuner {
 *           .name = "my-tuner",
 *           .title = "MY ENGINE TUNER",
 *           .defaultBook = "data/book.txt",
 *           .layout = [] { return myLayoutWithCurrentValues(); },
 *           .trace = [](const meltune::BookLine& line, meltune::PositionSink& sink) { ... },
 *           .output = "src/tuned_terms.h",
 *           .header = { .prologue = "...", .epilogue = "..." },
 *           .defaultArgs = { "--k", "3" },
 *       };
 *       return meltune::runTuner(tuner, argc, argv);
 *   }
 *
 * commands of the resulting binary:
 *
 *   my-tuner [book|data.mlt] [options]       trace the book (or load a traced file), tune and write the output
 *   my-tuner export [book] <out.mlt>         only trace - tune the file later with 'meltune tune' or this tuner
 *   my-tuner info [book|data.mlt]            data set summary, trace check and fitted K
 *
 * the output file is rewritten at every checkpoint, so an interrupted run still leaves the best values so far.
 */

#include "meltune/book.h"
#include "meltune/dashboard.h"
#include "meltune/dataset.h"
#include "meltune/header.h"
#include "meltune/options.h"
#include "meltune/output.h"
#include "meltune/tuner.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace meltune {

struct EngineTuner {
    std::string name = "tuner"; /* the binary's name in the usage text */
    std::string title = "meltune"; /* dashboard title */
    std::string defaultBook {}; /* used when no book is given */
    std::function<Layout()> layout {}; /* the engine's terms with the values it uses now */
    TraceFunction trace {}; /* traces one position - called from several threads */
    std::string output {}; /* source file with the tuned values (empty = only json) */
    HeaderFormat header {}; /* how the output looks */
    std::function<void(Options&)> defaults {}; /* engine defaults, applied before the command line (eg. a fixed K) */
    std::vector<std::string> defaultArgs {}; /* engine defaults as arguments (eg. { "--k", "3" }) - unlike defaults,
                                              * these also reach 'meltune tune --engine' (see meltune/uci.h) */
    std::string notes {}; /* extra lines for the help text */
};

namespace detail {

inline bool isTraceFile(const std::string& path)
{
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }

    char magic[8] {};
    const bool read = std::fread(magic, 1, sizeof(magic), f) == sizeof(magic);
    std::fclose(f);

    return read && (std::memcmp(magic, s_fileMagic, 8) == 0 || std::memcmp(magic, s_fileMagicV1, 8) == 0);
}

inline void printBookStats(const std::string& path, const BookStats& stats)
{
    for (const auto& line : stats.invalidExamples) {
        std::printf("skipped invalid line: %s\n", line.c_str());
    }
    if (stats.invalid > stats.invalidExamples.size()) {
        std::printf("skipped %zu invalid lines in total\n", stats.invalid);
    }

    std::printf("traced %zu positions from %s in %.1fs (%.0f positions/s)\n", stats.positions, path.c_str(), stats.seconds,
        stats.seconds > 0.0 ? static_cast<double>(stats.positions) / stats.seconds : 0.0);
}

/* a book is traced, a .mlt file loaded */
inline Dataset loadData(const EngineTuner& engine, const std::string& path, const Options& options)
{
    if (isTraceFile(path)) {
        std::printf("loading %s..\n", path.c_str());
        return Dataset::load(path, options.maxPositions);
    }

    std::printf("tracing %s on %zu threads..\n", path.c_str(), threadCount());
    std::fflush(stdout);

    Dataset data(engine.layout());
    const auto stats = traceBook(path, { .maxPositions = options.maxPositions, .progress = true }, engine.trace, data);
    printBookStats(path, stats);
    return data;
}

class HeaderWriter : public Observer {
public:
    HeaderWriter(const EngineTuner& engine, const Layout& layout, const std::string& path, HeaderInfo info)
        : m_engine(engine)
        , m_layout(layout)
        , m_path(path)
        , m_info(info)
    {
    }

    void onCheckpoint(const Result& result) override
    {
        writeHeader(m_path, m_engine.header, m_layout, result, m_info);
    }

private:
    const EngineTuner& m_engine;
    const Layout& m_layout;
    const std::string& m_path;
    HeaderInfo m_info;
};

class JsonWriter : public Observer {
public:
    JsonWriter(const Layout& layout, const std::string& path)
        : m_layout(layout)
        , m_path(path)
    {
    }

    void onCheckpoint(const Result& result) override
    {
        writeJson(m_path, m_layout, result);
    }

private:
    const Layout& m_layout;
    const std::string& m_path;
};

inline void printEngineUsage(const EngineTuner& engine)
{
    std::printf("usage:\n"
                "  %s [book|data.mlt] [options]     trace the book (or load a traced file), tune and write the results\n"
                "  %s export [book] <out.mlt>       only trace the book - tune the file later\n"
                "  %s info [book|data.mlt]          data set summary, trace check and fitted K\n\n",
        engine.name.c_str(), engine.name.c_str(), engine.name.c_str());

    if (!engine.defaultBook.empty()) {
        std::printf("the default book is %s\n", engine.defaultBook.c_str());
    }
    if (!engine.output.empty()) {
        std::printf("the tuned values are written to %s (change it with --output FILE)\n", engine.output.c_str());
    }
    if (!engine.notes.empty()) {
        std::printf("%s\n", engine.notes.c_str());
    }

    std::printf("\nbooks: '<fen> [1.0]' (optionally followed by a score), '<fen> c9 \"1-0\";', '<fen> | score | wdl'\n\n%s",
        s_optionsHelp.data());
}

inline int engineExport(const EngineTuner& engine, const std::string& book, const std::string& path, const Options& options)
{
    const Layout layout = engine.layout();
    TraceWriter writer(path, layout);

    std::printf("tracing %s on %zu threads..\n", book.c_str(), threadCount());
    const auto stats = exportBook(book, { .maxPositions = options.maxPositions }, engine.trace, writer, layout);
    printBookStats(book, stats);
    std::printf("wrote %zu positions to %s\n", writer.count(), path.c_str());

    return writer.count() > 0 ? 0 : 1;
}

inline int engineTune(const EngineTuner& engine, const std::string& path, const Options& options, const std::string& output)
{
    auto data = loadData(engine, path, options);
    if (data.size() == 0) {
        std::fprintf(stderr, "error: no positions in %s\n", path.c_str());
        return 1;
    }

    const Layout layout = data.layout;
    const HeaderInfo info { .learningRate = options.config.schedule.learningRate, .positions = data.size() };

    Dashboard dashboard({ .title = engine.title, .plain = options.plain });
    std::vector<Observer*> observers { &dashboard };

    std::optional<HeaderWriter> headerWriter;
    if (!output.empty()) {
        observers.push_back(&headerWriter.emplace(engine, layout, output, info));
    }

    const std::string jsonPath = options.jsonOutput.empty() && output.empty() ? std::string("meltune-results.json") : options.jsonOutput;
    std::optional<JsonWriter> jsonWriter;
    if (!jsonPath.empty()) {
        observers.push_back(&jsonWriter.emplace(layout, jsonPath));
    }

    std::optional<JsonlLogger> logger;
    if (!options.logOutput.empty()) {
        observers.push_back(&logger.emplace(options.logOutput));
    }

    Observers all(observers);
    Tuner tuner(std::move(data), options.config);
    const auto result = tuner.run(all);

    writeReport(stdout, layout, result);
    std::printf("\n");
    if (!output.empty()) {
        std::printf("results written to %s\n", output.c_str());
    }
    if (!jsonPath.empty()) {
        std::printf("results written to %s\n", jsonPath.c_str());
    }

    return 0;
}

}

/* the engine tuner's main - see the top of this file */
inline int runTuner(const EngineTuner& engine, int argc, char** argv)
{
    std::vector<std::string> args(argv + 1, argv + argc);

    try {
        if (std::ranges::any_of(args, [](const auto& a) { return a == "help" || a == "--help" || a == "-h"; })) {
            detail::printEngineUsage(engine);
            return 0;
        }

        Options options;
        if (engine.defaults) {
            engine.defaults(options);
        }

        for (const auto& arg : parseOptions(engine.defaultArgs, options)) {
            throw std::invalid_argument("unknown default argument " + arg);
        }

        auto rest = parseOptions(args, options);

        std::string output = engine.output;
        std::vector<std::string> positional;
        for (size_t i = 0; i < rest.size(); i++) {
            if (rest[i] == "--output" && i + 1 < rest.size()) {
                output = rest[++i];
            } else if (rest[i].starts_with("--")) {
                std::fprintf(stderr, "error: unknown option %s - see '%s help'\n", rest[i].c_str(), engine.name.c_str());
                return 1;
            } else {
                positional.push_back(rest[i]);
            }
        }

        setThreads(static_cast<size_t>(std::max(options.config.threads, 0)));

        const auto bookOr = [&](size_t index) -> std::optional<std::string> {
            if (positional.size() > index) {
                return positional[index];
            }
            if (!engine.defaultBook.empty()) {
                return engine.defaultBook;
            }
            return std::nullopt;
        };

        if (!positional.empty() && positional[0] == "export") {
            if (positional.size() == 2 && !engine.defaultBook.empty()) {
                return detail::engineExport(engine, engine.defaultBook, positional[1], options);
            }
            if (positional.size() == 3) {
                return detail::engineExport(engine, positional[1], positional[2], options);
            }

            std::fprintf(stderr, "usage: %s export [book] <out.mlt>\n", engine.name.c_str());
            return 1;
        }

        if (!positional.empty() && positional[0] == "info") {
            const auto book = bookOr(1);
            if (!book || positional.size() > 2) {
                std::fprintf(stderr, "usage: %s info [book|data.mlt]\n", engine.name.c_str());
                return 1;
            }

            const auto data = detail::loadData(engine, *book, options);
            writeDatasetInfo(stdout, data);
            return 0;
        }

        const auto book = bookOr(0);
        if (!book || positional.size() > 1) {
            detail::printEngineUsage(engine);
            return 1;
        }

        return detail::engineTune(engine, *book, options, output);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

}
