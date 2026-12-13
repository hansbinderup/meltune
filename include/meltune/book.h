#pragma once

/*
 * meltune - books of positions
 *
 * reads the common text formats of tuning data and traces them with the engine on all cores:
 *
 *   <fen> [1.0]                    lichess / zurichess style result in brackets (1.0, 0.5, 0.0, 1, 0)
 *   <fen> [0.5] 37                 the same with a score (white's pov, engine units) - eg. datagen output
 *   <fen> c9 "1-0";                EPD with the result in a c9 opcode (1-0, 1/2-1/2, 0-1)
 *   <fen> "1/2-1/2"                a quoted result at the end of the line
 *   <fen> | 37 | 1.0               bulletformat text: fen | score | wdl
 *
 * results are always white's pov: 1.0 white won, 0.5 draw, 0.0 black won.
 *
 * tracing calls the engine once per position, from several threads at the same time. the engine must therefore
 * keep its trace (and anything else it changes while evaluating) per thread - thread_local - and the order of the
 * positions is kept, so the data set is identical for any thread count:
 *
 *   MELTUNE_TRACE(inline thread_local MyTrace g_trace {};)
 *
 *   meltune::Dataset data(layout);
 *   meltune::traceBook("book.txt", {}, [](const meltune::BookLine& line, meltune::PositionSink& sink) {
 *       const auto board = parseFen(line.fen);
 *       if (!board) return false;                        // skipped and counted as invalid
 *       g_trace = {};
 *       const int eval = evaluate(*board);               // white's pov
 *       sink.add({ .mgFactor = phase, .egFactor = 1 - phase, .staticEval = eval }, meltune::flatTrace(g_trace));
 *       return true;
 *   }, data);
 */

#include "meltune/dataset.h"
#include "meltune/parallel.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace meltune {

/* one position of a book: the fen (without the result) and the game's result from white's pov */
struct BookLine {
    std::string_view fen;
    float result;
    float score = std::numeric_limits<float>::quiet_NaN(); /* white's pov in engine units, nan if the book has none */
};

namespace detail {

inline std::string_view trim(std::string_view s)
{
    const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && space(s.front())) {
        s.remove_prefix(1);
    }
    while (!s.empty() && space(s.back())) {
        s.remove_suffix(1);
    }

    return s;
}

inline std::optional<float> parseResult(std::string_view s)
{
    s = trim(s);
    if (s == "1.0" || s == "1" || s == "1-0" || s == "1.00") {
        return 1.0f;
    }
    if (s == "0.5" || s == "1/2-1/2" || s == "0.50" || s == "=") {
        return 0.5f;
    }
    if (s == "0.0" || s == "0" || s == "0-1" || s == "0.00") {
        return 0.0f;
    }

    return std::nullopt;
}

/* a whole number or decimal - the entire string must be the number */
inline std::optional<float> parseFloat(std::string_view s)
{
    s = trim(s);
    if (!s.empty() && s.front() == '+') {
        s.remove_prefix(1);
    }
    if (s.empty()) {
        return std::nullopt;
    }

    double value = 0.0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (ec != std::errc() || ptr != s.data() + s.size() || !std::isfinite(value)) {
        return std::nullopt;
    }

    return static_cast<float>(value);
}

}

/* parses one line of any supported format - nullopt for empty, comment or unrecognized lines */
inline std::optional<BookLine> parseBookLine(std::string_view line)
{
    line = detail::trim(line);
    if (line.empty() || line.front() == '#') {
        return std::nullopt;
    }

    /* fen | score | wdl */
    if (const size_t bar = line.find('|'); bar != std::string_view::npos) {
        const size_t bar2 = line.find('|', bar + 1);
        if (bar2 == std::string_view::npos) {
            return std::nullopt;
        }

        const auto score = detail::parseFloat(line.substr(bar + 1, bar2 - bar - 1));
        const auto result = detail::parseResult(line.substr(bar2 + 1));
        const auto fen = detail::trim(line.substr(0, bar));
        if (!score || !result || fen.empty()) {
            return std::nullopt;
        }

        return BookLine { fen, *result, *score };
    }

    /* <fen> [result] [score] */
    if (const size_t open = line.rfind('['); open != std::string_view::npos) {
        const size_t close = line.find(']', open);
        if (close == std::string_view::npos) {
            return std::nullopt;
        }

        const auto result = detail::parseResult(line.substr(open + 1, close - open - 1));
        const auto fen = detail::trim(line.substr(0, open));
        if (!result || fen.empty()) {
            return std::nullopt;
        }

        BookLine entry { fen, *result };
        const auto rest = detail::trim(line.substr(close + 1));
        if (!rest.empty()) {
            const auto score = detail::parseFloat(rest);
            if (!score) {
                return std::nullopt;
            }
            entry.score = *score;
        }

        return entry;
    }

    /* <fen> c9 "1-0"; or <fen> "1-0" */
    if (line.back() == ';') {
        line.remove_suffix(1);
        line = detail::trim(line);
    }

    if (line.size() >= 2 && line.back() == '"') {
        const size_t open = line.rfind('"', line.size() - 2);
        if (open == std::string_view::npos) {
            return std::nullopt;
        }

        const auto result = detail::parseResult(line.substr(open + 1, line.size() - open - 2));
        auto fen = detail::trim(line.substr(0, open));
        if (fen.ends_with(" c9") || fen == "c9") {
            fen = detail::trim(fen.substr(0, fen.size() - 2));
        }
        if (!result || fen.empty()) {
            return std::nullopt;
        }

        return BookLine { fen, *result };
    }

    return std::nullopt;
}

/* what the engine reports for a traced position - the result and score are taken from the book */
struct Evaluation {
    float mgFactor;
    float egFactor;
    float staticEval; /* white's pov in engine units - used to check the traces */
    float offset = 0.0f;
};

/* collects the traced positions of one thread */
class PositionSink {
public:
    explicit PositionSink(Dataset& data)
        : m_data(data)
    {
    }

    void add(const Evaluation& eval, std::span<const int16_t> trace, std::span<const GroupTrace> groups = {},
        std::span<const int16_t> complexity = {})
    {
        if (m_added) {
            throw std::runtime_error("meltune: a book position was added twice");
        }

        const PositionInfo info {
            .result = m_line->result,
            .score = m_line->score,
            .mgFactor = eval.mgFactor,
            .egFactor = eval.egFactor,
            .offset = eval.offset,
            .staticEval = eval.staticEval,
        };

        m_data.add(info, trace, groups, complexity);
        m_added = true;
    }

    /* used by traceBook: the book line the next add() belongs to */
    void start(const BookLine& line)
    {
        m_line = &line;
        m_added = false;
    }

    bool added() const
    {
        return m_added;
    }

private:
    Dataset& m_data;
    const BookLine* m_line {};
    bool m_added {};
};

/* the engine's side of tracing: trace the position and add it to the sink, or return false for an invalid position */
using TraceFunction = std::function<bool(const BookLine&, PositionSink&)>;

struct BookOptions {
    size_t maxPositions = std::numeric_limits<size_t>::max();
    size_t blockLines = 1 << 16; /* lines per thread and block - bounds the memory used for the text */
    bool progress = true;        /* print progress to stdout */
    size_t examples = 10;        /* invalid lines to print */
};

struct BookStats {
    size_t lines {};
    size_t positions {};
    size_t invalid {};          /* lines the parser or the engine rejected (blank and comment lines are not counted) */
    std::vector<std::string> invalidExamples;
    double seconds {};
};

namespace detail {

inline bool ignoredLine(std::string_view line)
{
    line = trim(line);
    return line.empty() || line.front() == '#';
}

}

/*
 * traces a book on all threads (see setThreads) and passes each traced block, in book order, to consume(part).
 * the parts together hold exactly the positions a single thread would produce, in the same order.
 */
template<typename Consume>
BookStats traceBookBlocks(const std::string& path, const BookOptions& options, const TraceFunction& trace, const Layout& layout, Consume&& consume)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("meltune: could not open " + path);
    }

    const auto start = std::chrono::steady_clock::now();
    const size_t threads = threadCount();
    const size_t blockLines = std::max<size_t>(options.blockLines, 1) * threads;

    BookStats stats;
    std::vector<std::string> lines;
    std::vector<Dataset> parts(threads, Dataset(layout));
    std::vector<size_t> invalid(threads);
    std::vector<std::vector<std::string>> examples(threads);
    std::vector<std::exception_ptr> errors(threads);
    size_t nextReport = 1'000'000;

    while (stats.positions < options.maxPositions) {
        lines.clear();
        std::string line;
        while (lines.size() < blockLines && std::getline(file, line)) {
            lines.push_back(std::move(line));
        }
        if (lines.empty()) {
            break;
        }
        stats.lines += lines.size();

        for (size_t t = 0; t < threads; t++) {
            parts[t] = Dataset(layout);
            invalid[t] = 0;
            examples[t].clear();
        }

        forEachChunk(0, lines.size(), [&](size_t thread, size_t first, size_t last) {
            try {
                PositionSink sink(parts[thread]);

                for (size_t i = first; i < last; i++) {
                    if (detail::ignoredLine(lines[i])) {
                        continue;
                    }

                    const auto entry = parseBookLine(lines[i]);
                    bool ok = false;
                    if (entry) {
                        sink.start(*entry);
                        ok = trace(*entry, sink);
                        if (ok != sink.added()) {
                            throw std::logic_error(ok ? "meltune: the trace function returned true without adding the position"
                                                      : "meltune: the trace function added the position and returned false");
                        }
                    }

                    if (!ok) {
                        if (examples[thread].size() < options.examples) {
                            examples[thread].push_back(lines[i]);
                        }
                        invalid[thread]++;
                    }
                }
            } catch (...) {
                errors[thread] = std::current_exception();
            }
        });

        for (auto& error : errors) {
            if (error) {
                std::rethrow_exception(std::exchange(error, nullptr));
            }
        }

        for (size_t t = 0; t < threads; t++) {
            stats.invalid += invalid[t];
            for (auto& example : examples[t]) {
                if (stats.invalidExamples.size() < options.examples) {
                    stats.invalidExamples.push_back(std::move(example));
                }
            }

            auto& part = parts[t];
            const size_t room = options.maxPositions - stats.positions;
            if (part.size() > room) {
                part.splitOff(room); /* keep the first 'room' positions */
            }
            stats.positions += part.size();
            if (part.size() > 0) {
                consume(part);
            }
            if (stats.positions >= options.maxPositions) {
                break;
            }
        }

        if (options.progress && stats.positions >= nextReport) {
            std::printf("traced %zu positions..\n", stats.positions);
            std::fflush(stdout);
            nextReport = (stats.positions / 1'000'000 + 1) * 1'000'000;
        }
    }

    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return stats;
}

/* traces a book into a data set (appended in book order) */
inline BookStats traceBook(const std::string& path, const BookOptions& options, const TraceFunction& trace, Dataset& data)
{
    return traceBookBlocks(path, options, trace, data.layout, [&](const Dataset& part) { data.append(part); });
}

/* traces a book into a .mlt file - memory stays bounded by one block, so books of any size can be exported */
inline BookStats exportBook(const std::string& path, const BookOptions& options, const TraceFunction& trace, TraceWriter& writer, const Layout& layout)
{
    return traceBookBlocks(path, options, trace, layout, [&](const Dataset& part) { writer.addFrom(part); });
}

}
