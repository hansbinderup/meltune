#pragma once

/*
 * meltune - writes tuned values as source code (eg. the engine's tuned_terms.h)
 *
 * the format is a set of templates with {placeholders}. {{ and }} are literal braces.
 *
 *   prologue / epilogue   {date} {time} {k} {epoch} {train_loss} {validation_loss} {lr} {positions}
 *   tableBegin / tableEnd {name} {size}
 *   entry                 {name} {index} {mg} {eg}
 *
 * the defaults write one line per table:
 *
 *       .psqtPawns = { TermScore(0, 0), TermScore(-12, 34), ... },
 *
 * the file is written to a temporary file and renamed, so an interrupted run never leaves half a file behind.
 */

#include "meltune/dataset.h"
#include "meltune/tuner.h"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace meltune {

struct HeaderFormat {
    std::string prologue {};
    std::string tableBegin = "    .{name} = {{ ";
    std::string entry = "TermScore({mg}, {eg}), ";
    std::string tableEnd = "}},\n";
    std::string epilogue {};

    size_t entriesPerLine = 0;               /* 0 = all entries of a table on one line */
    std::string lineBreak = "\n        ";    /* between lines when entriesPerLine > 0 */
    int decimals = 0;                        /* 0 = values rounded to integers, as the engine uses them */
};

/* metadata of a run, available in the prologue and epilogue */
struct HeaderInfo {
    double learningRate = 0.0;
    size_t positions = 0;
};

using Placeholders = std::map<std::string, std::string, std::less<>>;

/* replaces {key} with its value - throws on unknown keys or unbalanced braces */
inline std::string expandTemplate(std::string_view text, const Placeholders& values)
{
    std::string out;
    out.reserve(text.size());

    for (size_t i = 0; i < text.size(); i++) {
        const char c = text[i];
        if (c == '{' && i + 1 < text.size() && text[i + 1] == '{') {
            out += '{';
            i++;
        } else if (c == '}' && i + 1 < text.size() && text[i + 1] == '}') {
            out += '}';
            i++;
        } else if (c == '{') {
            const size_t close = text.find('}', i);
            if (close == std::string_view::npos) {
                throw std::invalid_argument("meltune: unclosed { in template");
            }

            const auto key = text.substr(i + 1, close - i - 1);
            const auto it = values.find(key);
            if (it == values.end()) {
                throw std::invalid_argument("meltune: unknown placeholder {" + std::string(key) + "}");
            }

            out += it->second;
            i = close;
        } else if (c == '}') {
            throw std::invalid_argument("meltune: unmatched } in template (use }})");
        } else {
            out += c;
        }
    }

    return out;
}

namespace detail {

inline std::string formatValue(double value, int decimals)
{
    if (decimals <= 0) {
        /* + 0.0 turns -0 into 0 */
        return std::to_string(static_cast<long long>(std::llround(value + 0.0)));
    }

    char buf[64];
    const double scale = std::pow(10.0, decimals);
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, std::round(value * scale) / scale + 0.0);
    return buf;
}

inline std::string formatDouble(const char* format, double value)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), format, value);
    return buf;
}

}

/* the source code for the given parameters */
inline std::string formatHeader(const HeaderFormat& format, const Layout& layout, const Result& result, const HeaderInfo& info = {})
{
    const std::time_t now = std::time(nullptr);
    std::tm tm {};
    localtime_r(&now, &tm);
    char date[32], time[16];
    std::strftime(date, sizeof(date), "%Y-%m-%d", &tm);
    std::strftime(time, sizeof(time), "%H:%M", &tm);

    const Placeholders meta {
        { "date", date },
        { "time", time },
        { "k", detail::formatDouble("%.4f", result.K) },
        { "epoch", std::to_string(result.epoch) },
        { "train_loss", detail::formatDouble("%.8f", result.trainLoss) },
        { "validation_loss", detail::formatDouble("%.8f", result.validationLoss) },
        { "lr", detail::formatDouble("%g", info.learningRate) },
        { "positions", std::to_string(info.positions) },
    };

    std::string out = expandTemplate(format.prologue, meta);

    const size_t P = layout.parameters();
    for (const auto& table : layout.tables) {
        Placeholders values { { "name", table.name }, { "size", std::to_string(table.size) } };
        out += expandTemplate(format.tableBegin, values);

        for (uint32_t k = 0; k < table.size; k++) {
            if (format.entriesPerLine > 0 && k > 0 && k % format.entriesPerLine == 0) {
                out += format.lineBreak;
            }

            values["index"] = std::to_string(k);
            values["mg"] = detail::formatValue(result.params[table.offset + k], format.decimals);
            values["eg"] = detail::formatValue(result.params[P + table.offset + k], format.decimals);
            out += expandTemplate(format.entry, values);
        }

        values.erase("index");
        values.erase("mg");
        values.erase("eg");
        out += expandTemplate(format.tableEnd, values);
    }

    out += expandTemplate(format.epilogue, meta);
    return out;
}

/* writes the source code to path (via a temporary file and a rename) */
inline void writeHeader(const std::string& path, const HeaderFormat& format, const Layout& layout, const Result& result, const HeaderInfo& info = {})
{
    const std::string text = formatHeader(format, layout, result, info);
    const std::string temporary = path + ".tmp";

    {
        const auto f = detail::openFile(temporary, "wb");
        if (std::fwrite(text.data(), 1, text.size(), f.get()) != text.size()) {
            throw std::runtime_error("meltune: could not write " + temporary);
        }
    }

    std::filesystem::rename(temporary, path);
}

}
