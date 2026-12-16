#pragma once

/*
 * meltune - tuning through the engine itself
 *
 * an engine built with tracing answers one extra command in its uci loop. the meltune binary then traces a book
 * with the engine and tunes it, so the engine needs no tuner binary of its own:
 *
 *   // in the uci loop of a tracing build - the same EngineTuner that runTuner takes
 *   if (meltune::handleUciCommand(line, s_tuner)) {
 *       continue;
 *   }
 *
 *   meltune tune --engine ./my-engine [book] [options]
 *
 * the command:
 *
 *   meltune export [book] <out.mlt>
 *
 * traces the book (the engine's default book when it's left out) into out.mlt, and writes out.mlt.engine with
 * what the binary needs to tune like the engine's own tuner would: the source file to write, its template and
 * the engine's default arguments. paths with spaces are quoted: meltune export "my book.txt" out.mlt
 *
 * the engine answers 'meltune exported <positions>' or 'meltune error <message>'.
 */

#include "meltune/engine.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace meltune {

namespace detail {

/* splits a command line on spaces - "double quotes" keep spaces, \" and \\ are escapes inside them */
inline std::vector<std::string> splitCommand(std::string_view line)
{
    std::vector<std::string> out;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) {
            i++;
        }
        if (i >= line.size()) {
            break;
        }

        std::string word;
        if (line[i] == '"') {
            i++;
            while (i < line.size() && line[i] != '"') {
                if (line[i] == '\\' && i + 1 < line.size()) {
                    i++;
                }
                word += line[i++];
            }
            if (i >= line.size()) {
                throw std::invalid_argument("unbalanced quotes");
            }
            i++;
        } else {
            while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '\n') {
                word += line[i++];
            }
        }
        out.push_back(std::move(word));
    }

    return out;
}

/* quotes a path for splitCommand */
inline std::string quoteCommandWord(std::string_view word)
{
    std::string out = "\"";
    for (const char c : word) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += c;
    }
    return out + "\"";
}

inline std::string escapeLine(std::string_view s)
{
    std::string out;
    for (const char c : s) {
        switch (c) {
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out += c;
        }
    }
    return out;
}

inline std::string unescapeLine(std::string_view s)
{
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] != '\\' || i + 1 == s.size()) {
            out += s[i];
            continue;
        }
        switch (s[++i]) {
        case 'n':
            out += '\n';
            break;
        case 'r':
            out += '\r';
            break;
        case 't':
            out += '\t';
            break;
        default:
            out += s[i];
        }
    }
    return out;
}

constexpr std::string_view s_engineMagic = "meltune-engine 1";

}

/* what the binary needs from the engine to tune like runTuner would - written next to the exported traces */
inline std::string describeEngine(const EngineTuner& engine)
{
    using detail::escapeLine;
    std::ostringstream out;
    out << detail::s_engineMagic << "\n";
    out << "name " << escapeLine(engine.name) << "\n";
    out << "title " << escapeLine(engine.title) << "\n";
    out << "output " << escapeLine(engine.output) << "\n";
    for (const auto& arg : engine.defaultArgs) {
        out << "arg " << escapeLine(arg) << "\n";
    }
    out << "header.prologue " << escapeLine(engine.header.prologue) << "\n";
    out << "header.tableBegin " << escapeLine(engine.header.tableBegin) << "\n";
    out << "header.entry " << escapeLine(engine.header.entry) << "\n";
    out << "header.tableEnd " << escapeLine(engine.header.tableEnd) << "\n";
    out << "header.epilogue " << escapeLine(engine.header.epilogue) << "\n";
    out << "header.lineBreak " << escapeLine(engine.header.lineBreak) << "\n";
    out << "header.entriesPerLine " << engine.header.entriesPerLine << "\n";
    out << "header.decimals " << engine.header.decimals << "\n";
    return out.str();
}

/* the engine as describeEngine wrote it - without layout and trace, which live in the engine */
inline EngineTuner parseEngineDescription(const std::string& text)
{
    std::istringstream in(text);
    std::string line;
    if (!std::getline(in, line) || line != detail::s_engineMagic) {
        throw std::runtime_error("meltune: not an engine description");
    }

    EngineTuner engine;
    while (std::getline(in, line)) {
        const size_t space = line.find(' ');
        const std::string key = line.substr(0, space);
        const std::string value = space == std::string::npos ? std::string() : detail::unescapeLine(std::string_view(line).substr(space + 1));

        if (key == "name") {
            engine.name = value;
        } else if (key == "title") {
            engine.title = value;
        } else if (key == "output") {
            engine.output = value;
        } else if (key == "arg") {
            engine.defaultArgs.push_back(value);
        } else if (key == "header.prologue") {
            engine.header.prologue = value;
        } else if (key == "header.tableBegin") {
            engine.header.tableBegin = value;
        } else if (key == "header.entry") {
            engine.header.entry = value;
        } else if (key == "header.tableEnd") {
            engine.header.tableEnd = value;
        } else if (key == "header.epilogue") {
            engine.header.epilogue = value;
        } else if (key == "header.lineBreak") {
            engine.header.lineBreak = value;
        } else if (key == "header.entriesPerLine") {
            engine.header.entriesPerLine = std::stoul(value);
        } else if (key == "header.decimals") {
            engine.header.decimals = std::stoi(value);
        }
        /* unknown keys are from a newer meltune - skipped */
    }

    return engine;
}

/* the path of the engine description written next to the traces */
inline std::string engineDescriptionPath(const std::string& traces)
{
    return traces + ".engine";
}

/*
 * handles the meltune commands of a uci loop - returns false for any other line, which the engine then handles as usual.
 * answers on stdout (or the given stream) so the meltune binary can read it.
 */
inline bool handleUciCommand(std::string_view line, const EngineTuner& engine, std::FILE* out = stdout)
{
    std::vector<std::string> words;
    try {
        words = detail::splitCommand(line);
    } catch (const std::exception&) {
        return false;
    }

    if (words.empty() || words[0] != "meltune") {
        return false;
    }

    try {
        if (words.size() < 2 || words[1] != "export" || words.size() > 4) {
            throw std::invalid_argument("usage: meltune export [book] <out.mlt>");
        }

        const std::string book = words.size() == 4 ? words[2] : engine.defaultBook;
        const std::string path = words.back();
        if (book.empty()) {
            throw std::invalid_argument("no book given and the engine has no default book");
        }

        const Layout layout = engine.layout();
        size_t positions = 0;
        {
            TraceWriter writer(path, layout);
            exportBook(book, { .progress = false }, engine.trace, writer, layout);
            positions = writer.count();
        }

        std::ofstream description(engineDescriptionPath(path), std::ios::trunc);
        description << describeEngine(engine);
        if (!description) {
            throw std::runtime_error("could not write " + engineDescriptionPath(path));
        }

        std::fprintf(out, "meltune exported %zu\n", positions);
    } catch (const std::exception& e) {
        std::fprintf(out, "meltune error %s\n", e.what());
    }

    std::fflush(out);
    return true;
}

}
