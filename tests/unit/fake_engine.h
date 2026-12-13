#pragma once

/*
 * a fake engine for the book tests: its "fen" spells out the traces, so any data set can be written as a book
 * and traced back. a line looks like
 *
 *   pos <mgFactor> <egFactor> <staticEval> <offset> L 0:2 7:-1 G 0 1 4:3 G 0 -1 5:1 C 2:1 [1.0] 37
 *
 * L starts the linear trace, G <group> <sign> a group instance and C the complexity trace, followed by index:weight
 * pairs. lines whose fen starts with "bad" are rejected like an illegal position.
 */

#include "compare.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace test {

inline std::string fakeFen(const meltune::Dataset& data, size_t i)
{
    std::ostringstream out;
    out.precision(9);
    out << "pos " << data.mgFactor[i] << ' ' << data.egFactor[i] << ' ' << data.staticEval[i] << ' ' << data.offset[i] << " L";
    for (const auto& c : data.coefficientsOf(i)) {
        out << ' ' << c.index << ':' << c.weight;
    }
    for (const auto& instance : data.instancesOf(i)) {
        out << " G " << instance.group << ' ' << static_cast<int>(instance.sign);
        for (const auto& c : data.coefficientsOf(instance)) {
            out << ' ' << c.index << ':' << c.weight;
        }
    }
    if (data.hasComplexity()) {
        out << " C";
        for (const auto& c : data.complexityOf(i)) {
            out << ' ' << c.index << ':' << c.weight;
        }
    }

    return out.str();
}

/* the data set as a book in the "<fen> [result] [score]" format */
inline void writeFakeBook(const std::string& path, const meltune::Dataset& data)
{
    std::ofstream out(path);
    out.precision(9);
    for (size_t i = 0; i < data.size(); i++) {
        out << fakeFen(data, i) << " [" << (data.result[i] > 0.75f ? "1.0" : data.result[i] > 0.25f ? "0.5" : "0.0") << ']';
        if (!std::isnan(data.score[i])) {
            out << ' ' << data.score[i];
        }
        out << '\n';
    }
}

/* traces a fake fen - thread_local buffers, as a real engine keeps its trace per thread */
inline bool fakeTrace(const meltune::BookLine& line, meltune::PositionSink& sink, size_t parameters)
{
    thread_local std::vector<int16_t> linear;
    thread_local std::vector<int16_t> complexity;
    thread_local std::vector<std::vector<int16_t>> kings;
    thread_local std::vector<meltune::GroupTrace> groups;

    std::istringstream in { std::string(line.fen) };
    std::string word;
    if (!(in >> word) || word != "pos") {
        return false;
    }

    meltune::Evaluation eval {};
    in >> eval.mgFactor >> eval.egFactor >> eval.staticEval >> eval.offset;

    linear.assign(parameters, 0);
    complexity.assign(parameters, 0);
    kings.clear();
    std::vector<std::pair<uint16_t, int8_t>> instances;
    bool hasComplexity = false;
    std::vector<int16_t>* current = &linear;

    while (in >> word) {
        if (word == "L") {
            current = &linear;
        } else if (word == "C") {
            current = &complexity;
            hasComplexity = true;
        } else if (word == "G") {
            int group = 0, sign = 0;
            in >> group >> sign;
            instances.emplace_back(static_cast<uint16_t>(group), static_cast<int8_t>(sign));
            current = &kings.emplace_back(parameters, 0);
        } else {
            const size_t colon = word.find(':');
            (*current)[std::stoul(word.substr(0, colon))] = static_cast<int16_t>(std::stoi(word.substr(colon + 1)));
        }
    }

    groups.clear();
    for (size_t k = 0; k < instances.size(); k++) {
        groups.push_back({ instances[k].first, instances[k].second, kings[k] });
    }

    sink.add(eval, linear, groups, hasComplexity ? std::span<const int16_t>(complexity) : std::span<const int16_t> {});
    return true;
}

inline meltune::TraceFunction fakeEngine(size_t parameters)
{
    return [parameters](const meltune::BookLine& line, meltune::PositionSink& sink) { return fakeTrace(line, sink, parameters); };
}

}
