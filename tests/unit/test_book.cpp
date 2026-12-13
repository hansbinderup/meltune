/* books: the text formats, tracing on all threads in book order, limits, invalid lines and export */

#include "fake_engine.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <fstream>
#include <stdexcept>

namespace {

meltune::BookLine parsed(std::string_view line)
{
    const auto entry = meltune::parseBookLine(line);
    REQUIRE(entry.has_value());
    return *entry;
}

std::vector<uint8_t> readBytes(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
}

/* the group data set plus complexity, so every part of a position goes through the book */
meltune::Dataset fullDataset(size_t positions)
{
    auto [data, hidden] = test::groupDataset(positions);
    data.layout.complexity.eg.enabled = true;

    meltune::Dataset full(data.layout);
    std::vector<int16_t> complexity(data.parameters(), 0);
    for (size_t i = 0; i < data.size(); i++) {
        meltune::Dataset one(data.layout);
        one.addFrom(data, i);
        complexity.assign(data.parameters(), 0);
        complexity[i % data.parameters()] = static_cast<int16_t>(i % 5);

        std::vector<std::vector<int16_t>> dense;
        std::vector<meltune::GroupTrace> groups;
        for (const auto& instance : data.instancesOf(i)) {
            auto& d = dense.emplace_back(data.parameters(), 0);
            for (const auto& c : data.coefficientsOf(instance)) {
                d[c.index] = c.weight;
            }
        }
        size_t k = 0;
        for (const auto& instance : data.instancesOf(i)) {
            groups.push_back({ instance.group, instance.sign, dense[k++] });
        }

        std::vector<int16_t> linear(data.parameters(), 0);
        for (const auto& c : data.coefficientsOf(i)) {
            linear[c.index] = c.weight;
        }

        auto info = data.info(i);
        if (i % 3 == 0) {
            info.score = static_cast<float>(i) * 1.5f - 40.0f;
        }
        full.add(info, linear, groups, complexity);
    }

    return full;
}

}

TEST_CASE("book lines in every supported format", "[book]")
{
    SECTION("results in brackets")
    {
        const auto line = parsed("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 [1.0]");
        CHECK(line.fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        CHECK(line.result == 1.0f);
        CHECK(std::isnan(line.score));

        CHECK(parsed("8/8/8/8/8/8/8/K6k w - - [0.5]").result == 0.5f);
        CHECK(parsed("8/8/8/8/8/8/8/K6k w - - [0]").result == 0.0f);
        CHECK(parsed("8/8/8/8/8/8/8/K6k w - - [1]\r").result == 1.0f);
    }

    SECTION("results in brackets with a score")
    {
        const auto line = parsed("8/8/8/8/8/8/8/K6k b - - 3 40 [0.0] -137");
        CHECK(line.fen == "8/8/8/8/8/8/8/K6k b - - 3 40");
        CHECK(line.result == 0.0f);
        CHECK(line.score == -137.0f);
        CHECK(parsed("8/8/8/8/8/8/8/K6k w - - [0.5] +12.5").score == 12.5f);
    }

    SECTION("epd")
    {
        const auto line = parsed("8/8/8/8/8/8/8/K6k w - - c9 \"1/2-1/2\";");
        CHECK(line.fen == "8/8/8/8/8/8/8/K6k w - -");
        CHECK(line.result == 0.5f);
        CHECK(parsed("8/8/8/8/8/8/8/K6k w - - c9 \"0-1\";").result == 0.0f);
        CHECK(parsed("8/8/8/8/8/8/8/K6k w - - 0 1 \"1-0\"").result == 1.0f);
    }

    SECTION("fen | score | wdl")
    {
        const auto line = parsed("8/8/8/8/8/8/8/K6k w - - 0 1 | -25 | 0.0");
        CHECK(line.fen == "8/8/8/8/8/8/8/K6k w - - 0 1");
        CHECK(line.score == -25.0f);
        CHECK(line.result == 0.0f);
    }

    SECTION("lines that are not positions")
    {
        for (const auto* line : { "", "   ", "# comment", "8/8/8/8/8/8/8/K6k w - -", "8/8/8/8/8/8/8/K6k w - - [2.0]",
                 "8/8/8/8/8/8/8/K6k w - - [1.0] abc", "[1.0]", "8/8/8/8/8/8/8/K6k w - - c9 \"maybe\";", "8/8/8/8/8/8/8/K6k | 12",
                 "8/8/8/8/8/8/8/K6k | x | 1.0", "8/8/8/8/8/8/8/K6k w - - [1.0" }) {
            INFO(line);
            CHECK_FALSE(meltune::parseBookLine(line).has_value());
        }
    }
}

TEST_CASE("data sets can be appended", "[book][dataset]")
{
    const auto data = fullDataset(300);

    meltune::Dataset copied(data.layout);
    for (size_t i = 0; i < data.size(); i++) {
        copied.addFrom(data, i);
    }

    meltune::Dataset first(data.layout), second(data.layout);
    for (size_t i = 0; i < data.size(); i++) {
        (i < 120 ? first : second).addFrom(data, i);
    }

    meltune::Dataset appended(data.layout);
    appended.append(first);
    appended.append(meltune::Dataset(data.layout));
    appended.append(second);

    test::requireSamePositions(copied, appended);
    test::requireSamePositions(data, appended);

    auto [other, hidden] = test::linearDataset(10);
    CHECK_THROWS_AS(appended.append(other), std::runtime_error);
}

TEST_CASE("tracing a book gives the same data on any number of threads", "[book][parallel]")
{
    const auto data = fullDataset(2000);
    test::TempFile book("book.txt");
    test::writeFakeBook(book.path(), data);

    for (const size_t threads : { 1, 3, 8 }) {
        for (const size_t blockLines : { 7, 100000 }) {
            INFO("threads " << threads << ", lines per block " << blockLines);
            meltune::setThreads(threads);

            meltune::Dataset traced(data.layout);
            const auto stats = meltune::traceBook(book.path(), { .blockLines = blockLines, .progress = false }, test::fakeEngine(data.parameters()), traced);

            CHECK(stats.lines == data.size());
            CHECK(stats.positions == data.size());
            CHECK(stats.invalid == 0);
            test::requireSamePositions(data, traced);
        }
    }

    meltune::setThreads(0);
}

TEST_CASE("tracing stops after the first positions of the book", "[book]")
{
    const auto data = fullDataset(500);
    test::TempFile book("limit.txt");
    test::writeFakeBook(book.path(), data);

    meltune::setThreads(4);
    for (const size_t limit : { 1, 9, 137, 499, 500, 10000 }) {
        INFO("limit " << limit);
        meltune::Dataset traced(data.layout);
        const auto stats = meltune::traceBook(book.path(), { .maxPositions = limit, .blockLines = 10, .progress = false }, test::fakeEngine(data.parameters()), traced);

        const size_t expected = std::min<size_t>(limit, data.size());
        REQUIRE(stats.positions == expected);

        meltune::Dataset head(data.layout);
        for (size_t i = 0; i < expected; i++) {
            head.addFrom(data, i);
        }
        test::requireSamePositions(head, traced);
    }
    meltune::setThreads(0);
}

TEST_CASE("invalid lines are counted and skipped", "[book]")
{
    const auto data = fullDataset(50);
    test::TempFile book("invalid.txt");
    {
        std::ofstream out(book.path());
        out.precision(9);
        out << "# a comment\n\n";
        for (size_t i = 0; i < data.size(); i++) {
            out << test::fakeFen(data, i) << " [" << (data.result[i] > 0.75f ? "1.0" : data.result[i] > 0.25f ? "0.5" : "0.0") << "]";
            if (!std::isnan(data.score[i])) {
                out << ' ' << data.score[i];
            }
            out << '\n';
            if (i % 10 == 0) {
                out << "bad position [1.0]\n"; /* rejected by the engine */
                out << "no result at all\n";   /* rejected by the parser */
            }
        }
    }

    meltune::setThreads(3);
    meltune::Dataset traced(data.layout);
    const auto stats = meltune::traceBook(book.path(), { .blockLines = 4, .progress = false, .examples = 3 }, test::fakeEngine(data.parameters()), traced);
    meltune::setThreads(0);

    CHECK(stats.positions == data.size());
    CHECK(stats.invalid == 10);
    REQUIRE(stats.invalidExamples.size() == 3);
    CHECK(stats.invalidExamples[0] == "bad position [1.0]");
    CHECK(stats.invalidExamples[1] == "no result at all");
    test::requireSamePositions(data, traced);
}

TEST_CASE("engine errors reach the caller", "[book]")
{
    const auto data = fullDataset(100);
    test::TempFile book("errors.txt");
    test::writeFakeBook(book.path(), data);
    meltune::setThreads(4);

    meltune::Dataset traced(data.layout);
    const meltune::TraceFunction throwing = [](const meltune::BookLine&, meltune::PositionSink&) -> bool { throw std::runtime_error("boom"); };
    CHECK_THROWS_WITH(meltune::traceBook(book.path(), { .progress = false }, throwing, traced), "boom");

    const meltune::TraceFunction forgetful = [](const meltune::BookLine&, meltune::PositionSink&) { return true; };
    CHECK_THROWS_AS(meltune::traceBook(book.path(), { .progress = false }, forgetful, traced), std::logic_error);

    CHECK_THROWS(meltune::traceBook("/nonexistent/book.txt", { .progress = false }, test::fakeEngine(data.parameters()), traced));
    meltune::setThreads(0);
}

TEST_CASE("exporting a book writes the same file as saving the traced data", "[book][file]")
{
    const auto data = fullDataset(700);
    test::TempFile book("export.txt");
    test::TempFile saved("export-saved.mlt");
    test::TempFile exported("export-streamed.mlt");
    test::writeFakeBook(book.path(), data);
    data.save(saved.path());

    meltune::setThreads(5);
    {
        meltune::TraceWriter writer(exported.path(), data.layout);
        const auto stats = meltune::exportBook(book.path(), { .blockLines = 13, .progress = false }, test::fakeEngine(data.parameters()), writer, data.layout);
        CHECK(stats.positions == data.size());
        CHECK(writer.count() == data.size());
    }
    meltune::setThreads(0);

    CHECK(readBytes(saved.path()) == readBytes(exported.path()));
}
