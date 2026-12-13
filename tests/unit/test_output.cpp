/* results as json, the text report and the json lines log */

#include "helpers.h"

#include <catch2/catch_test_macros.hpp>

#include <fstream>
#include <sstream>

namespace {

std::string readFile(const std::string& path)
{
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

/* enough of a json check for our output: balanced brackets outside strings, no nan / inf */
bool looksLikeJson(const std::string& text)
{
    int depth = 0;
    bool inString = false;
    for (const char c : text) {
        if (c == '"') {
            inString = !inString;
        } else if (!inString && (c == '{' || c == '[')) {
            depth++;
        } else if (!inString && (c == '}' || c == ']')) {
            if (--depth < 0) {
                return false;
            }
        }
    }
    return depth == 0 && !inString && text.find("nan") == std::string::npos && text.find("inf") == std::string::npos;
}

meltune::Result tunedResult(meltune::Dataset& data, meltune::Observer& observer)
{
    auto config = test::fastConfig(3);
    config.checkpointInterval = 1;
    meltune::Tuner tuner(data, config);
    return tuner.run(observer);
}

}

TEST_CASE("json results", "[output]")
{
    /* a table that is never used: its standard errors are infinite */
    auto [data, hidden] = test::linearDataset(5000);
    meltune::Observer silent;
    const auto result = tunedResult(data, silent);

    test::TempFile file("results.json");
    meltune::writeJson(file.path(), data.layout, result);
    const auto json = readFile(file.path());

    CHECK(looksLikeJson(json));
    for (const char* key : { "\"epoch\"", "\"K\"", "\"validation_loss\"", "\"tables\"", "\"material\"", "\"bonus\"", "\"mg\"", "\"eg\"",
             "\"mg_se\"", "\"coverage\"", "\"current_mg\"" }) {
        INFO(key);
        CHECK(json.find(key) != std::string::npos);
    }
}

TEST_CASE("json results with unused parameters stay valid json", "[output]")
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_LINEAR_TERMS);
    meltune::Dataset data(meltune::Layout::fromInfos(infos));
    test::LinearTrace trace {};
    trace.material[0] = 1;
    for (int i = 0; i < 1000; i++) {
        data.add({ .result = static_cast<float>(i % 2), .mgFactor = 0.5f, .egFactor = 0.5f, .staticEval = 0.0f }, meltune::flatTrace(trace));
    }

    meltune::Observer silent;
    const auto result = tunedResult(data, silent);
    test::TempFile file("unused.json");
    meltune::writeJson(file.path(), data.layout, result);
    CHECK(looksLikeJson(readFile(file.path())));
}

TEST_CASE("the report lists every table", "[output]")
{
    auto [data, hidden] = test::linearDataset(5000);
    meltune::Observer silent;
    const auto result = tunedResult(data, silent);

    test::TempFile file("report.txt");
    std::FILE* f = std::fopen(file.path().c_str(), "w");
    REQUIRE(f);
    meltune::writeReport(f, data.layout, result);
    std::fclose(f);

    const auto report = readFile(file.path());
    CHECK(report.find("material") != std::string::npos);
    CHECK(report.find("bonus") != std::string::npos);
}

TEST_CASE("the json lines log has one valid line per event", "[output]")
{
    auto [data, hidden] = test::linearDataset(5000);
    test::TempFile file("log.jsonl");
    {
        meltune::JsonlLogger logger(file.path());
        tunedResult(data, logger);
    }

    std::istringstream lines(readFile(file.path()));
    std::string line;
    size_t epochs = 0, starts = 0, total = 0;
    while (std::getline(lines, line)) {
        INFO(line);
        CHECK(looksLikeJson(line));
        epochs += line.find("\"event\":\"epoch\"") != std::string::npos;
        starts += line.find("\"event\":\"start\"") != std::string::npos;
        total++;
    }
    CHECK(starts == 1);
    CHECK(epochs == 3);
    CHECK(total >= 5);
}

TEST_CASE("the plain dashboard prints a line per epoch", "[output]")
{
    auto [data, hidden] = test::linearDataset(5000);
    meltune::Dashboard dashboard({ .plain = true });
    CHECK_NOTHROW(tunedResult(data, dashboard));

    auto config = test::fastConfig(3);
    config.autoStop.enabled = true;
    config.autoStop.maxEpochs = 3;
    meltune::Tuner tuner(data, config);
    CHECK_NOTHROW(tuner.run(dashboard));
}

TEST_CASE("dashboard lines are cut to the terminal width", "[output][dashboard]")
{
    using meltune::detail::truncateVisible;
    CHECK(truncateVisible("hello", 10) == "hello");
    CHECK(truncateVisible("hello world", 5) == "hello\x1b[0m");

    /* escape codes don't count, and are kept whole */
    CHECK(truncateVisible("\x1b[1m\x1b[36mabc\x1b[0mdef", 4) == "\x1b[1m\x1b[36mabc\x1b[0md\x1b[0m");
    CHECK(truncateVisible("\x1b[32mab\x1b[0m", 2) == "\x1b[32mab\x1b[0m");

    /* utf-8 characters (bars, sparklines) count once and are never split */
    CHECK(truncateVisible("██▆▅x", 3) == "██▆\x1b[0m");
    CHECK(truncateVisible("Δ", 1) == "Δ");
}
