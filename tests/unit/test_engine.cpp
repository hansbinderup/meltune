/* runTuner: the complete engine tuner, driven like a command line */

#include "fake_engine.h"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>

namespace {

int run(const meltune::EngineTuner& engine, std::vector<std::string> args)
{
    args.insert(args.begin(), engine.name);
    std::vector<char*> argv;
    for (auto& a : args) {
        argv.push_back(a.data());
    }
    return meltune::runTuner(engine, static_cast<int>(argv.size()), argv.data());
}

std::string readFile(const std::string& path)
{
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

}

TEST_CASE("an engine tuner traces, tunes and writes its source file", "[engine]")
{
    auto [data, hidden] = test::linearDataset(3000);
    test::TempFile book("engine-book.txt");
    test::TempFile output("engine-tuned.h");
    test::TempFile json("engine-results.json");
    test::TempFile traced("engine-traced.mlt");
    test::writeFakeBook(book.path(), data);

    bool defaultsApplied = false;
    meltune::EngineTuner engine {
        .name = "fake-tuner",
        .title = "FAKE TUNER",
        .defaultBook = book.path(),
        .layout = [layout = data.layout] { return layout; },
        .trace = test::fakeEngine(data.parameters()),
        .output = output.path(),
        .header = { .prologue = "// K {k}\n", .epilogue = "// end\n" },
        .defaults = [&](meltune::Options& o) {
            o.config.K = 1.0;
            defaultsApplied = true;
        },
    };

    const std::vector<std::string> quick { "--epochs", "3", "--plain", "--checkpoint", "1", "--threads", "3" };
    const auto with = [&](std::vector<std::string> args) {
        args.insert(args.end(), quick.begin(), quick.end());
        return args;
    };

    SECTION("tune the default book")
    {
        REQUIRE(run(engine, with({ "--json", json.path() })) == 0);
        CHECK(defaultsApplied);

        const auto text = readFile(output.path());
        CHECK(text.starts_with("// K 1.0000\n    .material = { TermScore("));
        CHECK(text.find("    .bonus = { ") != std::string::npos);
        CHECK(text.ends_with("// end\n"));
        CHECK(std::filesystem::exists(json.path()));
    }

    SECTION("--output overrides the engine's file")
    {
        test::TempFile other("engine-other.h");
        REQUIRE(run(engine, with({ book.path(), "--output", other.path() })) == 0);
        CHECK(std::filesystem::exists(other.path()));
        CHECK_FALSE(std::filesystem::exists(output.path()));
    }

    SECTION("export, then tune and inspect the traced file")
    {
        REQUIRE(run(engine, with({ "export", traced.path() })) == 0);
        const auto loaded = meltune::Dataset::load(traced.path());
        test::requireSamePositions(data, loaded);

        REQUIRE(run(engine, with({ traced.path() })) == 0);
        CHECK(std::filesystem::exists(output.path()));
        CHECK(run(engine, with({ "info", traced.path() })) == 0);
        CHECK(run(engine, with({ "info" })) == 0);
    }

    SECTION("bad command lines fail")
    {
        CHECK(run(engine, { "help" }) == 0);
        CHECK(run(engine, with({ "--bogus", "1" })) == 1);
        CHECK(run(engine, with({ "a", "b" })) == 1);
        CHECK(run(engine, with({ "export" })) == 1);
        CHECK(run(engine, with({ "/nonexistent/book.txt" })) == 1);
        CHECK(run(engine, { "--epochs", "x" }) == 1);
    }

    meltune::setThreads(0);
}
