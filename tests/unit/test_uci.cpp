#include "fake_engine.h"
#include "helpers.h"

#include "meltune/uci.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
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

/* runs one command through the handler and returns its answer */
std::pair<bool, std::string> handle(std::string_view line, const meltune::EngineTuner& engine)
{
    std::FILE* out = std::tmpfile();
    const bool handled = meltune::handleUciCommand(line, engine, out);
    std::rewind(out);
    std::string answer;
    char buffer[256];
    while (std::fgets(buffer, sizeof(buffer), out)) {
        answer += buffer;
    }
    std::fclose(out);
    return { handled, answer };
}

}

TEST_CASE("command lines are split with quotes", "[uci]")
{
    using meltune::detail::splitCommand;
    CHECK(splitCommand("meltune export  book.txt\tout.mlt\r\n") == std::vector<std::string> { "meltune", "export", "book.txt", "out.mlt" });
    CHECK(splitCommand(R"(meltune export "my book.txt" "a \"b\" \\c")") == std::vector<std::string> { "meltune", "export", "my book.txt", R"(a "b" \c)" });
    CHECK(splitCommand(meltune::detail::quoteCommandWord(R"(odd "path" \ here)"))[0] == R"(odd "path" \ here)");
    CHECK_THROWS(splitCommand("meltune export \"open"));
}

TEST_CASE("the engine description survives the round trip", "[uci]")
{
    meltune::EngineTuner engine {
        .name = "my-tuner",
        .title = "MY TUNER",
        .output = "src/tuned terms.h",
        .header = { .prologue = "// {date}\n\tnamespace a {{\n", .entry = "S({mg}, {eg}), ", .epilogue = "}}\\ end\n", .entriesPerLine = 8, .decimals = 2 },
        .defaultArgs = { "--k", "3", "--freeze", "material.mg" },
    };

    const auto back = meltune::parseEngineDescription(meltune::describeEngine(engine));
    CHECK(back.name == engine.name);
    CHECK(back.title == engine.title);
    CHECK(back.output == engine.output);
    CHECK(back.defaultArgs == engine.defaultArgs);
    CHECK(back.header.prologue == engine.header.prologue);
    CHECK(back.header.tableBegin == engine.header.tableBegin);
    CHECK(back.header.entry == engine.header.entry);
    CHECK(back.header.tableEnd == engine.header.tableEnd);
    CHECK(back.header.epilogue == engine.header.epilogue);
    CHECK(back.header.lineBreak == engine.header.lineBreak);
    CHECK(back.header.entriesPerLine == 8);
    CHECK(back.header.decimals == 2);

    CHECK_THROWS(meltune::parseEngineDescription("something else\n"));
}

TEST_CASE("the uci handler exports the traces", "[uci]")
{
    auto [data, hidden] = test::linearDataset(500);
    test::TempFile book("uci-book.txt");
    test::TempFile traces("uci traces.mlt");
    test::TempFile description(meltune::engineDescriptionPath("uci traces.mlt"));
    test::writeFakeBook(book.path(), data);

    const meltune::EngineTuner engine {
        .name = "fake",
        .defaultBook = book.path(),
        .layout = [layout = data.layout] { return layout; },
        .trace = test::fakeEngine(data.parameters()),
        .output = "out.h",
        .defaultArgs = { "--k", "1" },
    };

    SECTION("other lines are left to the engine")
    {
        CHECK_FALSE(handle("uci", engine).first);
        CHECK_FALSE(handle("position startpos moves e2e4", engine).first);
        CHECK_FALSE(handle("", engine).first);
    }

    SECTION("a given book")
    {
        const auto [handled, answer] = handle("meltune export " + book.path() + " " + meltune::detail::quoteCommandWord(traces.path()), engine);
        CHECK(handled);
        CHECK(answer == "meltune exported 500\n");

        const auto loaded = meltune::Dataset::load(traces.path());
        CHECK(loaded.size() == 500);
        CHECK(meltune::parseEngineDescription(readFile(meltune::engineDescriptionPath(traces.path()))).defaultArgs == engine.defaultArgs);
    }

    SECTION("the default book")
    {
        CHECK(handle("meltune export " + meltune::detail::quoteCommandWord(traces.path()), engine).second == "meltune exported 500\n");
    }

    SECTION("errors are answered, not thrown")
    {
        CHECK(handle("meltune export /nonexistent/book.txt out.mlt", engine).second.starts_with("meltune error "));
        CHECK(handle("meltune frobnicate", engine).second.starts_with("meltune error usage"));
    }
}

TEST_CASE("an engine tuner applies its default arguments", "[uci][engine]")
{
    auto [data, hidden] = test::linearDataset(500);
    test::TempFile book("default-args-book.txt");
    test::TempFile output("default-args.h");
    test::writeFakeBook(book.path(), data);

    const meltune::EngineTuner engine {
        .name = "fake",
        .defaultBook = book.path(),
        .layout = [layout = data.layout] { return layout; },
        .trace = test::fakeEngine(data.parameters()),
        .output = output.path(),
        .header = { .prologue = "// K {k}\n" },
        .defaultArgs = { "--k", "1.5" },
    };

    std::vector<std::string> args { "fake", "--epochs", "1", "--plain" };
    std::vector<char*> argv;
    for (auto& a : args) {
        argv.push_back(a.data());
    }
    REQUIRE(meltune::runTuner(engine, static_cast<int>(argv.size()), argv.data()) == 0);
    CHECK(readFile(output.path()).starts_with("// K 1.5000\n"));
}
