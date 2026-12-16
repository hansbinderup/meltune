/* spsa: the openbench format, the optimizer, chess960 openings and the fastchess glue */

#include "meltune/chess960.h"
#include "meltune/spsa.h"

#include "../../src/spsa_command.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <set>

using Catch::Approx;
namespace spsa = meltune::spsa;

namespace {

std::vector<spsa::Parameter> twoParameters()
{
    return spsa::parseOpenBenchInput("rfpMargin, int, 80, 0, 150, 10, 0.002\nlmrBase, float, 0.75, 0.0, 2.0, 0.1, 0.002\n");
}

}

TEST_CASE("the openbench input format", "[spsa]")
{
    SECTION("parsing, with comments and empty lines")
    {
        const auto params = spsa::parseOpenBenchInput("# search\n\nrfpMargin, int, 80, 0, 150, 10, 0.002  # margin\n  lmrBase ,float,0.75,0,2,0.1,0.002\n");
        REQUIRE(params.size() == 2);
        CHECK(params[0].name == "rfpMargin");
        CHECK(params[0].isInteger);
        CHECK(params[0].value == 80.0);
        CHECK(params[0].min == 0.0);
        CHECK(params[0].max == 150.0);
        CHECK(params[0].cEnd == 10.0);
        CHECK(params[0].rEnd == 0.002);
        CHECK(params[1].name == "lmrBase");
        CHECK_FALSE(params[1].isInteger);
        CHECK(params[1].value == 0.75);
    }

    SECTION("bad lines are errors")
    {
        CHECK_THROWS_AS(spsa::parseOpenBenchInput("rfpMargin, int, 80, 0, 150, 10\n"), std::invalid_argument);
        CHECK_THROWS_AS(spsa::parseOpenBenchInput("rfpMargin, int, eighty, 0, 150, 10, 0.002\n"), std::invalid_argument);
    }

    SECTION("writing and reading back")
    {
        const auto params = twoParameters();
        const auto again = spsa::parseOpenBenchInput(spsa::toOpenBenchInput(params));
        REQUIRE(again.size() == params.size());
        for (size_t i = 0; i < params.size(); i++) {
            CHECK(again[i].name == params[i].name);
            CHECK(again[i].isInteger == params[i].isInteger);
            CHECK(again[i].value == Approx(params[i].value).margin(0.05));
            CHECK(again[i].cEnd == params[i].cEnd);
            CHECK(again[i].rEnd == params[i].rEnd);
        }
    }
}

TEST_CASE("perturbation sizes follow the openbench schedule", "[spsa]")
{
    spsa::Optimizer optimizer(twoParameters(), { .iterations = 1000 });
    const double start = 10.0 * std::pow(1000.0, 0.101);
    CHECK(optimizer.c(0) == Approx(start));
    optimizer.setIteration(999);
    CHECK(optimizer.c(0) == Approx(10.0)); /* c_end at the end */
}

TEST_CASE("perturbations", "[spsa]")
{
    spsa::Config config;
    config.method = spsa::Method::Adam;
    config.perturbations = 4;
    spsa::Optimizer optimizer(twoParameters(), config);

    const auto perturbations = optimizer.nextPerturbations();
    REQUIRE(perturbations.size() == 4);
    for (const auto& p : perturbations) {
        REQUIRE(p.delta.size() == 2);
        for (size_t i = 0; i < 2; i++) {
            CHECK((p.delta[i] == 1 || p.delta[i] == -1));
        }
        /* integers are played rounded, plus and minus lie on opposite sides */
        CHECK(p.plus[0] == std::round(p.plus[0]));
        CHECK((p.plus[0] - 80.0) * p.delta[0] > 0.0);
        CHECK((p.minus[0] - 80.0) * p.delta[0] < 0.0);
        CHECK(p.plus[1] != std::round(p.plus[1]));
    }

    SECTION("the same iteration plays the same perturbations (for resuming)")
    {
        const auto again = optimizer.nextPerturbations();
        for (size_t j = 0; j < 4; j++) {
            CHECK(again[j].delta == perturbations[j].delta);
        }
    }

    SECTION("openbench plays one perturbation per step")
    {
        config.method = spsa::Method::OpenBench;
        spsa::Optimizer ob(twoParameters(), config);
        CHECK(ob.nextPerturbations().size() == 1);
    }

    SECTION("perturbations stay within the bounds")
    {
        auto params = twoParameters();
        params[0].value = 149.0;
        spsa::Optimizer edge(params, config);
        for (const auto& p : edge.nextPerturbations()) {
            CHECK(p.plus[0] <= 150.0);
            CHECK(p.minus[0] <= 150.0);
        }
    }
}

TEST_CASE("the openbench update", "[spsa]")
{
    spsa::Config config { .method = spsa::Method::OpenBench, .iterations = 100 };
    auto params = twoParameters();
    spsa::Optimizer optimizer(params, config);

    const auto perturbations = optimizer.nextPerturbations();
    const spsa::Outcome outcome { .wins = 6, .losses = 2, .draws = 8 };
    optimizer.update(perturbations, { outcome });

    /* theta += r_k * c_k * (W - L) * delta, r_k = a_k / c_k^2 */
    const auto& p = params[0];
    const double N = 100.0, A = 10.0;
    const double a = p.rEnd * p.cEnd * p.cEnd * std::pow(A + N, 0.602);
    const double ak = a / std::pow(A + 1.0, 0.602);
    const double ck = perturbations[0].c[0];
    CHECK(optimizer.values()[0] == Approx(80.0 + ak / ck * 4.0 * perturbations[0].delta[0]));
    CHECK(optimizer.iteration() == 1);
}

TEST_CASE("adam and rspsa move towards the side that wins", "[spsa]")
{
    for (const auto method : { spsa::Method::Adam, spsa::Method::Rspsa }) {
        spsa::Config config { .method = method, .iterations = 200, .perturbations = 4 };
        spsa::Optimizer optimizer(twoParameters(), config);

        /* a parameter that wins when it's larger: the plus side wins when delta is +1 */
        for (size_t step = 0; step < 50; step++) {
            const auto perturbations = optimizer.nextPerturbations();
            std::vector<spsa::Outcome> outcomes;
            for (const auto& p : perturbations) {
                outcomes.push_back(p.delta[0] > 0 ? spsa::Outcome { 5, 1, 10 } : spsa::Outcome { 1, 5, 10 });
            }
            optimizer.update(perturbations, outcomes);
        }

        INFO(spsa::toString(method));
        CHECK(optimizer.values()[0] > 100.0);
        CHECK(optimizer.values()[0] <= 150.0);
    }
}

TEST_CASE("the optimizer state can be saved and resumed exactly", "[spsa]")
{
    spsa::Config config { .method = spsa::Method::Adam, .iterations = 100 };
    spsa::Optimizer original(twoParameters(), config);

    const auto play = [](spsa::Optimizer& o) {
        const auto perturbations = o.nextPerturbations();
        std::vector<spsa::Outcome> outcomes;
        for (const auto& p : perturbations) {
            outcomes.push_back(p.delta[1] > 0 ? spsa::Outcome { 3, 2, 3 } : spsa::Outcome { 2, 4, 2 });
        }
        o.update(perturbations, outcomes);
    };

    for (int i = 0; i < 5; i++) {
        play(original);
    }

    spsa::Optimizer resumed(twoParameters(), config);
    resumed.deserialize(original.serialize());
    CHECK(resumed.iteration() == original.iteration());
    CHECK(resumed.values() == original.values());

    for (int i = 0; i < 5; i++) {
        play(original);
        play(resumed);
    }
    CHECK(resumed.values() == original.values());
}

TEST_CASE("outcomes", "[spsa]")
{
    const spsa::Outcome o { .wins = 7, .losses = 3, .draws = 6 };
    CHECK(o.score() == 4.0);
    CHECK(o.games() == 16);
}

TEST_CASE("chess960 starting positions", "[spsa][chess960]")
{
    const auto fens = meltune::chess960::allFens();
    REQUIRE(fens.size() == 960);
    CHECK(std::set<std::string>(fens.begin(), fens.end()).size() == 960);

    CHECK(meltune::chess960::backRank(518) == "RNBQKBNR");
    CHECK(meltune::chess960::backRank(0) == "BBQNNRKR");
    CHECK(meltune::chess960::fen(518) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w HAha - 0 1");

    for (int n = 0; n < 960; n++) {
        const auto rank = meltune::chess960::backRank(n);
        INFO(n << " " << rank);
        REQUIRE(std::count(rank.begin(), rank.end(), 'R') == 2);
        REQUIRE(std::count(rank.begin(), rank.end(), 'N') == 2);
        REQUIRE(std::count(rank.begin(), rank.end(), 'B') == 2);
        REQUIRE(std::count(rank.begin(), rank.end(), 'Q') == 1);
        const auto king = rank.find('K');
        REQUIRE(rank.find('R') < king);
        REQUIRE(rank.rfind('R') > king);
        const auto b1 = rank.find('B');
        const auto b2 = rank.rfind('B');
        REQUIRE((b1 + b2) % 2 == 1); /* opposite colours */
    }
}

TEST_CASE("reading the engine's uci options", "[spsa][fastchess]")
{
    const std::string output = "id name test\n"
                               "option name Hash type spin default 16 min 1 max 1024\n"
                               "option name Threads type spin default 1 min 1 max 64\n"
                               "option name UCI_Chess960 type check default false\n"
                               "option name rfpMargin type spin default 81 min 0 max 150\n"
                               "option name aspiration delta type spin default -5 min -20 max 20\n"
                               "uciok\n";
    const auto info = spsa_command::parseUciOutput(output);
    CHECK(info.chess960);
    REQUIRE(info.spinOptions.size() == 2);
    CHECK(info.spinOptions[0].name == "rfpMargin");
    CHECK(info.spinOptions[0].value == 81.0);
    CHECK(info.spinOptions[0].cEnd == Approx(150.0 / 20.0));
    CHECK(info.spinOptions[1].name == "aspiration delta");
    CHECK(info.spinOptions[1].value == -5.0);
    CHECK(info.spinOptions[1].min == -20.0);

    CHECK_FALSE(spsa_command::parseUciOutput("uciok\n").chess960);
}

TEST_CASE("reading fastchess results", "[spsa][fastchess]")
{
    const auto outcome = spsa_command::parseMatchOutput("Games: 8, Wins: 2, Losses: 1, Draws: 5, Points: 4.5\n"
                                                        "...\n"
                                                        "Games: 16, Wins: 5, Losses: 3, Draws: 8, Points: 9.0 (56.25 %)\n");
    REQUIRE(outcome);
    CHECK(outcome->wins == 5);
    CHECK(outcome->losses == 3);
    CHECK(outcome->draws == 8);

    CHECK_FALSE(spsa_command::parseMatchOutput("error: engine crashed\n"));
}

TEST_CASE("perturbations can be made for a later step", "[spsa]")
{
    spsa::Optimizer opt(twoParameters(), spsa::Config {});

    /* the current step is the same as nextPerturbations */
    const auto now = opt.nextPerturbations();
    const auto same = opt.perturbationsFor(opt.iteration());
    REQUIRE(now.size() == same.size());
    for (size_t j = 0; j < now.size(); j++) {
        CHECK(now[j].delta == same[j].delta);
        CHECK(now[j].plus == same[j].plus);
    }

    /* a later step is seeded and sized by its own iteration */
    const auto later = opt.perturbationsFor(5);
    opt.setIteration(5);
    const auto expected = opt.nextPerturbations();
    for (size_t j = 0; j < later.size(); j++) {
        CHECK(later[j].delta == expected[j].delta);
        CHECK(later[j].c == expected[j].c);
    }
}

TEST_CASE("the fastchess command can play a single game with either side first", "[spsa][fastchess]")
{
    using spsa_command::Games;
    spsa_command::Options o;
    o.config.pairs = 8;
    spsa::Perturbation pert { .delta = { 1, -1 }, .plus = { 90.0, 0.65 }, .minus = { 70.0, 0.85 }, .c = { 10.0, 0.1 } };

    const auto plusWhite = spsa_command::fastchessCommand(o, pert, twoParameters(), "", 1, 1, Games::PlusWhite);
    CHECK(plusWhite.find("-rounds 1 -games 1 -concurrency 1") != std::string::npos);
    CHECK(plusWhite.find("-repeat") == std::string::npos);
    CHECK(plusWhite.find("name=plus") < plusWhite.find("name=minus"));

    const auto minusWhite = spsa_command::fastchessCommand(o, pert, twoParameters(), "", 1, 1, Games::MinusWhite);
    CHECK(minusWhite.find("name=minus") < minusWhite.find("name=plus"));

    CHECK(spsa_command::fastchessCommand(o, pert, twoParameters(), "", 2, 1).find("-rounds 8 -games 2 -repeat") != std::string::npos);
}

TEST_CASE("the fastchess command", "[spsa][fastchess]")
{
    spsa_command::Options o;
    o.engine = "/engines/my engine";
    o.fastchess = "fastchess";
    o.tc = "5+0.05";
    o.options = { "Hash=16" };
    o.config.pairs = 4;

    const auto params = twoParameters();
    spsa::Perturbation pert { .delta = { 1, -1 }, .plus = { 90.0, 0.65 }, .minus = { 70.0, 0.85 }, .c = { 10.0, 0.1 } };

    SECTION("standard chess with an epd book")
    {
        const auto cmd = spsa_command::fastchessCommand(o, pert, params, "book.epd", 3, 42);
        CHECK(cmd.find("'/engines/my engine'") != std::string::npos);
        CHECK(cmd.find("name=plus") != std::string::npos);
        CHECK(cmd.find("'option.rfpMargin=90'") != std::string::npos);
        CHECK(cmd.find("'option.rfpMargin=70'") != std::string::npos);
        CHECK(cmd.find("'option.lmrBase=0.65'") != std::string::npos);
        CHECK(cmd.find("tc='5+0.05'") != std::string::npos);
        CHECK(cmd.find("'option.Hash=16'") != std::string::npos);
        CHECK(cmd.find("format=epd") != std::string::npos);
        CHECK(cmd.find("-rounds 4 -games 2 -repeat -concurrency 3") != std::string::npos);
        CHECK(cmd.find("fischerandom") == std::string::npos);
    }

    SECTION("chess960 with a pgn book")
    {
        o.frc = true;
        const auto cmd = spsa_command::fastchessCommand(o, pert, params, "book.pgn", 1, 42);
        CHECK(cmd.find("-variant fischerandom") != std::string::npos);
        CHECK(cmd.find("format=pgn") != std::string::npos);
    }

    SECTION("arguments are quoted for the shell")
    {
        CHECK(spsa_command::quote("it's") == "'it'\\''s'");
    }
}
