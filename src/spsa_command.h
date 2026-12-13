#pragma once

/*
 * meltune spsa - plays the games of each SPSA step with fastchess and shows the progress live
 */

#include "meltune/chess960.h"
#include "meltune/dashboard.h"
#include "meltune/spsa.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace spsa_command {

namespace spsa = meltune::spsa;

inline constexpr std::string_view s_help = R"(usage: meltune spsa --engine <path> [options]

  --engine PATH         the engine (built with its tunable parameters as UCI spin options)
  --params FILE         parameters in the OpenBench SPSA input format (name, int, value, min, max, c_end, r_end)
                        default: every UCI spin option of the engine except Hash, Threads, MultiPV etc.
  --method NAME         adam | openbench | rspsa (default adam)
  --iterations N        SPSA steps (default 1000)
  --pairs N             game pairs per perturbation, same opening with colours swapped (default 8)
  --perturbations N     perturbations per step, played in parallel (default 4, openbench: 1)
  --lr X                adam / rspsa step size in units of c_end (default 0.25)
  --tc TC               time control (default 8+0.08)
  --concurrency N       games played at the same time (default: all hardware threads)
  --book FILE           opening book (.epd or .pgn)
  --variant frc         play Chess960 - uses all 960 starting positions unless --book is given
  --option NAME=VALUE   UCI option for both engines, eg. --option Hash=16 (repeatable)
  --fastchess PATH      fastchess binary (default: fastchess from PATH)
  --fastchess-args ARGS extra fastchess arguments for every match (eg. adjudication)
  --state FILE          state file - the tuning resumes from it if it exists (default spsa-state.txt)
  --out FILE            current values in the OpenBench format (default spsa-values.txt)
  --plain               plain output instead of the live dashboard
)";

struct Options {
    std::string engine;
    std::string params;
    std::string fastchess = "fastchess";
    std::string fastchessArgs;
    std::string tc = "8+0.08";
    std::string book;
    bool frc = false;
    size_t concurrency = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::string> options;
    std::string state = "spsa-state.txt";
    std::string out = "spsa-values.txt";
    bool plain = false;
    spsa::Config config;
    bool perturbationsGiven = false;
};

inline std::string quote(const std::string& s)
{
    std::string out = "'";
    for (const char c : s) {
        out += c == '\'' ? std::string("'\\''") : std::string(1, c);
    }
    return out + "'";
}

/* runs a shell command and returns its output (stdout + stderr) */
inline std::optional<std::string> run(const std::string& command)
{
    std::FILE* pipe = popen((command + " 2>&1").c_str(), "r");
    if (!pipe) {
        return std::nullopt;
    }

    std::string output;
    char buffer[4096];
    while (const size_t n = std::fread(buffer, 1, sizeof(buffer), pipe)) {
        output.append(buffer, n);
    }

    const int status = pclose(pipe);
    if (status != 0 && output.empty()) {
        return std::nullopt;
    }

    return output;
}

struct UciInfo {
    std::vector<spsa::Parameter> spinOptions;
    bool chess960 = false;
};

/* the engine's answer to "uci" */
inline UciInfo parseUciOutput(const std::string& output)
{
    /* options that aren't playing strength parameters */
    static const std::vector<std::string> skip { "Hash", "Threads", "MultiPV", "Move Overhead", "MoveOverhead", "SyzygyProbeLimit",
        "SyzygyProbeDepth", "Contempt", "Skill Level", "UCI_Elo", "Minimum Thinking Time", "Slow Mover", "nodestime" };

    UciInfo info;
    static const std::regex spin(R"(option name (.+?) type spin default (-?\d+) min (-?\d+) max (-?\d+))");
    std::istringstream lines(output);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.find("option name UCI_Chess960") != std::string::npos) {
            info.chess960 = true;
        }

        std::smatch m;
        if (std::regex_search(line, m, spin) && std::find(skip.begin(), skip.end(), m[1].str()) == skip.end()) {
            const double value = std::stod(m[2]);
            const double min = std::stod(m[3]);
            const double max = std::stod(m[4]);
            info.spinOptions.push_back({ m[1].str(), true, value, min, max, std::max(1.0, (max - min) / 20.0), 0.002 });
        }
    }

    return info;
}

inline UciInfo queryEngine(const std::string& engine)
{
    const auto output = run("printf 'uci\\nquit\\n' | " + quote(engine));
    if (!output) {
        throw std::runtime_error("could not run " + engine);
    }

    return parseUciOutput(*output);
}

/* "Games: 16, Wins: 5, Losses: 3, Draws: 8, Points: ..." - the last one is the final result */
inline std::optional<spsa::Outcome> parseMatchOutput(const std::string& output)
{
    static const std::regex games(R"(Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+))");
    std::optional<spsa::Outcome> outcome;
    for (auto it = std::sregex_iterator(output.begin(), output.end(), games); it != std::sregex_iterator(); ++it) {
        outcome = spsa::Outcome { std::stoul((*it)[2]), std::stoul((*it)[3]), std::stoul((*it)[4]) };
    }
    return outcome;
}

/* the fastchess command that plays the game pairs of one perturbation (plus vs minus) */
inline std::string fastchessCommand(const Options& o, const spsa::Perturbation& pert, const std::vector<spsa::Parameter>& params,
    const std::string& book, size_t concurrency, uint64_t seed)
{
    const auto engineArgs = [&](const char* name, const std::vector<double>& values) {
        std::string args = std::format(" -engine cmd={} name={}", quote(o.engine), name);
        for (size_t i = 0; i < params.size(); i++) {
            const double v = params[i].isInteger ? std::round(values[i]) : values[i];
            args += " " + quote(std::format("option.{}={}", params[i].name, v));
        }
        return args;
    };

    std::string cmd = quote(o.fastchess) + engineArgs("plus", pert.plus) + engineArgs("minus", pert.minus);
    cmd += " -each tc=" + quote(o.tc);
    for (const auto& option : o.options) {
        cmd += " " + quote("option." + option);
    }

    const bool epd = book.ends_with(".epd");
    if (!book.empty()) {
        cmd += std::format(" -openings file={} format={} order=random -srand {}", quote(book), epd ? "epd" : "pgn", seed % 2147483647);
    }
    if (o.frc) {
        cmd += " -variant fischerandom";
    }

    cmd += std::format(" -rounds {} -games 2 -repeat -concurrency {} -recover", o.config.pairs, concurrency);
    if (!o.fastchessArgs.empty()) {
        cmd += " " + o.fastchessArgs;
    }

    return cmd;
}

/* plays the game pairs of one perturbation with fastchess and returns the result of the plus side */
inline std::optional<spsa::Outcome> playMatch(const Options& o, const spsa::Perturbation& pert, const std::vector<spsa::Parameter>& params,
    const std::string& book, size_t concurrency, uint64_t seed, std::string& log)
{
    const std::string cmd = fastchessCommand(o, pert, params, book, concurrency, seed);
    const auto output = run(cmd);
    if (!output) {
        log = "could not run fastchess: " + cmd;
        return std::nullopt;
    }

    const auto outcome = parseMatchOutput(*output);

    if (!outcome) {
        log = output->size() > 2000 ? output->substr(output->size() - 2000) : *output;
    }

    return outcome;
}

/* the live view of an spsa run */
class Dashboard {
public:
    Dashboard(const Options& o, const std::vector<spsa::Parameter>& start, bool live)
        : m_options(o)
        , m_start(start)
        , m_live(live)
        , m_history(start.size())
    {
    }

    void update(const spsa::Optimizer& opt, size_t gamesPlayed, double gamesPerSecond, const std::vector<spsa::Outcome>& last, size_t runningMatches)
    {
        std::scoped_lock lock(m_mutex);
        const auto& params = opt.parameters();
        for (size_t i = 0; i < params.size(); i++) {
            auto& h = m_history[i];
            if (h.empty() || h.back() != params[i].value || h.size() < 2) {
                h.push_back(params[i].value);
            }
            if (h.size() > 40) {
                h.pop_front();
            }
        }

        if (!last.empty()) {
            double score = 0.0;
            size_t games = 0;
            for (const auto& r : last) {
                score += r.score();
                games += r.games();
            }
            m_scores.push_back(games ? score / static_cast<double>(games) : 0.0);
            if (m_scores.size() > 60) {
                m_scores.pop_front();
            }
            m_last = last;
        }

        if (!m_live) {
            std::string results;
            for (const auto& r : last) {
                results += std::format(" {}-{}-{}", r.wins, r.losses, r.draws);
            }
            std::printf("step %zu/%zu | games %zu | %.2f games/s | +/- results (w-l-d):%s\n", opt.iteration(), opt.config().iterations,
                gamesPlayed, gamesPerSecond, results.c_str());
            std::fflush(stdout);
            return;
        }

        draw(opt, gamesPlayed, gamesPerSecond, runningMatches);
    }

private:
    void draw(const spsa::Optimizer& opt, size_t gamesPlayed, double gamesPerSecond, size_t runningMatches)
    {
        using namespace meltune::detail;
        const auto& c = opt.config();
        const auto& params = opt.parameters();
        std::vector<std::string> lines;

        lines.push_back(std::format("\x1b[1m\x1b[36mmeltune spsa\x1b[0m \x1b[2m{}\x1b[0m", std::string(60, '-')));
        lines.push_back(std::format("  engine  {} | {} parameters | {}{}", m_options.engine, params.size(), m_options.tc, m_options.frc ? " | chess960" : ""));
        lines.push_back(std::format("  method  {} | {} perturbation{} x {} game pairs per step | {} games at a time",
            spsa::toString(c.method), c.method == spsa::Method::OpenBench ? 1 : c.perturbations,
            c.method == spsa::Method::OpenBench || c.perturbations == 1 ? "" : "s", c.pairs, m_options.concurrency));
        lines.emplace_back();

        const double fraction = static_cast<double>(opt.iteration()) / static_cast<double>(std::max<size_t>(c.iterations, 1));
        const size_t perStep = 2 * c.pairs * (c.method == spsa::Method::OpenBench ? 1 : c.perturbations);
        const double eta = gamesPerSecond > 0 ? static_cast<double>((c.iterations - opt.iteration()) * perStep) / gamesPerSecond : 0.0;
        lines.push_back(std::format("  step {:>5}/{:<5} \x1b[32m{}\x1b[0m {:>5.1f}%", opt.iteration(), c.iterations, bar(fraction, 40), fraction * 100.0));
        lines.push_back(std::format("  games {} | {:.2f} games/s | eta {} | {} match{} running", gamesPlayed, gamesPerSecond,
            formatDuration(eta), runningMatches, runningMatches == 1 ? "" : "es"));
        lines.emplace_back();

        std::string results;
        for (const auto& r : m_last) {
            results += std::format("  {:+.0f} ({}-{}-{})", r.score(), r.wins, r.losses, r.draws);
        }
        lines.push_back(std::format("  last step (plus vs minus, w-l-d){}", results));
        lines.push_back(std::format("  plus - minus per game \x1b[2m{}\x1b[0m", sparkline(m_scores)));
        lines.emplace_back();

        /* parameters sorted by how far they moved relative to their range */
        std::vector<size_t> order(params.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto moved = [&](size_t i) { return std::abs(params[i].value - m_start[i].value) / std::max(1.0, params[i].max - params[i].min); };
            return moved(a) > moved(b);
        });

        lines.push_back(std::format("  \x1b[1m{:<28}{:>9}{:>10}{:>9}{:>8}  {}\x1b[0m", "parameter", "start", "now", "change", "c", "trajectory"));
        const size_t rows = std::min<size_t>(params.size(), 16);
        for (size_t r = 0; r < rows; r++) {
            const size_t i = order[r];
            const double delta = params[i].value - m_start[i].value;
            lines.push_back(std::format("  {:<28}{:>9.0f}{:>10.1f}{}{:>+9.1f}\x1b[0m{:>8.1f}  \x1b[36m{}\x1b[0m", params[i].name, m_start[i].value,
                params[i].value, delta > 0 ? "\x1b[32m" : (delta < 0 ? "\x1b[33m" : ""), delta, opt.c(i), sparkline(m_history[i])));
        }
        if (params.size() > rows) {
            lines.push_back(std::format("  \x1b[2m... {} more in {}\x1b[0m", params.size() - rows, m_options.out));
        }

        std::string out;
        if (m_drawn > 0) {
            out += std::format("\x1b[{}F", m_drawn);
        }
        for (const auto& l : lines) {
            out += l + "\x1b[K\n";
        }
        out += "\x1b[J";
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fflush(stdout);
        m_drawn = lines.size();
    }

    const Options& m_options;
    std::vector<spsa::Parameter> m_start;
    bool m_live;
    std::vector<std::deque<double>> m_history;
    std::deque<double> m_scores;
    std::vector<spsa::Outcome> m_last;
    size_t m_drawn {};
    std::mutex m_mutex;
};

inline std::string readFile(const std::string& path)
{
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline void writeFile(const std::string& path, const std::string& content)
{
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        f << content;
    }
    std::filesystem::rename(tmp, path);
}

inline int runSpsa(const std::vector<std::string>& args)
{
    Options o;
    for (size_t i = 0; i < args.size(); i++) {
        const std::string& a = args[i];
        const auto value = [&]() -> const std::string& {
            if (i + 1 >= args.size()) {
                throw std::invalid_argument("missing value for " + a);
            }
            return args[++i];
        };

        if (a == "--engine")
            o.engine = value();
        else if (a == "--params")
            o.params = value();
        else if (a == "--fastchess")
            o.fastchess = value();
        else if (a == "--fastchess-args")
            o.fastchessArgs = value();
        else if (a == "--tc")
            o.tc = value();
        else if (a == "--book")
            o.book = value();
        else if (a == "--concurrency")
            o.concurrency = std::max<size_t>(1, std::stoul(value()));
        else if (a == "--option")
            o.options.push_back(value());
        else if (a == "--state")
            o.state = value();
        else if (a == "--out")
            o.out = value();
        else if (a == "--plain")
            o.plain = true;
        else if (a == "--iterations")
            o.config.iterations = std::stoul(value());
        else if (a == "--pairs")
            o.config.pairs = std::stoul(value());
        else if (a == "--perturbations") {
            o.config.perturbations = std::max<size_t>(1, std::stoul(value()));
            o.perturbationsGiven = true;
        } else if (a == "--lr")
            o.config.adamLearningRate = std::stod(value());
        else if (a == "--variant") {
            const auto& v = value();
            if (v != "frc" && v != "chess960" && v != "fischerandom") {
                throw std::invalid_argument("unknown variant: " + v + " (only frc is supported)");
            }
            o.frc = true;
        } else if (a == "--method") {
            const auto& v = value();
            if (v == "adam")
                o.config.method = spsa::Method::Adam;
            else if (v == "openbench")
                o.config.method = spsa::Method::OpenBench;
            else if (v == "rspsa")
                o.config.method = spsa::Method::Rspsa;
            else
                throw std::invalid_argument("unknown method: " + v);
        } else if (a == "--help" || a == "-h") {
            std::printf("%s", s_help.data());
            return 0;
        } else {
            throw std::invalid_argument("unknown option: " + a);
        }
    }

    if (o.engine.empty()) {
        std::printf("%s", s_help.data());
        return 1;
    }

    if (o.config.method == spsa::Method::OpenBench) {
        o.config.perturbations = 1;
    }

    const auto uci = queryEngine(o.engine);
    std::vector<spsa::Parameter> params = o.params.empty() ? uci.spinOptions : spsa::parseOpenBenchInput(readFile(o.params));
    if (params.empty()) {
        throw std::runtime_error("no parameters to tune - give --params or expose them as UCI spin options");
    }

    if (o.frc && !uci.chess960) {
        throw std::runtime_error("the engine doesn't advertise UCI_Chess960 - it can't play chess960");
    }

    /* chess960 without a book: all 960 starting positions as openings */
    std::string book = o.book;
    if (o.frc && book.empty()) {
        book = (std::filesystem::temp_directory_path() / "meltune-chess960.epd").string();
        std::ofstream f(book, std::ios::trunc);
        for (const auto& fen : meltune::chess960::allFens()) {
            f << fen << "\n";
        }
    }

    spsa::Optimizer opt(params, o.config);
    if (std::filesystem::exists(o.state)) {
        opt.deserialize(readFile(o.state));
        std::printf("resuming from %s at step %zu\n", o.state.c_str(), opt.iteration());
    }

    const bool live = !o.plain && isatty(fileno(stdout));
    Dashboard dashboard(o, params, live);
    if (live) {
        std::printf("\x1b[?25l");
    }

    const size_t perStep = o.config.perturbations;
    const size_t concurrencyPerMatch = std::max<size_t>(1, o.concurrency / perStep);
    size_t gamesPlayed = 0;
    const auto start = std::chrono::steady_clock::now();

    dashboard.update(opt, 0, 0.0, {}, 0);

    while (opt.iteration() < o.config.iterations) {
        const auto perturbations = opt.nextPerturbations();
        std::vector<std::optional<spsa::Outcome>> outcomes(perturbations.size());
        std::vector<std::string> logs(perturbations.size());
        std::atomic<size_t> running = perturbations.size();

        {
            std::vector<std::jthread> matches;
            for (size_t j = 0; j < perturbations.size(); j++) {
                matches.emplace_back([&, j] {
                    const uint64_t seed = o.config.seed + opt.iteration() * 1000 + j;
                    outcomes[j] = playMatch(o, perturbations[j], params, book, concurrencyPerMatch, seed, logs[j]);
                    running--;
                });
            }
        }

        std::vector<spsa::Outcome> results;
        for (size_t j = 0; j < outcomes.size(); j++) {
            if (!outcomes[j]) {
                if (live) {
                    std::printf("\x1b[?25h");
                }
                std::fprintf(stderr, "\nfastchess failed:\n%s\n", logs[j].c_str());
                return 1;
            }
            results.push_back(*outcomes[j]);
            gamesPlayed += outcomes[j]->games();
        }

        opt.update(perturbations, results);

        writeFile(o.state, opt.serialize());
        auto current = opt.parameters();
        writeFile(o.out, spsa::toOpenBenchInput(current));

        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        dashboard.update(opt, gamesPlayed, static_cast<double>(gamesPlayed) / seconds, results, 0);
    }

    if (live) {
        std::printf("\x1b[?25h");
    }

    std::printf("\ndone - the tuned values are in %s:\n\n%s", o.out.c_str(), spsa::toOpenBenchInput(opt.parameters()).c_str());
    return 0;
}

}
