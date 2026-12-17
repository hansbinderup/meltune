#pragma once

/*
 * meltune spsa - plays the games of each SPSA step with fastchess and shows the progress live
 */

#include "meltune/chess960.h"
#include "meltune/dashboard.h"
#include "meltune/spsa.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <regex>
#include <set>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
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
                        ctrl-c pauses: the started steps are finished and saved, then it stops.
                        a second ctrl-c stops at once. run the same command again to continue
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

/* ctrl-c presses (SIGINT) - the first pauses the tuning, the second stops it at once. SIGTERM stops at once */
inline std::atomic<int> s_interrupts { 0 };

inline void onInterrupt(int)
{
    s_interrupts.fetch_add(1);
}

inline void onTerminate(int)
{
    s_interrupts.store(2);
}

/* the running commands (process group ids) - so they can be stopped at once on a second ctrl-c */
inline std::mutex s_childrenMutex;
inline std::set<pid_t> s_children;

/* signals every running command (fastchess and its engines) */
inline void signalChildren(int signal)
{
    std::scoped_lock lock(s_childrenMutex);
    for (const pid_t child : s_children) {
        kill(-child, signal);
    }
}

/* runs a shell command and returns its output (stdout + stderr). the command runs in a process group of its own,
 * so a ctrl-c in the terminal doesn't reach it - meltune decides what a ctrl-c does (see runSpsa) */
inline std::optional<std::string> run(const std::string& command)
{
    int fds[2];
    if (pipe(fds) != 0) {
        return std::nullopt;
    }

    const std::string full = command + " 2>&1";
    pid_t child;
    {
        /* registered before the child can start, so a stop never misses it */
        std::scoped_lock lock(s_childrenMutex);
        child = fork();
        if (child == 0) {
            setpgid(0, 0);
            dup2(fds[1], STDOUT_FILENO);
            close(fds[0]);
            close(fds[1]);
            execl("/bin/sh", "sh", "-c", full.c_str(), static_cast<char*>(nullptr));
            _exit(127);
        }
        if (child < 0) {
            close(fds[0]);
            close(fds[1]);
            return std::nullopt;
        }
        setpgid(child, child); /* also from here, so the group exists before it's signalled */
        s_children.insert(child);
    }
    close(fds[1]);

    std::string output;
    char buffer[4096];
    ssize_t n;
    while ((n = read(fds[0], buffer, sizeof(buffer))) != 0) {
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        output.append(buffer, static_cast<size_t>(n));
    }
    close(fds[0]);

    int status = 0;
    while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
    }
    {
        std::scoped_lock lock(s_childrenMutex);
        s_children.erase(child);
    }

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

/* how a fastchess command plays a perturbation */
enum class Games {
    Pairs, /* o.config.pairs game pairs, the same opening with the colours swapped */
    PlusWhite, /* a single game, plus moves first */
    MinusWhite, /* a single game, minus moves first - the result is still the plus side's */
};

/* the fastchess command that plays the game pairs of one perturbation (plus vs minus) */
inline std::string fastchessCommand(const Options& o, const spsa::Perturbation& pert, const std::vector<spsa::Parameter>& params,
    const std::string& book, size_t concurrency, uint64_t seed, Games games = Games::Pairs)
{
    const auto engineArgs = [&](const char* name, const std::vector<double>& values) {
        std::string args = std::format(" -engine cmd={} name={}", quote(o.engine), name);
        for (size_t i = 0; i < params.size(); i++) {
            const double v = params[i].isInteger ? std::round(values[i]) : values[i];
            args += " " + quote(std::format("option.{}={}", params[i].name, v));
        }
        return args;
    };

    std::string cmd = quote(o.fastchess);
    if (games == Games::MinusWhite) {
        cmd += engineArgs("minus", pert.minus) + engineArgs("plus", pert.plus);
    } else {
        cmd += engineArgs("plus", pert.plus) + engineArgs("minus", pert.minus);
    }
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

    if (games == Games::Pairs) {
        cmd += std::format(" -rounds {} -games 2 -repeat -concurrency {} -recover", o.config.pairs, concurrency);
    } else {
        cmd += std::format(" -rounds 1 -games 1 -concurrency {} -recover", concurrency);
    }
    if (!o.fastchessArgs.empty()) {
        cmd += " " + o.fastchessArgs;
    }

    return cmd;
}

/* plays the game pairs of one perturbation with fastchess and returns the result of the plus side */
inline std::optional<spsa::Outcome> playMatch(const Options& o, const spsa::Perturbation& pert, const std::vector<spsa::Parameter>& params,
    const std::string& book, size_t concurrency, uint64_t seed, std::string& log, Games games = Games::Pairs)
{
    const std::string cmd = fastchessCommand(o, pert, params, book, concurrency, seed, games);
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

    /* a status line, eg. while pausing - shown until it's changed */
    void setStatus(const spsa::Optimizer& opt, std::string status, size_t gamesPlayed, double gamesPerSecond, size_t runningMatches)
    {
        {
            std::scoped_lock lock(m_mutex);
            /* plain output: one line per kind of status, not one per game */
            const bool changed = m_status.substr(0, m_status.find(' ')) != status.substr(0, status.find(' '));
            m_status = std::move(status);
            if (!m_live) {
                if (changed) {
                    std::printf("%s\n", m_status.c_str());
                }
                std::fflush(stdout);
                return;
            }
        }
        update(opt, gamesPlayed, gamesPerSecond, {}, runningMatches);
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
        if (!m_status.empty()) {
            lines.push_back(std::format("  \x1b[1m\x1b[33m{}\x1b[0m", m_status));
        }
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

        meltune::detail::drawFrame(std::move(lines), m_drawn);
    }

    const Options& m_options;
    std::vector<spsa::Parameter> m_start;
    bool m_live;
    std::vector<std::deque<double>> m_history;
    std::deque<double> m_scores;
    std::vector<spsa::Outcome> m_last;
    std::string m_status;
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

    /* every game is its own job - the two games of a pair share the opening with the colours swapped -
     * and the jobs of the next step are queued as soon as the current step's are handed out, so no
     * thread waits for the slowest game of a pair or a step. The next step's perturbations are then
     * made before the current step is applied, which delays every update by at most one step */
    const size_t slots = o.concurrency;

    /* an epd book is read once - every job gets its opening in a file of its own, so fastchess
     * doesn't read the whole book for every game pair */
    std::vector<std::string> openings;
    if (book.ends_with(".epd")) {
        std::ifstream f(book);
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line != "\r") {
                openings.push_back(line);
            }
        }
        if (openings.empty()) {
            throw std::runtime_error("no openings in " + book);
        }
    }

    struct Job {
        size_t step;
        size_t perturbation;
        uint64_t seed; /* the same for both games of a pair, so they get the same opening */
        bool plusWhite;
    };
    struct Step {
        std::vector<spsa::Perturbation> perturbations;
        std::vector<spsa::Outcome> outcomes;
        size_t remaining;
        size_t started = 0; /* games handed out */
    };

    std::mutex mutex;
    std::condition_variable wake;
    std::deque<Job> queue;
    std::map<size_t, Step> steps;
    size_t nextStep = opt.iteration();
    size_t running = 0;
    size_t gamesPlayed = 0;
    bool stop = false;
    bool pausing = false; /* first ctrl-c: the started steps are finished, then the tuning stops */
    bool stopped = false; /* second ctrl-c: stopped at once, the running games are dropped */
    std::string failure;
    const auto start = std::chrono::steady_clock::now();
    const auto gamesPerSecond = [&] {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return seconds > 0 ? static_cast<double>(gamesPlayed) / seconds : 0.0;
    };

    /* queues the jobs of the next step - called with the mutex held */
    const auto queueStep = [&] {
        Step step;
        step.perturbations = opt.perturbationsFor(nextStep);
        step.outcomes.resize(step.perturbations.size());
        step.remaining = step.perturbations.size() * o.config.pairs * 2;
        for (size_t j = 0; j < step.perturbations.size(); j++) {
            for (size_t k = 0; k < o.config.pairs; k++) {
                const uint64_t seed = o.config.seed + nextStep * 100000 + j * 1000 + k;
                queue.push_back({ nextStep, j, seed, true });
                queue.push_back({ nextStep, j, seed, false });
            }
        }
        steps.emplace(nextStep++, std::move(step));
    };

    dashboard.update(opt, 0, 0.0, {}, 0);

    /* the games run in process groups of their own (see run), so ctrl-c only reaches meltune - handled here */
    s_interrupts = 0;
    struct sigaction action {};
    struct sigaction previousInt {};
    struct sigaction previousTerm {};
    sigemptyset(&action.sa_mask);
    action.sa_handler = onInterrupt;
    sigaction(SIGINT, &action, &previousInt);
    action.sa_handler = onTerminate;
    sigaction(SIGTERM, &action, &previousTerm);

    std::jthread watcher([&](std::stop_token token) {
        int handled = 0;
        while (!token.stop_requested()) {
            const int interrupts = s_interrupts.load();
            if (interrupts > handled) {
                handled = interrupts;
                std::scoped_lock lock(mutex);
                if (interrupts == 1 && !stop) {
                    /* the steps nobody started a game of are dropped - they're played after the resume, with the
                     * same perturbations (they're seeded by the step) */
                    pausing = true;
                    std::erase_if(queue, [&](const Job& job) { return steps.at(job.step).started == 0; });
                    std::erase_if(steps, [](const auto& entry) { return entry.second.started == 0; });
                    const size_t left = queue.size() + running;
                    dashboard.setStatus(opt, std::format("pausing - finishing the started step{} ({} game{} left), ctrl-c again to stop now",
                                                 steps.size() == 1 ? "" : "s", left, left == 1 ? "" : "s"),
                        gamesPlayed, gamesPerSecond(), running);
                    wake.notify_all();
                } else if (interrupts >= 2) {
                    if (!stopped) {
                        stopped = true;
                        stop = true;
                        dashboard.setStatus(opt, "stopping - the running games are dropped", gamesPlayed, gamesPerSecond(), running);
                        wake.notify_all();
                    }
                    signalChildren(interrupts == 2 ? SIGINT : SIGKILL);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    {
        std::vector<std::jthread> workers;
        for (size_t w = 0; w < slots; w++) {
            workers.emplace_back([&, w] {
                const auto openingFile = (std::filesystem::temp_directory_path()
                    / std::format("meltune-spsa-{}-{}.epd", getpid(), w))
                                             .string();

                while (true) {
                    Job job;
                    spsa::Perturbation pert;
                    {
                        std::unique_lock lock(mutex);
                        wake.wait(lock, [&] { return stop || pausing || !queue.empty(); });
                        if (stop || queue.empty()) {
                            break;
                        }
                        job = queue.front();
                        queue.pop_front();
                        auto& step = steps.at(job.step);
                        step.started++;
                        pert = step.perturbations[job.perturbation];
                        running++;

                        /* keep the queue filled with the next step, unless that's past the end or pausing */
                        if (queue.empty() && nextStep < o.config.iterations && !pausing) {
                            queueStep();
                            wake.notify_all();
                        }
                    }

                    std::string jobBook = book;
                    if (!openings.empty()) {
                        jobBook = openingFile;
                        std::ofstream(openingFile, std::ios::trunc) << openings[job.seed * 0x9e3779b97f4a7c15ull % openings.size()] << "\n";
                    }

                    std::string log;
                    auto outcome = playMatch(o, pert, params, jobBook, 1, job.seed, log, job.plusWhite ? Games::PlusWhite : Games::MinusWhite);
                    if (outcome && !job.plusWhite) {
                        std::swap(outcome->wins, outcome->losses); /* fastchess reports the first engine's result */
                    }

                    std::scoped_lock lock(mutex);
                    running--;
                    if (stopped) {
                        break;
                    }
                    if (!outcome) {
                        failure = log;
                        stop = true;
                        wake.notify_all();
                        break;
                    }

                    auto& step = steps.at(job.step);
                    auto& total = step.outcomes[job.perturbation];
                    total.wins += outcome->wins;
                    total.losses += outcome->losses;
                    total.draws += outcome->draws;
                    gamesPlayed += outcome->games();
                    step.remaining--;

                    if (pausing) {
                        const size_t left = queue.size() + running;
                        dashboard.setStatus(opt, std::format("pausing - finishing the started step{} ({} game{} left), ctrl-c again to stop now",
                                                     steps.size() == 1 ? "" : "s", left, left == 1 ? "" : "s"),
                            gamesPlayed, gamesPerSecond(), running);
                    }

                    /* steps are applied in order, as soon as all their game pairs are in */
                    while (!steps.empty() && steps.begin()->first == opt.iteration() && steps.begin()->second.remaining == 0) {
                        const auto done = std::move(steps.begin()->second);
                        steps.erase(steps.begin());
                        opt.update(done.perturbations, done.outcomes);

                        writeFile(o.state, opt.serialize());
                        writeFile(o.out, spsa::toOpenBenchInput(opt.parameters()));

                        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                        dashboard.update(opt, gamesPlayed, static_cast<double>(gamesPlayed) / seconds, done.outcomes, running);
                    }

                    if (opt.iteration() >= o.config.iterations) {
                        stop = true;
                        wake.notify_all();
                        break;
                    }
                }

                std::error_code ec;
                std::filesystem::remove(openingFile, ec);
            });
        }

        {
            std::scoped_lock lock(mutex);
            if (opt.iteration() < o.config.iterations) {
                queueStep();
            } else {
                stop = true;
            }
        }
        wake.notify_all();
    }

    watcher.request_stop();
    watcher.join();
    sigaction(SIGINT, &previousInt, nullptr);
    sigaction(SIGTERM, &previousTerm, nullptr);

    if (!failure.empty()) {
        if (live) {
            std::printf("\x1b[?25h");
        }
        std::fprintf(stderr, "\nfastchess failed:\n%s\n", failure.c_str());
        return 1;
    }

    if (live) {
        std::printf("\x1b[?25h");
    }

    if ((pausing || stopped) && opt.iteration() < o.config.iterations) {
        std::printf("\n%s at step %zu/%zu - run the same command again to continue (the state is in %s, the current values in %s)\n",
            stopped ? "stopped (the running games were dropped)" : "paused after the started steps", opt.iteration(), o.config.iterations,
            o.state.c_str(), o.out.c_str());
        return 0;
    }

    std::printf("\ndone - the tuned values are in %s:\n\n%s", o.out.c_str(), spsa::toOpenBenchInput(opt.parameters()).c_str());
    return 0;
}

}
