#pragma once

/*
 * meltune - SPSA for parameters that can only be measured by playing games (search margins, time
 * management, ...)
 *
 * every step perturbs all parameters at once in random directions (+c or -c per parameter), plays
 * game pairs between theta + c*delta and theta - c*delta, and moves theta towards the side that
 * scored better. the game playing is left to the caller (the meltune binary uses fastchess), so
 * this header only holds the algorithm:
 *
 *   openbench: the update rule of OpenBench (same c_end / r_end meaning and the same schedules),
 *              so values and settings carry over in both directions
 *   adam:      the same gradient estimate, averaged over several perturbations per step and fed
 *              to adam - every parameter gets its own step size that adapts to how noisy its
 *              gradient is. converges in fewer games on our simulations
 *   rspsa:     rprop step sizes (Kocsis & Szepesvari): a parameter's step grows while its gradient
 *              keeps the same sign and shrinks when it flips
 *
 * parameters are described in the OpenBench SPSA input format, one per line:
 *
 *   name, int, value, min, max, c_end, r_end
 */

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace meltune::spsa {

struct Parameter {
    std::string name;
    bool isInteger = true;
    double value;
    double min;
    double max;
    double cEnd; /* perturbation size at the end of the tuning (openbench meaning) */
    double rEnd; /* learning rate at the end of the tuning (openbench meaning) */
};

enum class Method : uint8_t {
    OpenBench,
    Adam,
    Rspsa,
};

struct Config {
    Method method = Method::Adam;
    size_t iterations = 1000; /* steps - for openbench: the number of game pairs per perturbation is pairs */
    size_t pairs = 8; /* game pairs (same opening, colours swapped) per perturbation */
    size_t perturbations = 4; /* perturbations per step, played in parallel - their gradients are averaged */
    double alpha = 0.602; /* openbench / spall defaults */
    double gamma = 0.101;
    double aRatio = 0.1; /* A = aRatio * iterations */
    double adamLearningRate = 0.25; /* adam / rspsa: step in units of c_end */
    uint64_t seed = 0x6d656c74756e65;
};

/* "name, int, value, min, max, c_end, r_end" lines - comments (#) and empty lines are skipped */
inline std::vector<Parameter> parseOpenBenchInput(std::string_view text)
{
    std::vector<Parameter> params;
    std::istringstream stream { std::string(text) };
    std::string line;

    while (std::getline(stream, line)) {
        if (const auto hash = line.find('#'); hash != std::string::npos) {
            line.resize(hash);
        }

        std::vector<std::string> fields;
        std::istringstream lineStream(line);
        std::string field;
        while (std::getline(lineStream, field, ',')) {
            const auto first = field.find_first_not_of(" \t\r");
            const auto last = field.find_last_not_of(" \t\r");
            fields.push_back(first == std::string::npos ? "" : field.substr(first, last - first + 1));
        }

        if (fields.empty() || (fields.size() == 1 && fields[0].empty())) {
            continue;
        }

        if (fields.size() != 7) {
            throw std::invalid_argument("spsa: expected 'name, int, value, min, max, c_end, r_end' but got: " + line);
        }

        const auto number = [&](const std::string& s) {
            try {
                return std::stod(s);
            } catch (const std::exception&) {
                throw std::invalid_argument("spsa: invalid number '" + s + "' in: " + line);
            }
        };

        params.push_back({
            .name = fields[0],
            .isInteger = fields[1] != "float",
            .value = number(fields[2]),
            .min = number(fields[3]),
            .max = number(fields[4]),
            .cEnd = number(fields[5]),
            .rEnd = number(fields[6]),
        });
    }

    return params;
}

inline std::string toOpenBenchInput(const std::vector<Parameter>& params)
{
    std::string out;
    for (const auto& p : params) {
        char line[512];
        std::snprintf(line, sizeof(line), "%s, %s, %.1f, %.1f, %.1f, %.1f, %.4g\n", p.name.c_str(), p.isInteger ? "int" : "float",
            p.isInteger ? std::round(p.value) : p.value, p.min, p.max, p.cEnd, p.rEnd);
        out += line;
    }

    return out;
}

/* one perturbation: the two parameter sets to play against each other */
struct Perturbation {
    std::vector<int8_t> delta; /* +1 / -1 per parameter */
    std::vector<double> plus;
    std::vector<double> minus;
    std::vector<double> c; /* perturbation size per parameter */
};

/* result of the game pairs of one perturbation, from the plus side's point of view */
struct Outcome {
    size_t wins = 0;
    size_t losses = 0;
    size_t draws = 0;

    double score() const
    {
        return static_cast<double>(wins) - static_cast<double>(losses);
    }

    size_t games() const
    {
        return wins + losses + draws;
    }
};

class Optimizer {
public:
    Optimizer(std::vector<Parameter> params, Config config)
        : m_params(std::move(params))
        , m_config(config)
        , m_rng(config.seed)
        , m_momentum(m_params.size(), 0.0)
        , m_velocity(m_params.size(), 0.0)
        , m_stepSize(m_params.size(), 0.0)
        , m_lastSign(m_params.size(), 0)
    {
        for (size_t i = 0; i < m_params.size(); i++) {
            m_stepSize[i] = m_config.adamLearningRate * m_params[i].cEnd;
        }
    }

    const std::vector<Parameter>& parameters() const
    {
        return m_params;
    }

    const Config& config() const
    {
        return m_config;
    }

    size_t iteration() const
    {
        return m_iteration;
    }

    void setIteration(size_t iteration)
    {
        m_iteration = iteration;
    }

    void setValues(const std::vector<double>& values)
    {
        for (size_t i = 0; i < m_params.size() && i < values.size(); i++) {
            m_params[i].value = values[i];
        }
    }

    std::vector<double> values() const
    {
        std::vector<double> v;
        for (const auto& p : m_params) {
            v.push_back(p.value);
        }
        return v;
    }

    /* perturbation size of a parameter at the current iteration (openbench schedule) */
    double c(size_t i) const
    {
        return c(i, m_iteration);
    }

    /* perturbation size of a parameter at the given iteration (openbench schedule) */
    double c(size_t i, size_t iteration) const
    {
        const double N = static_cast<double>(m_config.iterations);
        const double k = static_cast<double>(iteration);
        return m_params[i].cEnd * std::pow(N, m_config.gamma) / std::pow(k + 1.0, m_config.gamma);
    }

    /* the perturbations to play for the next step */
    std::vector<Perturbation> nextPerturbations()
    {
        return perturbationsFor(m_iteration);
    }

    /* the perturbations of the given step around the current values - a step can be started before the
     * steps in front of it have been applied, so their games can be played while those finish */
    std::vector<Perturbation> perturbationsFor(size_t iteration)
    {
        std::vector<Perturbation> out(m_config.method == Method::OpenBench ? 1 : m_config.perturbations);
        std::bernoulli_distribution coin(0.5);

        /* seeded by the iteration, so a resumed tuning plays the same perturbations */
        m_rng.seed(m_config.seed ^ (0x9e3779b97f4a7c15ull * (iteration + 1)));

        for (auto& pert : out) {
            for (size_t i = 0; i < m_params.size(); i++) {
                const auto& p = m_params[i];
                const int8_t d = coin(m_rng) ? 1 : -1;
                const double ci = c(i, iteration);
                pert.delta.push_back(d);
                pert.c.push_back(ci);
                pert.plus.push_back(clampValue(p, p.value + ci * d));
                pert.minus.push_back(clampValue(p, p.value - ci * d));
            }
        }

        return out;
    }

    /* updates theta with the outcomes of the perturbations returned by nextPerturbations */
    void update(const std::vector<Perturbation>& perturbations, const std::vector<Outcome>& outcomes)
    {
        const double N = static_cast<double>(m_config.iterations);
        const double k = static_cast<double>(m_iteration);
        const double A = m_config.aRatio * N;

        if (m_config.method == Method::OpenBench) {
            /* openbench: theta += r_k * c_k * (W - L) * delta, with r_k = a_k / c_k^2 */
            for (size_t j = 0; j < perturbations.size(); j++) {
                for (size_t i = 0; i < m_params.size(); i++) {
                    auto& p = m_params[i];
                    const double a = p.rEnd * p.cEnd * p.cEnd * std::pow(A + N, m_config.alpha);
                    const double ak = a / std::pow(A + k + 1.0, m_config.alpha);
                    const double ck = perturbations[j].c[i];
                    const double r = ak / (ck * ck);
                    p.value = clampContinuous(p, p.value + r * ck * outcomes[j].score() * perturbations[j].delta[i]);
                }
            }
        } else {
            /* gradient estimate (towards better): average over the perturbations of score per game pair * delta / c
             * scaled by c_end so all parameters are in comparable units */
            for (size_t i = 0; i < m_params.size(); i++) {
                auto& p = m_params[i];
                double g = 0.0;
                for (size_t j = 0; j < perturbations.size(); j++) {
                    const double pairs = std::max(1.0, static_cast<double>(outcomes[j].games()) / 2.0);
                    g += outcomes[j].score() / pairs * perturbations[j].delta[i];
                }
                g /= static_cast<double>(perturbations.size());

                if (m_config.method == Method::Adam) {
                    constexpr double b1 = 0.9;
                    constexpr double b2 = 0.999;
                    m_momentum[i] = b1 * m_momentum[i] + (1.0 - b1) * g;
                    m_velocity[i] = b2 * m_velocity[i] + (1.0 - b2) * g * g;
                    const double mHat = m_momentum[i] / (1.0 - std::pow(b1, k + 1.0));
                    const double vHat = m_velocity[i] / (1.0 - std::pow(b2, k + 1.0));

                    /* the step decays like openbench's a_k so the parameters settle towards the end */
                    const double decay = std::pow((A + 1.0) / (A + k + 1.0), m_config.alpha);
                    p.value = clampContinuous(p, p.value + m_stepSize[i] * decay * mHat / (std::sqrt(vHat) + 1e-8));
                } else {
                    const int sign = g > 0.0 ? 1 : (g < 0.0 ? -1 : 0);
                    if (sign != 0) {
                        if (sign == m_lastSign[i]) {
                            m_stepSize[i] = std::min(m_stepSize[i] * 1.2, (p.max - p.min) / 4.0);
                        } else if (m_lastSign[i] != 0) {
                            m_stepSize[i] = std::max(m_stepSize[i] * 0.5, p.cEnd / 50.0);
                        }
                        m_lastSign[i] = sign;
                        p.value = clampContinuous(p, p.value + sign * m_stepSize[i]);
                    }
                }
            }
        }

        m_iteration++;
    }

    /* the full state, so a tuning can be resumed exactly */
    std::string serialize() const
    {
        std::ostringstream out;
        out.precision(17);
        out << "iteration " << m_iteration << "\n";
        const auto line = [&](const char* name, const auto& values) {
            out << name;
            for (const auto v : values) {
                out << " " << v;
            }
            out << "\n";
        };
        line("values", values());
        line("momentum", m_momentum);
        line("velocity", m_velocity);
        line("step", m_stepSize);
        line("sign", m_lastSign);
        return out.str();
    }

    void deserialize(const std::string& text)
    {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string key;
            ls >> key;
            const auto read = [&](auto& values) {
                for (auto& v : values) {
                    ls >> v;
                }
            };

            if (key == "iteration") {
                ls >> m_iteration;
            } else if (key == "values") {
                std::vector<double> v(m_params.size());
                read(v);
                setValues(v);
            } else if (key == "momentum") {
                read(m_momentum);
            } else if (key == "velocity") {
                read(m_velocity);
            } else if (key == "step") {
                read(m_stepSize);
            } else if (key == "sign") {
                read(m_lastSign);
            }
        }
    }

private:
    static double clampContinuous(const Parameter& p, double v)
    {
        return std::clamp(v, p.min, p.max);
    }

    /* the values the engine plays with */
    static double clampValue(const Parameter& p, double v)
    {
        v = std::clamp(v, p.min, p.max);
        return p.isInteger ? std::round(v) : v;
    }

    std::vector<Parameter> m_params;
    Config m_config;
    std::mt19937_64 m_rng;
    size_t m_iteration {};

    std::vector<double> m_momentum;
    std::vector<double> m_velocity;
    std::vector<double> m_stepSize;
    std::vector<int> m_lastSign;
};

constexpr std::string_view toString(Method method)
{
    switch (method) {
    case Method::OpenBench:
        return "openbench";
    case Method::Adam:
        return "adam";
    case Method::Rspsa:
        return "rspsa";
    }
    return "?";
}

}
