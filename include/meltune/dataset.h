#pragma once

/*
 * meltune - dataset
 *
 * a dataset holds the traced positions in a compact CSR layout (all coefficients of all positions
 * in one contiguous array) together with the term layout and the engine's current values.
 *
 * evaluation of a position:
 *
 *   E = mgFactor * sum(w * mg[i]) + egFactor * sum(w * eg[i]) + offset          (linear terms)
 *     + sum over group instances: sign * (mgFactor * f_mg(x_mg) + egFactor * f_eg(x_eg))
 *
 * or, written per phase (s = the mg or eg score before the phase factors):
 *
 *   s = sum(w * value) + sum over group instances: sign * f(x)
 *   s += sign(s) * clamp(c, -|s|, high)          (complexity, only if enabled for the phase)
 *   E = mgFactor * s_mg + egFactor * s_eg + offset
 *
 * complexity (also known as initiative / winnable) moves a score towards or away from a draw:
 * c = sum(w * value) over the complexity coefficients of the position, and the adjustment can at
 * most bring the score to 0, never change its sign. eg. Ethereal style: eg only, high = infinity.
 * Stockfish 11 style mg: high = 0 (the mg score can only shrink).
 *
 * a group is a non linear term: its inputs are summed (x = sum(w * value)) and the sum is
 * transformed, eg. king safety: x is the king danger and f_mg(x) = -max(x, 0)^2 / 720. a position
 * has one instance of a group for each place it's applied (eg. once per king, with sign +1 for
 * white's king and -1 for black's).
 *
 * a dataset can be built in memory (Dataset::add) or streamed to / loaded from a .mlt file, which
 * is how an engine hands its traces to the standalone tuner. the file format (little endian):
 *
 *   header:
 *     char[8]   magic "MELTUNE2"
 *     u32       number of term tables
 *     per table: u16 name length, name bytes, u32 size
 *     f64[2*P]  current values, mg[0..P) then eg[0..P)     (P = sum of all table sizes)
 *     u32       number of groups
 *     per group: u16 name length, name bytes, then for mg and eg: f64 scale, i32 power, f64 divisor, f64 low, f64 high
 *     complexity: for mg and eg: u8 enabled, f64 high
 *   then until end of file, per position:
 *     f32       result            (0.0 loss, 0.5 draw, 1.0 win - white's point of view)
 *     f32       score             (search score in engine units, white's pov - NaN when unknown)
 *     f32       mg factor         (everything the engine multiplies the mg score with: phase, ...)
 *     f32       eg factor         (same for eg: phase, eg scale factor, 50 move scaling, ...)
 *     f32       offset            (untraced part of the evaluation, white's pov - added as is)
 *     f32       static eval       (the engine's static evaluation, white's pov)
 *     u16       number of coefficients, then per coefficient: u16 parameter index, i16 weight
 *     u8        number of group instances, then per instance:
 *               u16 group, i8 sign, u16 number of coefficients, coefficients as above
 *     u16       number of complexity coefficients, coefficients as above
 *
 * files with the magic "MELTUNE1" (no groups) are read as well.
 */

#include "meltune/trace.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace meltune {

inline constexpr char s_fileMagic[8] = { 'M', 'E', 'L', 'T', 'U', 'N', 'E', '2' };
inline constexpr char s_fileMagicV1[8] = { 'M', 'E', 'L', 'T', 'U', 'N', 'E', '1' };
inline constexpr size_t s_maxParameters = std::numeric_limits<uint16_t>::max() + 1;

enum Phase : uint8_t {
    Mg = 0,
    Eg = 1,
};

struct Coefficient {
    uint16_t index;
    int16_t weight;
};

/* f(x) = scale * clamp(x, low, high)^power / divisor - power is 1 or 2 */
struct Transform {
    double scale = 1.0;
    int32_t power = 1;
    double divisor = 1.0;
    double low = -std::numeric_limits<double>::infinity();
    double high = std::numeric_limits<double>::infinity();

    double operator()(double x) const
    {
        const double c = std::clamp(x, low, high);
        return scale * (power == 2 ? c * c : c) / divisor;
    }

    /* df/dx - 0 where x is clamped */
    double derivative(double x) const
    {
        if (x <= low || x >= high) {
            return 0.0;
        }
        return scale * (power == 2 ? 2.0 * x : 1.0) / divisor;
    }
};

/* a non linear term, eg. king safety */
struct Group {
    std::string name;
    Transform mg;
    Transform eg;
};

/* complexity of one phase: s += sign(s) * clamp(c, -|s|, high) */
struct ComplexityPhase {
    bool enabled = false;
    double high = std::numeric_limits<double>::infinity();

    /* the adjusted score */
    double operator()(double s, double c) const
    {
        if (!enabled) {
            return s;
        }
        const double sign = (s > 0.0) - (s < 0.0);
        return s + sign * std::min(std::max(c, -std::abs(s)), high);
    }

    /* d(adjusted score)/ds and d(adjusted score)/dc */
    std::pair<double, double> derivatives(double s, double c) const
    {
        if (!enabled) {
            return { 1.0, 0.0 };
        }
        /* strictly below: at s = 0 and c = 0 (eg. everything starts from 0) the score must still be able to move */
        if (c < -std::abs(s)) {
            return { 0.0, 0.0 }; /* clamped to 0 */
        }
        if (c >= high) {
            return { 1.0, 0.0 };
        }
        return { 1.0, static_cast<double>((s > 0.0) - (s < 0.0)) };
    }
};

struct Complexity {
    ComplexityPhase mg;
    ComplexityPhase eg;

    bool enabled() const
    {
        return mg.enabled || eg.enabled;
    }
};

/* everything about a position except its coefficients */
struct PositionInfo {
    float result;
    float score = std::numeric_limits<float>::quiet_NaN();
    float mgFactor;
    float egFactor;
    float offset = 0.0f;
    float staticEval;
};

/* a named table of parameters as seen by the tuner */
struct Table {
    std::string name;
    uint32_t size;
    uint32_t offset; /* index of the first parameter */
};

/* the term layout of an engine: tables + the values the engine currently uses + non linear groups */
struct Layout {
    std::vector<Table> tables;
    std::vector<double> current; /* 2 * parameters: mg values followed by eg values */
    std::vector<Group> groups;
    Complexity complexity;

    size_t parameters() const
    {
        return tables.empty() ? 0 : tables.back().offset + tables.back().size;
    }

    template<size_t N>
    static Layout fromInfos(const std::array<TermInfo, N>& infos)
    {
        Layout layout;
        uint32_t offset = 0;
        for (const auto& info : infos) {
            layout.tables.push_back({ std::string(info.name), info.size, offset });
            offset += info.size;
        }

        if (offset > s_maxParameters) {
            throw std::runtime_error("meltune: too many parameters (max 65536 per phase)");
        }

        layout.current.assign(2 * offset, 0.0);
        return layout;
    }

    void setCurrent(size_t index, double mg, double eg)
    {
        current[index] = mg;
        current[parameters() + index] = eg;
    }

    /* returns the index of the new group */
    uint16_t addGroup(Group group)
    {
        groups.push_back(std::move(group));
        return static_cast<uint16_t>(groups.size() - 1);
    }

    /* "psqtKnights[12]" */
    std::string parameterName(size_t index) const
    {
        for (const auto& table : tables) {
            if (index < table.offset + table.size) {
                return table.size == 1 ? table.name : table.name + "[" + std::to_string(index - table.offset) + "]";
            }
        }

        return "?";
    }
};

/* one application of a group in a position, as given by the engine */
struct GroupTrace {
    uint16_t group;
    int8_t sign; /* +1: added to white's score, -1: to black's */
    std::span<const int16_t> trace; /* dense trace of the group's inputs (same layout as the linear trace) */
};

/* one application of a group in a position, as stored */
struct GroupInstance {
    uint16_t group;
    int8_t sign;
    uint64_t begin; /* coefficients [begin, end) in Dataset::groupCoefficients */
    uint64_t end;
};

namespace detail {

struct FileCloser {
    void operator()(std::FILE* f) const
    {
        std::fclose(f);
    }
};

using File = std::unique_ptr<std::FILE, FileCloser>;

inline File openFile(const std::string& path, const char* mode)
{
    File f(std::fopen(path.c_str(), mode));
    if (!f) {
        throw std::runtime_error("meltune: could not open " + path);
    }

    return f;
}

template<typename T>
void writeValue(std::FILE* f, const T& value)
{
    std::fwrite(&value, sizeof(T), 1, f);
}

template<typename T>
T readValue(const uint8_t*& ptr, const uint8_t* end)
{
    if (static_cast<size_t>(end - ptr) < sizeof(T)) {
        throw std::runtime_error("meltune: unexpected end of dataset file");
    }

    T value;
    std::memcpy(&value, ptr, sizeof(T));
    ptr += sizeof(T);
    return value;
}

inline std::string readString(const uint8_t*& ptr, const uint8_t* end)
{
    const auto length = readValue<uint16_t>(ptr, end);
    if (static_cast<size_t>(end - ptr) < length) {
        throw std::runtime_error("meltune: unexpected end of dataset file");
    }

    std::string s(reinterpret_cast<const char*>(ptr), length);
    ptr += length;
    return s;
}

inline void writeString(std::FILE* f, const std::string& s)
{
    writeValue<uint16_t>(f, static_cast<uint16_t>(s.size()));
    std::fwrite(s.data(), 1, s.size(), f);
}

inline void writeTransform(std::FILE* f, const Transform& t)
{
    writeValue(f, t.scale);
    writeValue(f, t.power);
    writeValue(f, t.divisor);
    writeValue(f, t.low);
    writeValue(f, t.high);
}

inline Transform readTransform(const uint8_t*& ptr, const uint8_t* end)
{
    Transform t;
    t.scale = readValue<double>(ptr, end);
    t.power = readValue<int32_t>(ptr, end);
    t.divisor = readValue<double>(ptr, end);
    t.low = readValue<double>(ptr, end);
    t.high = readValue<double>(ptr, end);
    return t;
}

/* turns a dense trace into its non zero coefficients */
inline void sparsify(std::span<const int16_t> trace, std::vector<Coefficient>& out)
{
    for (size_t i = 0; i < trace.size(); i++) {
        if (trace[i] != 0) {
            out.push_back({ static_cast<uint16_t>(i), trace[i] });
        }
    }
}

inline void readCoefficients(const uint8_t*& ptr, const uint8_t* end, std::vector<Coefficient>& out, size_t parameters)
{
    const auto count = readValue<uint16_t>(ptr, end);
    if (static_cast<size_t>(end - ptr) < count * sizeof(Coefficient)) {
        throw std::runtime_error("meltune: unexpected end of dataset file");
    }

    const size_t first = out.size();
    out.resize(first + count);
    if (count > 0) {
        std::memcpy(out.data() + first, ptr, count * sizeof(Coefficient));
    }
    ptr += count * sizeof(Coefficient);

    for (size_t i = first; i < out.size(); i++) {
        if (out[i].index >= parameters) {
            throw std::runtime_error("meltune: dataset refers to a parameter outside the layout");
        }
    }
}

inline void writeCoefficients(std::FILE* f, std::span<const Coefficient> coefficients)
{
    if (coefficients.size() > std::numeric_limits<uint16_t>::max()) {
        throw std::runtime_error("meltune: more than 65535 non zero coefficients in one trace");
    }
    writeValue<uint16_t>(f, static_cast<uint16_t>(coefficients.size()));
    if (!coefficients.empty()) {
        std::fwrite(coefficients.data(), sizeof(Coefficient), coefficients.size(), f);
    }
}

inline void writeHeader(std::FILE* f, const Layout& layout)
{
    std::fwrite(s_fileMagic, 1, sizeof(s_fileMagic), f);
    writeValue<uint32_t>(f, static_cast<uint32_t>(layout.tables.size()));
    for (const auto& table : layout.tables) {
        writeString(f, table.name);
        writeValue<uint32_t>(f, table.size);
    }

    std::fwrite(layout.current.data(), sizeof(double), layout.current.size(), f);

    writeValue<uint32_t>(f, static_cast<uint32_t>(layout.groups.size()));
    for (const auto& group : layout.groups) {
        writeString(f, group.name);
        writeTransform(f, group.mg);
        writeTransform(f, group.eg);
    }

    for (const auto* phase : { &layout.complexity.mg, &layout.complexity.eg }) {
        writeValue<uint8_t>(f, phase->enabled ? 1 : 0);
        writeValue<double>(f, phase->high);
    }
}

inline void writeInfo(std::FILE* f, const PositionInfo& info)
{
    const float values[] = { info.result, info.score, info.mgFactor, info.egFactor, info.offset, info.staticEval };
    std::fwrite(values, sizeof(float), std::size(values), f);
}

}

class Dataset;

/*
 * streams traced positions to a .mlt file - used by the engine's tracing build
 * memory usage is constant, so arbitrarily large data sets can be exported
 */
class TraceWriter {
public:
    TraceWriter(const std::string& path, const Layout& layout)
        : m_file(detail::openFile(path, "wb"))
        , m_parameters(layout.parameters())
        , m_groups(layout.groups.size())
    {
        detail::writeHeader(m_file.get(), layout);
    }

    void add(const PositionInfo& info, std::span<const int16_t> trace, std::span<const GroupTrace> groups = {},
        std::span<const int16_t> complexity = {})
    {
        if (trace.size() != m_parameters || (!complexity.empty() && complexity.size() != m_parameters)) {
            throw std::runtime_error("meltune: trace size does not match the layout");
        }
        if (groups.size() > std::numeric_limits<uint8_t>::max()) {
            throw std::runtime_error("meltune: more than 255 group instances in one position");
        }
        for (const auto& g : groups) {
            if (g.trace.size() != m_parameters || g.group >= m_groups) {
                throw std::runtime_error("meltune: group trace does not match the layout");
            }
        }

        detail::writeInfo(m_file.get(), info);

        m_buffer.clear();
        detail::sparsify(trace, m_buffer);
        detail::writeCoefficients(m_file.get(), m_buffer);

        detail::writeValue<uint8_t>(m_file.get(), static_cast<uint8_t>(groups.size()));
        for (const auto& g : groups) {
            m_buffer.clear();
            detail::sparsify(g.trace, m_buffer);
            detail::writeValue<uint16_t>(m_file.get(), g.group);
            detail::writeValue<int8_t>(m_file.get(), g.sign);
            detail::writeCoefficients(m_file.get(), m_buffer);
        }

        m_buffer.clear();
        detail::sparsify(complexity, m_buffer);
        detail::writeCoefficients(m_file.get(), m_buffer);

        m_count++;
    }

    /* writes all positions of a data set with the same layout */
    void addFrom(const Dataset& data);

    size_t count() const
    {
        return m_count;
    }

private:
    detail::File m_file;
    size_t m_parameters;
    size_t m_groups;
    size_t m_count {};
    std::vector<Coefficient> m_buffer;
};

/*
 * all positions in memory, struct of arrays + CSR coefficients
 * position i owns coefficients [begin[i], begin[i + 1]), group instances [instanceBegin[i], instanceBegin[i + 1])
 * and complexity coefficients [complexityBegin[i], complexityBegin[i + 1])
 */
class Dataset {
public:
    Layout layout;

    std::vector<float> result;
    std::vector<float> score;
    std::vector<float> mgFactor;
    std::vector<float> egFactor;
    std::vector<float> offset;
    std::vector<float> staticEval;
    std::vector<uint64_t> begin { 0 };
    std::vector<Coefficient> coefficients;

    std::vector<uint64_t> instanceBegin { 0 };
    std::vector<GroupInstance> instances;
    std::vector<Coefficient> groupCoefficients;

    std::vector<uint64_t> complexityBegin { 0 };
    std::vector<Coefficient> complexityCoefficients;

    Dataset() = default;
    explicit Dataset(Layout l)
        : layout(std::move(l))
    {
    }

    size_t size() const
    {
        return result.size();
    }

    size_t parameters() const
    {
        return layout.parameters();
    }

    bool hasScores() const
    {
        return !score.empty() && !std::isnan(score.front());
    }

    bool hasGroups() const
    {
        return !instances.empty();
    }

    std::span<const Coefficient> coefficientsOf(size_t i) const
    {
        return { coefficients.data() + begin[i], coefficients.data() + begin[i + 1] };
    }

    bool hasComplexity() const
    {
        return layout.complexity.enabled();
    }

    std::span<const Coefficient> complexityOf(size_t i) const
    {
        return { complexityCoefficients.data() + complexityBegin[i], complexityCoefficients.data() + complexityBegin[i + 1] };
    }

    std::span<const GroupInstance> instancesOf(size_t i) const
    {
        return { instances.data() + instanceBegin[i], instances.data() + instanceBegin[i + 1] };
    }

    std::span<const Coefficient> coefficientsOf(const GroupInstance& instance) const
    {
        return { groupCoefficients.data() + instance.begin, groupCoefficients.data() + instance.end };
    }

    void reserve(size_t positions, size_t coefficientsPerPosition = 64)
    {
        for (auto* v : { &result, &score, &mgFactor, &egFactor, &offset, &staticEval }) {
            v->reserve(positions);
        }

        begin.reserve(positions + 1);
        instanceBegin.reserve(positions + 1);
        complexityBegin.reserve(positions + 1);
        coefficients.reserve(positions * coefficientsPerPosition);
    }

    /* adds a position from dense traces (see flatTrace) */
    void add(const PositionInfo& info, std::span<const int16_t> trace, std::span<const GroupTrace> groups = {},
        std::span<const int16_t> complexity = {})
    {
        if (trace.size() != parameters() || (!complexity.empty() && complexity.size() != parameters())) {
            throw std::runtime_error("meltune: trace size does not match the layout");
        }
        if (groups.size() > std::numeric_limits<uint8_t>::max()) {
            throw std::runtime_error("meltune: more than 255 group instances in one position");
        }
        for (const auto& g : groups) {
            if (g.trace.size() != parameters() || g.group >= layout.groups.size()) {
                throw std::runtime_error("meltune: group trace does not match the layout");
            }
        }

        detail::sparsify(trace, coefficients);
        for (const auto& g : groups) {
            const uint64_t first = groupCoefficients.size();
            detail::sparsify(g.trace, groupCoefficients);
            instances.push_back({ g.group, g.sign, first, groupCoefficients.size() });
        }
        detail::sparsify(complexity, complexityCoefficients);

        pushInfo(info);
    }

    /* copies position i of another dataset with the same layout */
    void addFrom(const Dataset& other, size_t i)
    {
        const auto coeffs = other.coefficientsOf(i);
        coefficients.insert(coefficients.end(), coeffs.begin(), coeffs.end());

        for (const auto& instance : other.instancesOf(i)) {
            const auto groupCoeffs = other.coefficientsOf(instance);
            const uint64_t first = groupCoefficients.size();
            groupCoefficients.insert(groupCoefficients.end(), groupCoeffs.begin(), groupCoeffs.end());
            instances.push_back({ instance.group, instance.sign, first, groupCoefficients.size() });
        }

        const auto complexityCoeffs = other.complexityOf(i);
        complexityCoefficients.insert(complexityCoefficients.end(), complexityCoeffs.begin(), complexityCoeffs.end());

        pushInfo(other.info(i));
    }

    /* appends all positions of another dataset with the same layout */
    void append(const Dataset& other)
    {
        if (other.parameters() != parameters() || other.layout.groups.size() != layout.groups.size()) {
            throw std::runtime_error("meltune: appending a data set with another layout");
        }

        const uint64_t coefficientBase = coefficients.size();
        const uint64_t instanceBase = instances.size();
        const uint64_t groupBase = groupCoefficients.size();
        const uint64_t complexityBase = complexityCoefficients.size();

        coefficients.insert(coefficients.end(), other.coefficients.begin(), other.coefficients.end());
        groupCoefficients.insert(groupCoefficients.end(), other.groupCoefficients.begin(), other.groupCoefficients.end());
        complexityCoefficients.insert(complexityCoefficients.end(), other.complexityCoefficients.begin(), other.complexityCoefficients.end());
        for (auto instance : other.instances) {
            instance.begin += groupBase;
            instance.end += groupBase;
            instances.push_back(instance);
        }

        for (const auto& [to, from] : { std::pair { &result, &other.result }, std::pair { &score, &other.score }, std::pair { &mgFactor, &other.mgFactor },
                 std::pair { &egFactor, &other.egFactor }, std::pair { &offset, &other.offset }, std::pair { &staticEval, &other.staticEval } }) {
            to->insert(to->end(), from->begin(), from->end());
        }

        for (size_t i = 1; i < other.begin.size(); i++) {
            begin.push_back(coefficientBase + other.begin[i]);
            instanceBegin.push_back(instanceBase + other.instanceBegin[i]);
            complexityBegin.push_back(complexityBase + other.complexityBegin[i]);
        }
    }

    /* writes position i to an open .mlt file */
    void writePosition(std::FILE* f, size_t i) const
    {
        detail::writeInfo(f, info(i));
        detail::writeCoefficients(f, coefficientsOf(i));

        const auto inst = instancesOf(i);
        detail::writeValue<uint8_t>(f, static_cast<uint8_t>(inst.size()));
        for (const auto& instance : inst) {
            detail::writeValue<uint16_t>(f, instance.group);
            detail::writeValue<int8_t>(f, instance.sign);
            detail::writeCoefficients(f, coefficientsOf(instance));
        }
        detail::writeCoefficients(f, complexityOf(i));
    }

    void save(const std::string& path) const
    {
        const auto f = detail::openFile(path, "wb");
        detail::writeHeader(f.get(), layout);

        for (size_t i = 0; i < size(); i++) {
            writePosition(f.get(), i);
        }
    }

    static Dataset load(const std::string& path, size_t maxPositions = std::numeric_limits<size_t>::max())
    {
        const auto f = detail::openFile(path, "rb");

        std::fseek(f.get(), 0, SEEK_END);
        const long fileSize = std::ftell(f.get());
        std::fseek(f.get(), 0, SEEK_SET);

        std::vector<uint8_t> bytes(static_cast<size_t>(fileSize));
        if (std::fread(bytes.data(), 1, bytes.size(), f.get()) != bytes.size()) {
            throw std::runtime_error("meltune: could not read " + path);
        }

        const uint8_t* ptr = bytes.data();
        const uint8_t* end = ptr + bytes.size();

        if (bytes.size() < sizeof(s_fileMagic)) {
            throw std::runtime_error("meltune: " + path + " is not a meltune dataset");
        }

        const bool v1 = std::memcmp(ptr, s_fileMagicV1, sizeof(s_fileMagicV1)) == 0;
        if (!v1 && std::memcmp(ptr, s_fileMagic, sizeof(s_fileMagic)) != 0) {
            throw std::runtime_error("meltune: " + path + " is not a meltune dataset");
        }
        ptr += sizeof(s_fileMagic);

        Layout layout;
        const auto tables = detail::readValue<uint32_t>(ptr, end);
        uint32_t offset = 0;
        for (uint32_t t = 0; t < tables; t++) {
            std::string name = detail::readString(ptr, end);
            const auto size = detail::readValue<uint32_t>(ptr, end);
            layout.tables.push_back({ std::move(name), size, offset });
            offset += size;
        }

        layout.current.resize(2 * offset);
        for (auto& v : layout.current) {
            v = detail::readValue<double>(ptr, end);
        }

        if (!v1) {
            const auto groups = detail::readValue<uint32_t>(ptr, end);
            for (uint32_t g = 0; g < groups; g++) {
                Group group;
                group.name = detail::readString(ptr, end);
                group.mg = detail::readTransform(ptr, end);
                group.eg = detail::readTransform(ptr, end);
                layout.groups.push_back(std::move(group));
            }

            for (auto* phase : { &layout.complexity.mg, &layout.complexity.eg }) {
                phase->enabled = detail::readValue<uint8_t>(ptr, end) != 0;
                phase->high = detail::readValue<double>(ptr, end);
            }
        }

        Dataset data(std::move(layout));

        /* rough estimate to avoid reallocations: 6 floats + counts + ~48 coefficients per position */
        data.reserve(std::min<size_t>(maxPositions, static_cast<size_t>(end - ptr) / (27 + 48 * 4) + 1), 48);

        while (ptr < end && data.size() < maxPositions) {
            PositionInfo info;
            info.result = detail::readValue<float>(ptr, end);
            info.score = detail::readValue<float>(ptr, end);
            info.mgFactor = detail::readValue<float>(ptr, end);
            info.egFactor = detail::readValue<float>(ptr, end);
            info.offset = detail::readValue<float>(ptr, end);
            info.staticEval = detail::readValue<float>(ptr, end);

            detail::readCoefficients(ptr, end, data.coefficients, data.parameters());

            if (!v1) {
                const auto count = detail::readValue<uint8_t>(ptr, end);
                for (uint8_t n = 0; n < count; n++) {
                    const auto group = detail::readValue<uint16_t>(ptr, end);
                    const auto sign = detail::readValue<int8_t>(ptr, end);
                    if (group >= data.layout.groups.size()) {
                        throw std::runtime_error("meltune: dataset refers to an unknown group");
                    }

                    const uint64_t first = data.groupCoefficients.size();
                    detail::readCoefficients(ptr, end, data.groupCoefficients, data.parameters());
                    data.instances.push_back({ group, sign, first, data.groupCoefficients.size() });
                }

                detail::readCoefficients(ptr, end, data.complexityCoefficients, data.parameters());
            }

            data.pushInfo(info);
        }

        return data;
    }

    PositionInfo info(size_t i) const
    {
        return { result[i], score[i], mgFactor[i], egFactor[i], offset[i], staticEval[i] };
    }

    /* reorders all positions with a fixed seed - batches become random samples while staying contiguous */
    void shuffle(uint64_t seed)
    {
        std::vector<size_t> order(size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937_64 rng { seed };
        std::shuffle(order.begin(), order.end(), rng);

        Dataset shuffled(layout);
        shuffled.reserve(size(), coefficients.size() / std::max<size_t>(size(), 1) + 1);
        for (const size_t i : order) {
            shuffled.addFrom(*this, i);
        }

        *this = std::move(shuffled);
    }

    /* moves the positions [first, size) into a new dataset - eg. to split off a validation set */
    Dataset splitOff(size_t first)
    {
        Dataset tail(layout);
        tail.reserve(size() - first, coefficients.size() / std::max<size_t>(size(), 1) + 1);
        for (size_t i = first; i < size(); i++) {
            tail.addFrom(*this, i);
        }

        Dataset head(layout);
        head.reserve(first, coefficients.size() / std::max<size_t>(size(), 1) + 1);
        for (size_t i = 0; i < first; i++) {
            head.addFrom(*this, i);
        }

        *this = std::move(head);
        return tail;
    }

private:
    void pushInfo(const PositionInfo& info)
    {
        result.push_back(info.result);
        score.push_back(info.score);
        mgFactor.push_back(info.mgFactor);
        egFactor.push_back(info.egFactor);
        offset.push_back(info.offset);
        staticEval.push_back(info.staticEval);
        begin.push_back(coefficients.size());
        instanceBegin.push_back(instances.size());
        complexityBegin.push_back(complexityCoefficients.size());
    }
};

inline void TraceWriter::addFrom(const Dataset& data)
{
    if (data.parameters() != m_parameters || data.layout.groups.size() != m_groups) {
        throw std::runtime_error("meltune: data set does not match the layout");
    }

    for (size_t i = 0; i < data.size(); i++) {
        data.writePosition(m_file.get(), i);
    }

    m_count += data.size();
}

}
