#pragma once

/* meltune - the 960 starting positions of Chess960 (Scharnagl numbering), used as openings for FRC tuning */

#include <array>
#include <string>
#include <vector>

namespace meltune::chess960 {

/* back rank (white, a-h) of position n in [0, 960) */
inline std::string backRank(int n)
{
    std::array<char, 8> rank {};
    const auto placeOnFree = [&](int index, char piece) {
        for (int square = 0; square < 8; square++) {
            if (rank[square] == 0 && index-- == 0) {
                rank[square] = piece;
                return;
            }
        }
    };

    rank[(n % 4) * 2 + 1] = 'B'; /* light square bishop */
    n /= 4;
    rank[(n % 4) * 2] = 'B'; /* dark square bishop */
    n /= 4;
    placeOnFree(n % 6, 'Q');
    n /= 6;

    /* the remaining 5 free squares get two knights - one of 10 combinations */
    static constexpr std::array<std::array<int, 2>, 10> knights { { { 0, 1 }, { 0, 2 }, { 0, 3 }, { 0, 4 }, { 1, 2 }, { 1, 3 }, { 1, 4 }, { 2, 3 }, { 2, 4 }, { 3, 4 } } };
    const auto [k1, k2] = knights[n];
    placeOnFree(k2, 'N'); /* the higher index first, so the lower one isn't shifted */
    placeOnFree(k1, 'N');

    /* rook, king, rook on the last three free squares */
    placeOnFree(0, 'R');
    placeOnFree(0, 'K');
    placeOnFree(0, 'R');

    return { rank.begin(), rank.end() };
}

/* X-FEN of position n - castling uses the rook files (shredder notation) */
inline std::string fen(int n)
{
    const std::string white = backRank(n);
    std::string black = white;
    for (auto& c : black) {
        c = static_cast<char>(c - 'A' + 'a');
    }

    std::string castling;
    for (int f = 7; f >= 0; f--) {
        if (white[f] == 'R') {
            castling += static_cast<char>('A' + f);
        }
    }
    std::string blackCastling;
    for (const char c : castling) {
        blackCastling += static_cast<char>(c - 'A' + 'a');
    }

    return black + "/pppppppp/8/8/8/8/PPPPPPPP/" + white + " w " + castling + blackCastling + " - 0 1";
}

inline std::vector<std::string> allFens()
{
    std::vector<std::string> fens;
    for (int n = 0; n < 960; n++) {
        fens.push_back(fen(n));
    }
    return fens;
}

}
