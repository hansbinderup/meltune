/* writes a synthetic .mlt file for the command line tests: make_testdata <out.mlt> [positions] */

#include "../unit/helpers.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <out.mlt> [positions]\n", argv[0]);
        return 1;
    }

    const size_t positions = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 20000;
    auto [data, hidden] = test::linearDataset(positions, 1, true);
    data.save(argv[1]);
    return 0;
}
