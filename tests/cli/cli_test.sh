#!/bin/sh
# command line tests for the meltune binary: cli_test.sh <meltune> <make_testdata> <fake_engine>
# posix sh only - also runs in the nix build sandbox

set -u

absolute() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
meltune=$(absolute "$1")
make_testdata=$(absolute "$2")
fake_engine=$(absolute "$3")
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cd "$dir" || exit 1

failures=0
pass() { echo "[ok]   $1"; }
fail() { echo "[FAIL] $1"; failures=$((failures + 1)); }

# expect <description> <expected exit code> <pattern in the output or ""> -- command...
expect() {
    description="$1"; code="$2"; pattern="$3"; shift 4
    output=$("$@" 2>&1)
    actual=$?
    if [ "$actual" -ne "$code" ]; then
        fail "$description (exit code $actual, expected $code)"
        echo "$output" | tail -20
    elif [ -n "$pattern" ] && ! echo "$output" | grep -q -- "$pattern"; then
        fail "$description (no '$pattern' in the output)"
        echo "$output" | tail -20
    else
        pass "$description"
    fi
}

"$make_testdata" data.mlt 20000 || { echo "could not make the test data"; exit 1; }

# tuning
expect "help" 0 "meltune tune" -- "$meltune" --help
expect "no arguments shows the usage" 1 "usage" -- "$meltune"
expect "info shows the trace check" 0 "trace check" -- "$meltune" info data.mlt
expect "info reports a fitted K" 0 "fitted K" -- "$meltune" info data.mlt
expect "tune a few epochs" 0 "best epoch" -- "$meltune" tune data.mlt --epochs 3 --plain --k 1 --json results.json --log log.jsonl
[ -s results.json ] && pass "json results are written" || fail "json results are written"
grep -q '"material"' results.json && pass "json results hold the tables" || fail "json results hold the tables"
[ "$(grep -c '"event":"epoch"' log.jsonl)" -eq 3 ] && pass "the log has a line per epoch" || fail "the log has a line per epoch"
expect "auto stop" 0 "converged\|overfitting" -- "$meltune" tune data.mlt --epochs auto --plain --k 1 --lr 2
expect "unknown option" 1 "unknown" -- "$meltune" tune data.mlt --frobnicate 3
expect "bad value" 1 "invalid value" -- "$meltune" tune data.mlt --epochs lots
expect "missing file" 1 "could not open" -- "$meltune" info missing.mlt
printf 'not a dataset' > junk.mlt
expect "not a dataset" 1 "not a meltune dataset" -- "$meltune" info junk.mlt

# tuning through an engine that answers 'meltune export'
expect "engine info" 0 "trace check" -- "$meltune" info --engine "$fake_engine"
expect "engine tune with the default book" 0 "best epoch" -- "$meltune" tune --engine "$fake_engine" --epochs 2 --plain
grep -q "^// tuned with K 1.0000" fake-tuned.h && pass "the engine's source file and default args are used" || fail "the engine's source file and default args are used"
expect "engine tune with a book, output and kept traces" 0 "best epoch" -- "$meltune" tune --engine "$fake_engine" fake-book.txt --epochs 2 --plain --k 2 --output other.h --traces kept.mlt
grep -q "^// tuned with K 2.0000" other.h && pass "the command line wins over the engine's defaults" || fail "the command line wins over the engine's defaults"
[ -s kept.mlt ] && [ -s kept.mlt.engine ] && pass "--traces keeps the traces" || fail "--traces keeps the traces"
expect "the kept traces tune again" 0 "best epoch" -- "$meltune" tune kept.mlt --epochs 1 --plain --k 1
expect "engine with a missing book" 1 "could not trace" -- "$meltune" tune --engine "$fake_engine" missing.txt --plain
expect "engine tune checks options first" 1 "unknown" -- "$meltune" tune --engine "$fake_engine" --frobnicate 3

# spsa against a fake engine and a fake fastchess
cat > engine.sh <<'ENGINE'
#!/bin/sh
while read -r line; do
    case "$line" in
        uci) echo "id name fake"
             echo "option name Hash type spin default 16 min 1 max 1024"
             echo "option name UCI_Chess960 type check default false"
             echo "option name margin type spin default 50 min 0 max 100"
             echo "uciok" ;;
        quit) exit 0 ;;
    esac
done
ENGINE
# the plus side wins when its margin is higher than the minus side's
cat > fastchess.sh <<'FASTCHESS'
#!/bin/sh
plus=""; minus=""
for arg in "$@"; do
    case "$arg" in
        option.margin=*) value=${arg#option.margin=}; if [ -z "$plus" ]; then plus=$value; else minus=$value; fi ;;
    esac
done
if [ "${plus%%.*}" -gt "${minus%%.*}" ]; then
    echo "Games: 16, Wins: 7, Losses: 2, Draws: 7, Points: 10.5"
else
    echo "Games: 16, Wins: 2, Losses: 7, Draws: 7, Points: 5.5"
fi
FASTCHESS
chmod +x engine.sh fastchess.sh

expect "engine without the command" 1 "didn't answer" -- "$meltune" tune --engine ./engine.sh --plain

expect "spsa help" 0 "fastchess" -- "$meltune" spsa --help
expect "spsa runs" 0 "" -- "$meltune" spsa --engine ./engine.sh --fastchess ./fastchess.sh --iterations 20 --plain --concurrency 2
[ -s spsa-values.txt ] && pass "spsa writes the values" || fail "spsa writes the values"
grep -q "^margin, int" spsa-values.txt && pass "spsa values are in the openbench format" || fail "spsa values are in the openbench format"
value=$(sed -n 's/^margin, int, \([0-9]*\).*/\1/p' spsa-values.txt)
[ "${value:-0}" -gt 50 ] && pass "spsa moves towards the winning side ($value)" || fail "spsa moves towards the winning side (${value:-none})"
grep -q "^iteration 20" spsa-state.txt && pass "spsa saves its state" || fail "spsa saves its state"
expect "spsa resumes" 0 "" -- "$meltune" spsa --engine ./engine.sh --fastchess ./fastchess.sh --iterations 25 --plain --concurrency 2
grep -q "^iteration 25" spsa-state.txt && pass "spsa resumes from its state" || fail "spsa resumes from its state"
expect "spsa chess960" 0 "" -- "$meltune" spsa --engine ./engine.sh --fastchess ./fastchess.sh --iterations 2 --plain --variant frc --state frc-state.txt --out frc-values.txt
expect "spsa needs an engine" 1 "usage" -- "$meltune" spsa
expect "spsa unknown method" 1 "unknown method" -- "$meltune" spsa --engine ./engine.sh --method sgd

echo
if [ "$failures" -ne 0 ]; then
    echo "$failures failed"
    exit 1
fi
echo "all passed"
