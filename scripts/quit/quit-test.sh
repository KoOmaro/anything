#!/bin/bash
# Quits the program while it is in the middle of indexing, and looks at how
# long it takes to be gone: a program that is told to quit is to be gone
# at once, however large its index is and whatever it was doing, with
# nothing of it left running, and with an index that it takes up again
# where it stopped.
#
#   scripts/quit/quit-test.sh <folder of the built programs, or Anything.app> <folder for logs>
#
# On a Mac the application is started as from the Finder; on Linux, on a
# screen of its own that nobody sees (which takes Xvfb). Everything it
# indexes and writes is in a folder of its own that this makes. Needs
# python3 for the files to index, and perl for the time.
#
# In the environment, if something else is wanted:
#   QUIT_FILES_MB   how much text there is to index (600)
#   QUIT_AT_MB      how large the index is to be when the program is told
#                   to quit (150)
#   QUIT_WITHIN     the seconds the program has to be gone in (10)
set -u

given=$(cd "${1:?the folder of the built programs, or the application}" && pwd)
out=${2:?where to put logs}
mkdir -p "$out"
out=$(cd "$out" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$(mktemp -d)" && pwd -P)
data="$work/data"
files="$work/files"
files_mb=${QUIT_FILES_MB:-600}
at_mb=${QUIT_AT_MB:-150}
limit=${QUIT_WITHIN:-10}
failures=0
mac=
case "$given" in
    *.app)
        mac=yes
        bin="$given/Contents/MacOS/anything"
        cli="$given/Contents/MacOS/anything-cli"
        ;;
    *)
        bin="$given/anything"
        cli="$given/anything-cli"
        ;;
esac

say() { printf '\n== %s\n' "$*"; }
ok() { echo "ok: $*"; }
bad() {
    echo "::error::$*"
    failures=$((failures + 1))
}
check() {
    local what=$1
    shift
    if "$@"; then ok "$what"; else bad "not so: $what"; fi
}
now() { perl -MTime::HiRes=time -e 'printf "%.2f\n", time'; }
since() { perl -e 'printf "%.1f\n", $ARGV[1] - $ARGV[0]' "$1" "$(now)"; }
# ours <command>...: run with a home of its own, so that nothing of whoever
# runs this is read or written. (On a Mac the folder for the index, which
# the program is told, is all that it writes to.)
ours() {
    if [ -n "$mac" ]; then
        "$@"
    else
        HOME="$work/home" XDG_DATA_HOME="$work/xdg-data" XDG_CONFIG_HOME="$work/xdg-config" \
            LIBGL_ALWAYS_SOFTWARE=1 "$@"
    fi
}
# The program itself, and whatever it started (it reads documents in
# processes of their own, which are the same program).
running() { pgrep -f "$bin --data-dir $data" > /dev/null; }
anything_left() { pgrep -f "$bin" > /dev/null; }
nothing_left() { ! anything_left; }
index_mb() { echo $(($(du -sk "$data" 2> /dev/null | cut -f1) / 1024)); }
log_file() { find "$data" -name '*.log' | head -n 1; }
start() {
    if [ -n "$mac" ]; then
        open -n "$given" --args --data-dir "$data"
    else
        ours "$bin" --data-dir "$data" >> "$out/program.txt" 2>&1 &
    fi
}
# up_within <seconds>: the program runs and answers.
up_within() {
    local n=0
    until running && [ -n "$(log_file)" ]; do
        n=$((n + 1))
        [ "$n" -ge $(($1 * 5)) ] && return 1
        sleep 0.2
    done
}
# quit_and_time: tell the program to quit; says after how many seconds it
# was gone, the program and everything it started.
quit_and_time() {
    local asked n=0
    asked=$(now)
    ours "$bin" --data-dir "$data" --quit
    while anything_left && [ "$n" -lt 1200 ]; do
        sleep 0.1
        n=$((n + 1))
    done
    took=$(since "$asked")
    if anything_left; then
        bad "still there after $took seconds:"
        pgrep -fl "$bin"
        pkill -9 -f "$bin"
        sleep 1
        return 1
    fi
}
in_time() { perl -e 'exit($ARGV[0] <= $ARGV[1] ? 0 : 1)' "$took" "$limit"; }
# What the program wrote down about its ending.
its_ending() {
    grep -E "the index is closed|Anything ends|panic" "$(log_file)" | tail -n 3 | sed 's/^/   /'
}

screen=
if [ -z "$mac" ]; then
    command -v Xvfb > /dev/null || {
        echo "there is no Xvfb here to show the window on"
        exit 1
    }
    export DISPLAY=:86
    unset WAYLAND_DISPLAY WAYLAND_SOCKET
    Xvfb "$DISPLAY" -screen 0 1400x900x24 -nolisten tcp > /dev/null 2>&1 &
    screen=$!
    sleep 1
fi

say "Files to index: $files_mb MB of text"
made=$(now)
word=$(python3 "$here/make_files.py" "$files" "$files_mb") || exit 1
echo "$(find "$files" -type f | wc -l | tr -d ' ') files, made in $(since "$made") s; in all of them: $word"
mkdir -p "$data"
printf '{"roots":["%s"]}\n' "$files" > "$data/config.json"

say "Started, and told to quit in the middle of indexing"
start
check "the program comes up" up_within 60
began=$(now)
n=0
while [ "$(index_mb)" -lt "$at_mb" ] && [ "$n" -lt 1500 ] && running; do
    sleep 0.2
    n=$((n + 1))
done
check "it is in the middle of indexing (the index is $(index_mb) MB after $(since "$began") s)" \
    test "$(index_mb)" -ge "$at_mb"
echo "processes: $(pgrep -f "$bin" | wc -l | tr -d ' ')"
quit_and_time && echo "told to quit, the program was gone after $took seconds"
check "which is within $limit seconds" in_time
its_ending
check "nothing of it is left running" nothing_left
first=$took

say "What it had indexed is there"
ours "$cli" --data-dir "$data" status | sed 's/^/   /'
found=$(ours "$cli" --data-dir "$data" search "$word" | head -n 5)
echo "$found"
check "files are found by what is in them" grep -q "note[0-9]*\.txt" <<< "$found"

say "Started again and told to quit as soon as it is there"
start
check "the program comes up" up_within 60
sleep 1
quit_and_time && echo "told to quit, the program was gone after $took seconds"
check "which is within $limit seconds" in_time
its_ending

say "Started once more, it goes on indexing, and is told to quit again"
size=$(index_mb)
start
check "the program comes up" up_within 60
n=0
while [ "$(index_mb)" -lt $((size + at_mb / 2)) ] && [ "$n" -lt 1500 ] && running; do
    sleep 0.2
    n=$((n + 1))
done
check "the index grows again (from $size MB to $(index_mb) MB)" test "$(index_mb)" -gt "$size"
quit_and_time && echo "told to quit, the program was gone after $took seconds"
check "which is within $limit seconds" in_time
its_ending
check "nothing of it is left running" nothing_left

say "What the program wrote down"
log=$(log_file)
cp "$log" "$out/quit-test.log" 2> /dev/null
tail -n 25 "$log"
check "nothing went badly wrong" test -z "$(grep -i "panic" "$log")"
found=$(ours "$cli" --data-dir "$data" search "$word" | head -n 3)
check "the index is still good" grep -q "note[0-9]*\.txt" <<< "$found"
echo "seconds to be gone: $first in the middle of indexing, $took the last time"

[ -n "$screen" ] && kill "$screen" 2> /dev/null
rm -rf "$work"
echo
if [ "$failures" -gt 0 ]; then
    echo "$failures things were not as they should be"
    exit 1
fi
echo "everything was as it should be"
exit 0
