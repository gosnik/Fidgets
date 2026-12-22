#!/bin/sh
# Rebuild the reference programs against archive/ and refresh their output.
# Binaries go to target/reference; archive/ is only read.
set -eu
cd "$(dirname "$0")/../.."
out=target/reference
mkdir -p "$out"
avbd=archive/third_party/avbd
flags="-std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing -isystem $avbd -Iarchive/src"
toys="src/material_toys.cpp src/avbd_cord.cpp"
engine=$(sed -n '/^add_library(fidgets_physics STATIC/,/)$/p' archive/CMakeLists.txt | tr ' ' '\n' | grep '\.cpp' | tr -d ')')
mkdir -p "$out/obj"
for source in $engine $toys $(cd archive && ls third_party/avbd/*.cpp); do
    object="$out/obj/$(echo "$source" | tr '/' '_').o"
    [ -e "$object" ] || g++ $flags -c "archive/$source" -o "$object" &
done
wait
for name in joints world soft engine toys pointer; do
    g++ $flags "tests/reference/$name.cpp" "$out"/obj/*.o -o "$out/$name"
    "$out/$name" > "tests/reference/$name.txt"
done
