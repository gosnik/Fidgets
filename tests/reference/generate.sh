#!/bin/sh
# Rebuild the reference programs against archive/ and refresh their output.
# Binaries go to target/reference; archive/ is only read.
set -eu
cd "$(dirname "$0")/../.."
out=target/reference
mkdir -p "$out"
avbd=archive/third_party/avbd
flags="-std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing -isystem $avbd -Iarchive/src"
g++ $flags tests/reference/joints.cpp "$avbd"/*.cpp archive/src/physics_engine/solvers/avbd_stages.cpp -o "$out/joints"
"$out/joints" > tests/reference/joints.txt
