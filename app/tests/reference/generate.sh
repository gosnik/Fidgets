#!/bin/sh
# Rebuild the reference program against archive/ and refresh its output.
# `../tests/reference/generate.sh` compiles the archived sources first.
set -eu
cd "$(dirname "$0")/../../.."
out=target/reference
avbd=archive/third_party/avbd
flags="-std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing -isystem $avbd -Iarchive/src"
g++ $flags app/tests/reference/toys.cpp "$out"/obj/*.o -o "$out/app_toys"
"$out/app_toys" > app/tests/reference/toys.txt

# With Box3D as the feature `box3d` builds it, once that has been compiled.
cd app
library=$(ls -t target/*/build/box3d-sys-*/out/lib/libbox3d.a 2>/dev/null | head -n 1)
[ -n "$library" ] || exit 0
include=$(cargo metadata --format-version 1 --features box3d --offline |
    grep -o '[^"]*/box3d-sys-[0-9.]*/Cargo.toml' | head -n 1)
include=$(dirname "$include")/vendor/box3d/include
cd ..
flags="$flags -DFIDGETS_HAS_BOX3D -isystem $include"
# The feature changes the layout of the toy, so its users compile again.
objects=$(ls "$out"/obj/*.o | grep -v 'src_avbd_toy\|src_scenes_playground')
g++ $flags app/tests/reference/toys.cpp archive/src/avbd_toy.cpp archive/src/scenes/playground.cpp \
    archive/src/box3d_world.cpp $objects "app/$library" -o "$out/app_toys_box3d"
"$out/app_toys_box3d" box3d > app/tests/reference/box3d.txt
