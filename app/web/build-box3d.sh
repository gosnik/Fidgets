#!/bin/sh
# Build the page with Box3D in it. Takes the options of `trunk build`. Needs
# Emscripten (for its compiler and C headers) and a libclang for bindgen.
set -eu
cd "$(dirname "$0")/.."
out=$PWD/target/box3d-web
source=$(cargo metadata --format-version 1 --features box3d |
    grep -o '[^"]*/box3d-sys-[0-9.]*/Cargo.toml' | head -n 1)
source=$(dirname "$source")/vendor/box3d
sysroot=$(em-config CACHE)/sysroot
if [ ! -e "$out/libbox3d.a" ] || [ web/box3d_libc.c -nt "$out/libbox3d.a" ]; then
    rm -rf "$out"
    mkdir -p "$out"
    (
        cd "$out"
        flags="-c -O3 -DNDEBUG -D_GNU_SOURCE -msimd128 -msse2"
        emcc $flags -std=c17 -I"$source/include" -I"$source/src" "$source"/src/*.c
        emcc $flags -w ../../web/box3d_libc.c
        # The rest of a C library would bring its own memory and system calls.
        emar x "$sysroot/lib/wasm32-emscripten/libc.a" \
            qsort.o qsort_nr.o remainderf.o remquof.o strcmp.o strncpy.o stpncpy.o
        emar rcs libbox3d.a *.o
    )
fi
export BOX3D_LIB_DIR="$out"
export BINDGEN_EXTRA_CLANG_ARGS_wasm32_unknown_unknown="--sysroot=$sysroot -fvisibility=default"
exec trunk build --features box3d "$@"
