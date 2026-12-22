#!/bin/bash
# Builds the example level for browsers with WebGPU into web/dist. Needs the
# target wasm32-unknown-unknown, and wasm-bindgen of the version in Cargo.lock;
# WASM_BINDGEN names
# it, or else it is the one that Trunk keeps, or that in the path. Serve the folder with
# any web server, for example: python3 -m http.server -d web/dist
set -e
cd "$(dirname "$0")/.."
version=$(grep -A1 'name = "wasm-bindgen"' Cargo.lock | sed -n 's/version = "\(.*\)"/\1/p')
bindgen=${WASM_BINDGEN:-~/.cache/trunk/wasm-bindgen-$version/wasm-bindgen}
bindgen=${bindgen/#\~/$HOME}
[ -x "$bindgen" ] || bindgen=wasm-bindgen
cargo build --release --target wasm32-unknown-unknown --example level "$@"
mkdir -p web/dist
"$bindgen" --target web --no-typescript --remove-name-section --out-dir web/dist --out-name level \
  target/wasm32-unknown-unknown/release/examples/level.wasm
cp web/index.html web/dist/
