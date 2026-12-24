#!/bin/sh
# Compiles the planner, the controller and the physics to WebAssembly for the project page.
# Usage: tools/build_web.sh <output folder>
set -e
cd "$(dirname "$0")/.."
cargo build --release --lib --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/h2.wasm "$1/h2.wasm"
