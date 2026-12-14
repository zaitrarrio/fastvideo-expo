#!/usr/bin/env bash
# EAS Build hook (eas-build-post-install): the EAS macOS image has no cargo
# on PATH (proven 2026-12-14, build cf786a2a: podspec prepare_command warned
# and skipped, Xcode link failed on _fw_engine_*). Install a minimal Rust
# toolchain if needed and build the device staticlib before pod install.
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  echo "[fastwan-engine] cargo not found; installing minimal rustup toolchain"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
cargo --version

# Device slice only for store builds; simulator slice is a local-dev concern.
export FASTWAN_RUST_TARGETS="${FASTWAN_RUST_TARGETS:-aarch64-apple-ios}"
export FASTWAN_REQUIRE_RUST=1
export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-16.4}"
bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/build-rust-ios.sh"
