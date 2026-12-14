#!/usr/bin/env bash
# Build the FastWan Rust staticlib for iOS and stage it where the podspec
# looks for it:
#   rust/prebuilt/aarch64-apple-ios/libfastwan_engine.a       (device)
#   rust/prebuilt/aarch64-apple-ios-sim/libfastwan_engine.a   (Apple-silicon simulator)
#
# The staged name is always libfastwan_engine.a regardless of the crate's
# own lib name: after each cargo build we copy the produced staticlib
# (preferring libfastwan_engine.a, otherwise the only lib*.a in the
# release dir) to the staged path.
#
# Invoked from:
#   - the podspec prepare_command (runs at `pod install`, incl. EAS Build),
#     but only when cargo is on PATH; otherwise it warns and exits 0 so
#     JS-only workflows still install pods. Linking the app will then fail
#     until this script has been run on a machine with Rust.
#   - manually / CI / EAS pre-install hook:  bash scripts/build-rust-ios.sh
#
# Env:
#   FASTWAN_RUST_TARGETS  space-separated rust targets to build
#                         (default: "aarch64-apple-ios aarch64-apple-ios-sim")
#   FASTWAN_REQUIRE_RUST  set to 1 to fail instead of warn when cargo is absent
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUST_DIR="$MODULE_DIR/rust"
TARGETS="${FASTWAN_RUST_TARGETS:-aarch64-apple-ios aarch64-apple-ios-sim}"

warn() { echo "[fastwan-engine] WARNING: $*" >&2; }
info() { echo "[fastwan-engine] $*"; }

if [ ! -f "$RUST_DIR/Cargo.toml" ]; then
  warn "rust/Cargo.toml not found at $RUST_DIR — Rust engine sources are missing."
  warn "The Swift module will compile, but linking will fail (no libfastwan_engine.a)."
  if [ "${FASTWAN_REQUIRE_RUST:-0}" = "1" ]; then exit 1; fi
  exit 0
fi

if ! command -v cargo >/dev/null 2>&1; then
  # Prebuilt libraries already staged? Then there is nothing to do.
  missing=0
  for target in $TARGETS; do
    [ -f "$RUST_DIR/prebuilt/$target/libfastwan_engine.a" ] || missing=1
  done
  if [ "$missing" = "0" ]; then
    info "cargo not found, but prebuilt libfastwan_engine.a exists for: $TARGETS"
    exit 0
  fi
  warn "cargo not found on PATH and no prebuilt libfastwan_engine.a is staged."
  warn "Install Rust (https://rustup.rs), then run: bash modules/fastwan-engine/scripts/build-rust-ios.sh"
  warn "Continuing so pod install succeeds; the Xcode link step will fail until the library exists."
  if [ "${FASTWAN_REQUIRE_RUST:-0}" = "1" ]; then exit 1; fi
  exit 0
fi

# Make sure the iOS targets are installed when rustup manages the toolchain.
if command -v rustup >/dev/null 2>&1; then
  for target in $TARGETS; do
    rustup target add "$target" >/dev/null
  done
fi

for target in $TARGETS; do
  if [ "${FASTWAN_FORCE_RUST:-0}" != "1" ] && [ -f "$RUST_DIR/prebuilt/$target/libfastwan_engine.a" ]; then
    info "prebuilt libfastwan_engine.a already staged for $target; skipping (FASTWAN_FORCE_RUST=1 to rebuild)"
    continue
  fi
  info "cargo build --release --target $target"
  (cd "$RUST_DIR" && cargo build --release --target "$target")

  release_dir="$RUST_DIR/target/$target/release"
  src=""
  if [ -f "$release_dir/libfastwan_engine.a" ]; then
    src="$release_dir/libfastwan_engine.a"
  else
    # Fall back to the sole staticlib in the release dir (crate may be
    # named differently); fail loudly if that is ambiguous.
    count="$(find "$release_dir" -maxdepth 1 -name 'lib*.a' | wc -l | tr -d ' ')"
    if [ "$count" = "1" ]; then
      src="$(find "$release_dir" -maxdepth 1 -name 'lib*.a')"
    else
      echo "[fastwan-engine] ERROR: expected exactly one lib*.a in $release_dir, found $count" >&2
      ls -la "$release_dir" >&2 || true
      exit 1
    fi
  fi

  dest_dir="$RUST_DIR/prebuilt/$target"
  mkdir -p "$dest_dir"
  cp "$src" "$dest_dir/libfastwan_engine.a"
  info "staged $src -> $dest_dir/libfastwan_engine.a ($(du -h "$dest_dir/libfastwan_engine.a" | cut -f1))"
done

info "Rust iOS staticlib ready for: $TARGETS"
