// FastwanEngine public header.
//
// Swift sources in this pod see the C declarations below through the pod's
// module (umbrella) header, so no bridging header or extra Clang module is
// needed. The authoritative Rust C ABI lives in
// ../rust/include/fastwan_engine.h (owned by the Rust crate); when that
// header is present it is used verbatim. The fallback declarations in
// FastwanEngineRustFallback.h only exist so the Swift module still
// type-checks in a checkout where rust/ has not landed yet — linking will
// fail honestly in that state because libfastwan_engine.a is absent.

#import <Foundation/Foundation.h>

#if __has_include("../rust/include/fastwan_engine.h")
#import "../rust/include/fastwan_engine.h"
#elif __has_include("fastwan_engine.h")
#import "fastwan_engine.h"
#else
#import "FastwanEngineRustFallback.h"
#endif
