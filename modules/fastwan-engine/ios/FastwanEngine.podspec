require 'json'

package = JSON.parse(File.read(File.join(__dir__, '..', 'package.json')))

Pod::Spec.new do |s|
  s.name           = 'FastwanEngine'
  s.version        = package['version']
  s.summary        = package['description']
  s.description    = package['description']
  s.license        = package['license']
  s.author         = package['author']
  s.homepage       = package['homepage']
  s.platforms      = {
    :ios => '16.4'
  }
  s.swift_version  = '5.9'
  s.source         = { :git => 'https://github.com/advancedai-ai/fastvideo-expo.git' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'

  s.source_files = '**/*.{h,m,swift}'
  # The Rust crate lives outside ios/; keep it (and the staged staticlib)
  # from being cleaned out of the pod sandbox.
  s.preserve_paths = ['../rust/**/*', '../scripts/**/*']

  s.frameworks = 'AVFoundation', 'CoreMedia', 'CoreVideo', 'Metal', 'QuartzCore', 'CoreGraphics', 'Security', 'SystemConfiguration'
  s.libraries  = 'c++', 'iconv'

  # Build (or verify) the Rust staticlib at pod-install time. The script is
  # a no-op with a loud warning when cargo is unavailable (e.g. a JS-only
  # machine) or when prebuilt libraries are already staged; on EAS the
  # macOS image must provide cargo/rustup, or the .a files must be staged
  # before the build. See ../README.md ("Building the Rust engine").
  s.prepare_command = 'bash ../scripts/build-rust-ios.sh'

  # Link the staged Rust staticlib. LIBRARY_SEARCH_PATHS is split by SDK so
  # device builds never pick up the simulator slice and vice versa.
  # PODS_TARGET_SRCROOT is this ios/ directory for a development pod.
  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule',
    'HEADER_SEARCH_PATHS' => '$(inherited) "$(PODS_TARGET_SRCROOT)/../rust/include"',
    'LIBRARY_SEARCH_PATHS[sdk=iphoneos*]' => '$(inherited) "$(PODS_TARGET_SRCROOT)/../rust/prebuilt/aarch64-apple-ios"',
    'LIBRARY_SEARCH_PATHS[sdk=iphonesimulator*]' => '$(inherited) "$(PODS_TARGET_SRCROOT)/../rust/prebuilt/aarch64-apple-ios-sim"',
    'OTHER_LDFLAGS' => '$(inherited) -lfastwan_engine'
  }
  # The app target also needs the search path when it links the static
  # framework's objects; propagate it.
  # OTHER_LDFLAGS must be here too: pod_target_xcconfig flags do not
  # propagate to the app link for a static framework (proven EAS build
  # 2546ec40: staticlib staged, app link still undefined _fw_engine_*).
  s.user_target_xcconfig = {
    'LIBRARY_SEARCH_PATHS[sdk=iphoneos*]' => '$(inherited) "$(PODS_ROOT)/../../modules/fastwan-engine/rust/prebuilt/aarch64-apple-ios"',
    'LIBRARY_SEARCH_PATHS[sdk=iphonesimulator*]' => '$(inherited) "$(PODS_ROOT)/../../modules/fastwan-engine/rust/prebuilt/aarch64-apple-ios-sim"',
    'OTHER_LDFLAGS' => '$(inherited) -lfastwan_engine'
  }
end
