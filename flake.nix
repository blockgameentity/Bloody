{
  description = "VIctory - a native Xbox Title runtime for Windows and Linux";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      inherit (nixpkgs) lib;

      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      pkgsFor =
        system:
        import nixpkgs {
          inherit system;
          overlays = [ (import rust-overlay) ];
        };

      forEachSystem = f: lib.genAttrs systems (system: f (pkgsFor system) system);

      # The repository's pin (rust-toolchain.toml): channel 1.98.1,
      # target x86_64-pc-windows-msvc, components rustfmt + clippy.
      toolchain = pkgs: pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;

      has = pkgs: name: builtins.hasAttr name pkgs;

      # Libraries the runtime opens at run time (dlopen or the loader's search path).
      runtimeLibs =
        pkgs:
        [
          # Gamepads: `gilrs`'s Linux backend is evdev through libudev.
          pkgs.udev
          pkgs.libX11
          pkgs.vulkan-loader
          pkgs.libxkbcommon
          pkgs.alsa-lib
          pkgs.libpulseaudio
          pkgs.openssl
          pkgs.zlib
          pkgs.fontconfig
          pkgs.freetype
          pkgs.wayland
          pkgs.libGL
          pkgs.libxcb
        ];
      # Shader and D3D-on-Vulkan tooling: `spirv-val`/`spirv-dis`/`spirv-as`
      # (victory-shader's emitted modules), `glslang`/`shaderc`, `vulkaninfo`
      # and the D3D12 translation libraries. Each name is checked first: not
      # every nixpkgs carries all of them, and a shell must not break over a
      # hint tool.
      shaderTools =
        pkgs:
        lib.optionals (has pkgs "spirv-tools") [ pkgs.spirv-tools ]
        ++ lib.optionals (has pkgs "shaderc") [ pkgs.shaderc ]
        ++ lib.optionals (has pkgs "glslang") [ pkgs.glslang ]
        ++ lib.optionals (has pkgs "vulkan-tools") [ pkgs.vulkan-tools ]
        # The Khronos validation layer: it turns "the device has been lost"
        # into the call that caused it. Opt in per run with
        # `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`; the loader finds it
        # through this package's `share/vulkan/explicit_layer.d` on
        # `XDG_DATA_DIRS`, which the shell below sets.
        ++ lib.optionals (has pkgs "vulkan-validation-layers") [ pkgs.vulkan-validation-layers ]
        ++ lib.optionals (has pkgs "dxvk") [ pkgs.dxvk ];
      # Build tooling: crates that link C. `mold` is the linker the dev shell
      # `mold` is the linker the dev shell selects (`-fuse-ld=mold`) and
      # `sccache` is the compiler cache behind `RUSTC_WRAPPER`; both are for
      # interactive builds only (a Nix sandbox has neither a cache daemon nor
      # the system linker they need), so they are named here but not used by
      # the package or test derivations below.
      buildTools =
        pkgs:
        [
          pkgs.pkg-config
          pkgs.mold
          pkgs.sccache
          pkgs.cmake
          pkgs.ninja
          pkgs.meson
          pkgs.clang
          pkgs.lld
          pkgs.python3
          pkgs.wayland-protocols
          pkgs.vulkan-headers
          # `device_query`'s Linux backend is `readkey`, which links libX11 at
          # build time through pkg-config. Without it the crate does not build
          # at all — not a runtime dependency, a compile one.
          pkgs.libX11
        ]
        ++ shaderTools pkgs;

      # cargo-xwin drives the Windows cross check; it is not in every nixpkgs.
      cargoXwin = pkgs: lib.optional (has pkgs "cargo-xwin") pkgs.cargo-xwin;

      # Reverse-engineering hints for `cargo xtask keys`: a disassembler to read
      # an instruction at an offset, and a hex viewer to look at one. Nothing in
      # the crate links either, so neither is required.
      reTools =
        pkgs:
        lib.optionals (has pkgs "capstone") [ pkgs.capstone ]
        ++ lib.optionals (has pkgs "radare2") [ pkgs.radare2 ]
        ++ lib.optionals (has pkgs "hexyl") [ pkgs.hexyl ]
        ++ lib.optionals (has pkgs "ghidra") [ pkgs.ghidra ];

      # `cargo`/`rustc` are the repository's pin, not nixpkgs' rustc.
      rustPlatformFor =
        pkgs:
        let
          rust = toolchain pkgs;
        in
        pkgs.makeRustPlatform {
          inherit (rust) version;
          cargo = rust;
          rustc = rust;
        };

      # What `packages.victory` and `checks.tests` share: the checkout, the
      # locked crates, a C toolchain (the guest-side linker) and the libraries
      # the binary is built against. `CARGO_BUILD_TARGET` is unset on purpose:
      # this is a native Linux build, not the msvc cross build.
      workspaceAttrs =
        pkgs:
        {
          src = self;
          cargoLock.lockFile = ./Cargo.lock;
          # One binary out of a workspace of members, no per-subdirectory build.
          buildAndTestSubdir = null;
          strictDeps = true;
          nativeBuildInputs = [
            pkgs.pkg-config
            pkgs.clang
            pkgs.lld
          ];
          buildInputs = runtimeLibs pkgs;
          CARGO_BUILD_TARGET = null;
        };

      victoryFor =
        pkgs:
        (rustPlatformFor pkgs).buildRustPackage (
          (workspaceAttrs pkgs)
          // {
            pname = "victory";
            version = "0.1.0";
            cargoBuildFlags = [
              "-p"
              "victory"
            ];
            cargoCheckFlags = [
              "-p"
              "victory"
            ];
            doCheck = false;
            meta = {
              description = "A native Xbox Title runtime (Xbox system emulation) for Linux";
              mainProgram = "victory";
              license = lib.licenses.gpl3Plus;
              platforms = systems;
            };
          }
        );

      # The workspace's tests in the sandbox. They need no GPU: the device
      # The workspace's tests in the sandbox. They need no GPU: the device
      # tests skip themselves on a machine with no Vulkan, and none of them
      # reads the title's data.
      workspaceTestsFor =
        pkgs:
        (rustPlatformFor pkgs).buildRustPackage (
          (workspaceAttrs pkgs)
          // {
            pname = "victory-workspace-tests";
            version = "0.1.0";
            # The debug profile, one test thread at a time: the release test
            # binaries and the parallel harness both fault in `victory-hle`'s
            # UCRT stdio tests, which install guest stdio state per thread.
            cargoBuildType = null;
            doCheck = true;
            checkPhase = ''
              runHook preCheck
              cargo test --workspace -- --test-threads=1 --skip repository_passes_policy
              runHook postCheck
            '';
            # `repository_passes_policy` (xtask) shells out to `git ls-files`,
            # and a store path has no repository; CI runs it on a checkout.
          }
        );

      # What the shell says about Vulkan on this machine. Nothing here is a
      # D3D12-on-Vulkan library any more: the host API is Vulkan itself.
      nixpkgsHint =
        pkgs:
        if has pkgs "vulkan-loader" then
          "vulkan-loader ${pkgs.vulkan-loader.version} is on LD_LIBRARY_PATH"
        else
          "no vulkan-loader in this nixpkgs: the tests skip, and nothing runs on a GPU";

      shellHookFor = pkgs: ''
        export LD_LIBRARY_PATH="${lib.makeLibraryPath (runtimeLibs pkgs)}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        # sccache cannot write into a store path, so its cache lives in the
        # user cache directory; mold is the linker every cargo invocation in
        # this shell uses. Neither reaches the sandboxed derivations.
        export SCCACHE_DIR="''${XDG_CACHE_HOME:-$HOME/.cache}/sccache"
        mkdir -p "$SCCACHE_DIR"
        # A NixOS fleet wrapper carries the scheduler protocol and Rust
        # packaging fixes. The shell's stock client comes first on PATH.
        # Keep explicit wrapper overrides and the stock fallback elsewhere.
        if [ -z "''${RUSTC_WRAPPER+x}" ] || [ "$RUSTC_WRAPPER" = sccache ]; then
          export RUSTC_WRAPPER=sccache
          while IFS= read -r candidate; do
            resolved=$(readlink -f "$candidate") || continue
            case "$resolved" in
              /nix/store/*-sccache-fleet-*/bin/sccache)
                export RUSTC_WRAPPER="$resolved"
                export PATH="''${resolved%/*}:$PATH"
                break ;;
            esac
          done < <(type -aP sccache)
          unset candidate resolved
        fi
        export RUSTFLAGS="-C link-arg=-fuse-ld=mold''${RUSTFLAGS:+ $RUSTFLAGS}"

        echo "VIctory dev shell - Rust $(rustc --version 2>/dev/null | cut -d' ' -f2), Linux runtime deps in LD_LIBRARY_PATH"
        echo "  window:          winit (dlopened: Wayland, X11)"
        # The Khronos validation layer, when this nixpkgs packages it: the
        # loader looks for explicit layers under `$XDG_DATA_DIRS/share/vulkan`,
        # so pointing that at the layer's own derivation is all it takes.
        ${
          if has pkgs "vulkan-validation-layers" then
            ''
              export XDG_DATA_DIRS="${pkgs.vulkan-validation-layers}/share''${XDG_DATA_DIRS:+:$XDG_DATA_DIRS}"
            ''
          else
            ""
        }
        echo "  VK_ICD_FILENAMES / VK_LAYER_PATH: left for you to set"
        ${
          if has pkgs "vulkan-validation-layers" then
            ''
              echo "  validation:      VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation makes a lost device name its call"
            ''
          else
            ''
              echo "  validation:      not packaged in this nixpkgs; a lost device names no call"
            ''
        }
        echo "  (${nixpkgsHint pkgs})"
        echo "  build:           RUSTC_WRAPPER=$RUSTC_WRAPPER, mold (-fuse-ld=mold)"
        echo "  shader tools:    spirv-val spirv-dis spirv-as glslangValidator vulkaninfo"
        echo "  remapper:        cargo xtask keys dump | scan <title file> --offset N | verify"
        echo "  input:           victory-input (gilrs gamepads, device_query keyboard)"
        echo "  optional:        export VICTORY_SPIRV_VAL=~/.local/spirv-tools/bin/spirv-val"
        echo "  tests with a driver: cargo test -p victory-vulkan -p victory-gpu"
        ${
          if has pkgs "cargo-xwin" then
            ''
              echo "  Windows cross check: nix develop .#windows-cross   (cargo xwin check --workspace --all-targets)"
            ''
          else
            ''
              echo "  Windows cross check: cargo-xwin is not packaged in this nixpkgs; nix develop .#windows-cross"
              echo "    installs the msvc target and hints at cargo install cargo-xwin, or use 'cargo install cargo-xwin' there"
            ''
        }
      '';

      devShellFor =
        pkgs:
        pkgs.mkShell {
          packages = [ (toolchain pkgs) ] ++ buildTools pkgs ++ runtimeLibs pkgs ++ reTools pkgs;
          buildInputs = runtimeLibs pkgs;
          shellHook = shellHookFor pkgs;
        };

      # What a Windows *check* needs beyond the Linux build tools: `llvm-lib`
      # and `llvm-rc` from `lld`/`llvm`, which `cc-rs` looks for by name when
      # a dependency has a C build script (blake3's does), and the MSVC
      # headers and import libraries that `cargo-xwin` downloads and points
      # `cc` at. Without `llvm-lib` the very first crate with a C build script
      # fails, which is why this shell had never run.
      windowsCrossShellFor =
        pkgs:
        pkgs.mkShell {
          packages = [ (toolchain pkgs) ] ++ buildTools pkgs ++ cargoXwin pkgs
            ++ [
              pkgs.llvm
              pkgs.lld
              pkgs.clang
            ];
          CARGO_BUILD_TARGET = "x86_64-pc-windows-msvc";
          # `cargo-xwin` sets these itself when it runs the compiler; setting
          # them here keeps `cargo check` (without the `xwin` subcommand)
          # working too, which is what a test run under Wine would need.
          CC_x86_64_pc_windows_msvc = "clang-cl";
          AR_x86_64_pc_windows_msvc = "llvm-lib";
          shellHook = ''
            echo "VIctory Windows cross-check shell: target x86_64-pc-windows-msvc installed by rust-overlay"
            ${
              if has pkgs "cargo-xwin" then
                ''
                  echo "  cargo xwin check --workspace --all-targets"
                ''
              else
                ''
                  echo "  cargo-xwin is not packaged here: cargo install cargo-xwin, then"
                  echo "  cargo xwin check --workspace --all-targets"
                ''
            }
          '';
        };

      devEnvFor =
        pkgs:
        pkgs.buildEnv {
          name = "victory-dev-env";
          paths = [ (toolchain pkgs) ] ++ buildTools pkgs ++ runtimeLibs pkgs;
          pathsToLink = [
            "/bin"
            "/lib"
            "/include"
            "/lib/pkgconfig"
            "/share"
          ];
          ignoreCollisions = true;
        };
    in
    {
      packages = forEachSystem (
        pkgs: system: {
          default = (devEnvFor pkgs).overrideAttrs (old: {
            passthru = (old.passthru or { }) // {
              rustToolchain = toolchain pkgs;
              devShell = self.devShells.${system}.default;
              windowsCrossDevShell = self.devShells.${system}.windows-cross;
            };
          });

          rust-toolchain = toolchain pkgs;
          victory = victoryFor pkgs;
        }
      );

      devShells = forEachSystem (
        pkgs: _: {
          default = devShellFor pkgs;
          windows-cross = windowsCrossShellFor pkgs;
        }
      );

      formatter = forEachSystem (pkgs: _: pkgs.nixfmt);

      # Light: these only force the flake and both shells to evaluate. No
      # crates are fetched and nothing is compiled, so `nix flake check`
      # runs offline once the inputs are locked.
      checks = forEachSystem (
        pkgs: system: {
          flake-evaluates = pkgs.runCommand "victory-flake-evaluates" { } ''
            echo "devShell default:      ${self.devShells.${system}.default.drvPath}" > $out
            echo "devShell windows-cross: ${self.devShells.${system}.windows-cross.drvPath}" >> $out
            echo "package default:       ${self.packages.${system}.default.drvPath}" >> $out
            echo "package victory:       ${self.packages.${system}.victory.drvPath}" >> $out
          '';

        }
        // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          # The workspace's tests, compiled and run in the sandbox. No GPU: the
          # device tests skip on a machine with no Vulkan, and nothing here
          # opens the title's data. The msvc cross build is
          # `nix develop .#windows-cross`'s job.
          tests = workspaceTestsFor pkgs;
        }
      );
    };
}
