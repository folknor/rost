# Checking Whisper CPU support

Before a release or after changing vector kernels, run both builds on an
x86_64 host with AVX2 and FMA. Start with `CARGO_ENCODED_RUSTFLAGS` unset.

```sh
brokkr check -p roest-whisper
RUSTFLAGS=-Ctarget-cpu=sandybridge brokkr check -p roest-whisper
```

The second command overrides a local Cargo setting of `target-cpu=native`.
It changes the baseline for code generation. The host still reports AVX2
and FMA at run time, so tests using `Isa::detect()` still choose AVX2.
Tests using `Isa::all()` exercise the AVX implementation as well, including
the integer limits, multiply-add rounding and thread-count checks.

`#[target_feature]` adds to the build baseline. Choosing `--isa avx` on a
native build measures the AVX algorithm with the build CPU's instructions.
For an illegal-instruction check, run the tests on Sandy Bridge itself or
on a CPU emulator that rejects unsupported instructions. The workflow
`.github/workflows/sandy-bridge.yml` does the latter with QEMU, for a build
with the default baseline and one for Sandy Bridge. When inspecting
assembly, check the AVX entries separately. The AVX2 entries in the same
binary deliberately use AVX2 and FMA.

To check the scalar build without a cross linker, use an installed Rust
target for another architecture. These commands type-check the library
and its tests without running them.

```sh
brokkr clippy -p roest-whisper --env CARGO_BUILD_TARGET=aarch64-unknown-linux-musl
brokkr clippy -p roest-whisper --all-features --env CARGO_BUILD_TARGET=aarch64-unknown-linux-musl
```
