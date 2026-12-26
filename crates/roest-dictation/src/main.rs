//! The `rost` binary. The program is the package's library target
//! (`crates/roest-dictation/src/lib.rs`).

fn main() -> std::process::ExitCode {
    roest_dictation::run()
}
