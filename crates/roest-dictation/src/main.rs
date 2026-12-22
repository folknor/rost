//! The `rost` binary. The program is the package's library target
//! (`crates/roest-dictation/src/lib.rs`).

fn main() -> anyhow::Result<()> {
    roest_dictation::run()
}
