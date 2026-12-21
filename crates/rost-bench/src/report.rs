use std::time::Duration;

use crate::digest::digest;

// Bump when the timed harness JSON contract changes, and update report.lua.
pub const SCHEMA: u32 = 1;

pub fn micros(time: Duration) -> u64 {
    u64::try_from(time.as_micros()).unwrap_or(u64::MAX)
}

pub fn work(counts: roest_whisper::transcript::Work) -> serde_json::Value {
    // The stored record deliberately names each public counter it exposes.
    let roest_whisper::transcript::Work {
        windows,
        overlap_frames,
        fallbacks,
        recovery_halves,
        recovery_failures,
        reused_frames,
        computed_frames,
    } = counts;
    serde_json::json!({
        "windows": windows,
        "overlap_frames": overlap_frames,
        "fallbacks": fallbacks,
        "recovery_halves": recovery_halves,
        "recovery_failures": recovery_failures,
        "reused_frames": reused_frames,
        "computed_frames": computed_frames,
    })
}

pub fn build(isa: roest_whisper::kernels::Isa) -> String {
    use roest_whisper::kernels::Level;
    // Keep the spellings used by historical records independent of Debug.
    let name = match isa.level() {
        Level::Scalar => "Scalar",
        Level::Avx => "Avx",
        Level::Avx2 => "Avx2",
    };
    format!("rost-whisper, {name}")
}

pub fn verdict(text: &str) -> String {
    if text.is_empty() {
        "no text".to_owned()
    } else {
        digest(text.bytes())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn work_report_matches_lua_allowlist() {
        let lua = include_str!("../../../brokkr.d/bench_lib/report.lua");
        // Read the literal list without starting Lua or running a benchmark.
        let (_, fields) = lua
            .split_once("local work_fields = {")
            .expect("work_fields list in report.lua");
        let (fields, _) = fields.split_once('}').expect("work_fields list is closed");
        let mut allowed: Vec<_> = fields
            .trim()
            .split(',')
            .map(|field| {
                field
                    .trim()
                    .strip_prefix('"')
                    .and_then(|field| field.strip_suffix('"'))
                    .expect("expected a quoted work counter name")
            })
            .collect();
        allowed.sort_unstable();

        let report = super::work(roest_whisper::transcript::Work::default());
        let mut emitted: Vec<_> = report
            .as_object()
            .expect("work report is a JSON object")
            .keys()
            .map(String::as_str)
            .collect();
        emitted.sort_unstable();
        assert_eq!(emitted, allowed);
    }
}
