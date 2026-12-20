/// A 64-bit FNV-1a hash in hex: enough to see that two results differ, and the same in every build.
pub fn digest(bytes: impl IntoIterator<Item = u8>) -> String {
    let hash = bytes
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_published_values() {
        assert_eq!(digest(*b""), "cbf29ce484222325");
        assert_eq!(digest(*b"a"), "af63dc4c8601ec8c");
        assert_eq!(digest(*b"foobar"), "85944171f73967e8");
    }
}
