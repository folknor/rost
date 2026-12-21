use std::ffi::OsString;

#[allow(clippy::disallowed_methods)]
pub fn var(name: &str) -> Option<OsString> {
    std::env::var_os(name).filter(|value| !value.is_empty())
}
