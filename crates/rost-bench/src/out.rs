//! The one way to the terminal and to brokkr. A closed pipe or a full disk is an
//! error here, where `println!` would panic.

use std::fmt::Arguments;
use std::io::{self, Write};

use anyhow::{Context, Result};

/// Like `println!`, but returns what went wrong.
macro_rules! say {
    ($($arg:tt)*) => {
        $crate::out::line(format_args!($($arg)*))
    };
}
pub(crate) use say;

pub fn line(message: Arguments<'_>) -> Result<()> {
    send(&mut io::stdout().lock(), message)
}

fn send(out: &mut impl Write, message: Arguments<'_>) -> Result<()> {
    writeln!(out, "{message}")
        .and_then(|()| out.flush())
        .context("cannot write the output")
}

/// For observers, which have nowhere to return an error. What a run is for goes to stdout.
pub fn warn(message: Arguments<'_>) {
    writeln!(io::stderr(), "{message}").ok();
}

#[test]
fn a_failed_write_is_an_error() {
    let mut full = io::Cursor::new([0u8; 4]);
    assert!(send(&mut full, format_args!("abc")).is_ok());
    assert!(send(&mut full, format_args!("d")).is_err());
}
