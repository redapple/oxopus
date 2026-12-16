//! `silkunit NAME [ARGS...] < input > output`: the Rust side of
//! tools/silk_unit.sh (SILK encoder functions, compared with libopus).
use std::io::{Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(name) = args.first() else {
        eprintln!("usage: silkunit NAME [ARGS...] < in > out");
        std::process::exit(2)
    };
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input).unwrap();
    match oxopus::silk::enc::unit::run(name, &args[1..], &input) {
        Ok(out) => std::io::stdout().write_all(&out).unwrap(),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2)
        }
    }
}
