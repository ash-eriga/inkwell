//! Inkwell V0.2 CLI: chat REPL over the engine. The server + SSE surface is
//! behind the `server` feature and cannot rebuild CUDA or engine objects
//! (DESIGN §1 dependency spine).

use std::process::ExitCode;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match run(&argv) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("inkwell: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> inkwell_core::Result<()> {
    let mut args: &[String] = args;
    if args.first().is_some_and(|a| a == "--help" || a == "-h") {
        print_help();
        return Ok(());
    }
    if let Some(rest) = args.strip_prefix(&["serve".to_owned()][..]) {
        args = rest;
        return serve(args);
    }
    // chat is the default command; it arrives with the engine phase.
    Err(inkwell_core::Error::Unsupported(
        "chat needs a loaded model: the engine lands with the P1/P2 phases".to_owned(),
    ))
}

fn serve(_args: &[String]) -> inkwell_core::Result<()> {
    #[cfg(feature = "server")]
    {
        Err(inkwell_core::Error::Unsupported(
            "server lands with the P5 product phase".to_owned(),
        ))
    }
    #[cfg(not(feature = "server"))]
    Err(inkwell_core::Error::Unsupported(
        "the server requires the `server` feature: rebuild with --features server".to_owned(),
    ))
}

fn print_help() {
    println!(
        "inkwell {}\n\n\
         USAGE:\n    inkwell [serve] [OPTIONS]\n\n\
         The chat REPL and `serve` (HTTP + SSE) need a loaded EXL3 checkpoint.",
        env!("CARGO_PKG_VERSION")
    );
}
