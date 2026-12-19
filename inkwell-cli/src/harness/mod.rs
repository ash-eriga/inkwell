use std::ffi::OsStr;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

mod managed;
mod pi;
mod pi_warmup;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Pi,
}

impl Kind {
    const ALL: [Self; 1] = [Self::Pi];

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.executable() == name)
    }

    const fn executable(self) -> &'static str {
        match self {
            Self::Pi => "pi",
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Pi => "Pi Agent",
        }
    }

    fn run_in_item(self) -> (String, String) {
        match self {
            Self::Pi => ("Pi".into(), "Start the local server and open this model in Pi".into()),
        }
    }

    fn agent_dir(self) -> io::Result<PathBuf> {
        match self {
            Self::Pi => pi::agent_dir(),
        }
    }

    fn probe(self, path: &Path) -> bool {
        let mut command = Command::new(path);
        match self {
            Self::Pi => command.args(["--offline", "--no-extensions", "--no-approve", "--help"]),
        };
        command.stdin(Stdio::null()).stderr(Stdio::null());
        managed::probe_output(&mut command, Duration::from_secs(2)).is_ok_and(|help| match self {
            Self::Pi => [
                "AI coding assistant",
                "--list-models",
                "--model",
                "--thinking",
            ]
            .iter()
            .all(|marker| help.contains(marker)),
        })
    }
}

#[derive(Debug)]
pub(crate) struct Installed {
    pub(crate) kind: Kind,
    path: PathBuf,
}

impl Installed {
    #[expect(
        clippy::disallowed_methods,
        reason = "harnesses are discovered on the shell PATH"
    )]
    pub(crate) fn find(kind: Kind) -> Option<Self> {
        Self::find_in(kind, &std::env::var_os("PATH")?)
    }

    fn find_in(kind: Kind, path: &OsStr) -> Option<Self> {
        std::env::split_paths(path).find_map(|dir| {
            let path = std::path::absolute(dir.join(kind.executable())).ok()?;
            let meta = path.metadata().ok()?;
            (meta.is_file() && meta.permissions().mode() & 0o111 != 0 && kind.probe(&path))
                .then_some(Self { kind, path })
        })
    }

    pub(crate) fn all() -> Vec<Self> {
        Kind::ALL.into_iter().filter_map(Self::find).collect()
    }

    pub(crate) fn launch(
        &self,
        model: &Path,
        ctx: usize,
        port: u16,
        effort: &str,
    ) -> io::Result<()> {
        let agent_dir = self.kind.agent_dir()?;
        self.launch_with(
            &mut serve_command(model, ctx, port, effort)?,
            &agent_dir,
            ctx,
        )
    }

    fn launch_with(&self, command: &mut Command, agent_dir: &Path, ctx: usize) -> io::Result<()> {
        let signals = managed::Signals::install()?;
        let (mut server, ready) = managed::Server::start(command, ctx)?;
        self.run_client(&signals, &ready, agent_dir)?;
        server.stop()
    }

    fn run_client(
        &self,
        signals: &managed::Signals,
        ready: &managed::Ready,
        agent_dir: &Path,
    ) -> io::Result<()> {
        let mut client = Command::new(&self.path);
        let warmup = match self.kind {
            Kind::Pi => {
                pi::sync(agent_dir, &ready.model, ready.ctx, ready.port)?;
                let warmup = pi_warmup::Warmup::install(ready.port)
                    .inspect_err(|error| eprintln!("inkwell: cannot prepare Pi prefix warmup: {error}"))
                    .ok();
                client
                    .env("PI_CODING_AGENT_DIR", agent_dir)
                    .args(["--model", &format!("inkwell/{}", ready.model)]);
                if let Some(warmup) = &warmup {
                    warmup.apply(&mut client);
                }
                warmup
            }
        };
        let status = signals.run_client(&mut client)?;
        drop(warmup);
        if status.success() {
            Ok(())
        } else {
            Err(io::Error::other(format!(
                "{} exited with {status}",
                self.kind.label()
            )))
        }
    }
}

fn serve_command(model: &Path, ctx: usize, port: u16, effort: &str) -> io::Result<Command> {
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args(["serve", "--model"])
        .arg(model)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args([
            "--ctx",
            &ctx.to_string(),
            "--effort",
            effort,
            "--announce-port",
        ]);
    Ok(command)
}

pub(crate) fn offer_run_in(model: &Path, ctx: usize, effort: &str) -> io::Result<bool> {
    offer_run_in_with(&Installed::all(), ctx, || {
        serve_command(model, ctx, 0, effort)
    })
}

fn run_in_items(installed: &[Installed]) -> Vec<(String, String)> {
    installed.iter().map(|harness| harness.kind.run_in_item()).chain([
        ("Terminal chat".into(), "Open the interactive REPL".into()),
        ("Start local server".into(), "Choose what to open after the server is ready".into()),
    ]).collect()
}

fn offer_run_in_with(
    installed: &[Installed],
    ctx: usize,
    make_command: impl FnOnce() -> io::Result<Command>,
) -> io::Result<bool> {
    if installed.is_empty() {
        return Ok(false);
    }
    let items = run_in_items(installed);
    match crate::theme::select_one("Run in:", "Choose how to run this model", &items, 0)? {
        Some(index) if index == installed.len() => return Ok(false),
        None => return Ok(true),
        Some(index) if index < installed.len() => {
            let harness = &installed[index];
            harness.launch_with(&mut make_command()?, &harness.kind.agent_dir()?, ctx)?;
            return Ok(true);
        }
        Some(_) => {}
    }
    let signals = managed::Signals::install()?;
    let (mut server, ready) = managed::Server::start(&mut make_command()?, ctx)?;
    let mut items: Vec<_> = installed
        .iter()
        .map(|harness| {
            (
                harness.kind.label().into(),
                "Open the model in this harness".into(),
            )
        })
        .collect();
    items.push((
        "Keep serving".into(),
        "Leave the loopback server running until Ctrl-C".into(),
    ));
    let summary = format!(
        "{} · {} tokens · http://127.0.0.1:{}",
        ready.model, ready.ctx, ready.port
    );
    if let Some(index) = crate::theme::select_one_until("Open in:", &summary, &items, 0, &|| signals.interrupted())? {
        if let Some(harness) = installed.get(index) {
            let agent_dir = harness.kind.agent_dir()?;
            harness.run_client(&signals, &ready, &agent_dir)?;
        } else {
            server.wait_for_interrupt()?;
        }
    }
    server.stop()?;
    Ok(true)
}
