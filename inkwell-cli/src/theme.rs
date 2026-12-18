use std::io::{self, IsTerminal, Write};

#[derive(Clone, Copy)]
pub(crate) enum Theme { Plain, Ansi, Truecolor }

impl Theme {
    #[expect(clippy::disallowed_methods, reason = "This entry point reads build, bootstrap, or test environment settings")]
    pub(crate) fn detect() -> Self {
        if !io::stdout().is_terminal() || std::env::var_os("NO_COLOR").is_some() {
            Self::Plain
        } else if matches!(std::env::var("COLORTERM").as_deref(), Ok("truecolor" | "24bit")) {
            Self::Truecolor
        } else { Self::Ansi }
    }

    pub(crate) fn accent(self, text: &str) -> String {
        self.paint(text, "94", "154;174;242")
    }

    fn paint(self, text: &str, ansi: &str, rgb: &str) -> String {
        match self {
            Self::Plain => text.to_owned(),
            Self::Ansi => format!("\x1b[{ansi}m{text}\x1b[0m"),
            Self::Truecolor => format!("\x1b[38;2;{rgb}m{text}\x1b[0m"),
        }
    }

    pub(crate) fn muted(self, text: &str) -> String { self.paint(&clean(text), "2", "124;135;168") }
    fn ice(self, text: &str) -> String { self.paint(text, "96", "156;207;232") }
    fn badge(self, text: &str) -> String {
        match text.chars().next() {
            Some('✓') => self.paint(text, "92", "125;211;174"),
            Some('!') => self.paint(text, "93", "229;181;103"),
            Some('×') => self.paint(text, "91", "224;108;117"),
            _ => self.muted(text),
        }
    }
}

pub(crate) fn receipt(label: &str, value: &str) {
    println!("{}", Theme::detect().badge(&format!("✓ {label} · {}", clean(value))));
}

pub(crate) fn interactive() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

#[cfg(unix)]
struct RawTtyGuard(libc::termios);

#[cfg(unix)]
impl RawTtyGuard {
    fn open() -> io::Result<Self> {
        // SAFETY: tcgetattr initializes the termios on success.
        unsafe {
            let mut state = std::mem::MaybeUninit::uninit();
            if libc::tcgetattr(0, state.as_mut_ptr()) != 0 {
                return Err(io::Error::last_os_error());
            }
            let saved = state.assume_init();
            let mut raw = saved;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
            raw.c_cc[libc::VMIN] = 1;
            raw.c_cc[libc::VTIME] = 0;
            if libc::tcsetattr(0, libc::TCSANOW, &raw const raw) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self(saved))
        }
    }
}

#[cfg(unix)]
impl Drop for RawTtyGuard {
    fn drop(&mut self) {
        // SAFETY: the recorded state came from this descriptor.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &raw const self.0); }
    }
}

fn clean(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

fn render(theme: Theme, title: &str, subtitle: &str, items: &[(String, String)], active: usize, checked: Option<&[bool]>) -> String {
    use std::fmt::Write as _;
    let mut text = format!("{}\n  {}\n", theme.accent(&clean(title)), theme.ice(&clean(subtitle)));
    for (i, (label, desc)) in items.iter().enumerate() {
        let mark = if i == active { theme.accent("›") } else { " ".into() };
        let (group, label) = label.split_once('\n').unwrap_or(("", label.as_str()));
        if !group.is_empty() { let _ = writeln!(text, "  {}", theme.muted(&clean(group))); }
        let (label, badge) = label.split_once(" | ").unwrap_or((label, ""));
        let label = clean(label);
        let label = if i == active { theme.accent(&label) } else { label };
        let marker = checked.map_or_else(|| format!("{}.", i + 1), |flags| {
            if flags[i] { theme.badge("✓").replace('✓', "[✓]") } else { theme.muted("[ ]") }
        });
        let _ = write!(text, " {mark} {marker} {label}");
        if !badge.is_empty() { let _ = write!(text, " · {}", theme.badge(&clean(badge))); }
        let _ = writeln!(text, "\n      {}", theme.muted(&clean(desc)));
    }
    let _ = writeln!(text, "  {}", theme.muted(if checked.is_some() { "↑↓ move · space toggle · enter confirm · esc back" } else { "↑↓ move · enter select · esc back" }));
    text
}

#[cfg(unix)]
fn input_ready(timeout_ms: libc::c_int) -> io::Result<bool> {
    let mut fd = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
    // SAFETY: one initialized pollfd.
    let ready = unsafe { libc::poll(&raw mut fd, 1, timeout_ms) };
    if ready < 0 {
        let err = io::Error::last_os_error();
        return if err.kind() == io::ErrorKind::Interrupted { Ok(false) } else { Err(err) };
    }
    Ok(ready != 0)
}

#[cfg(unix)]
fn read_raw_byte() -> io::Result<Option<u8>> {
    loop {
        let mut byte = 0u8;
        // SAFETY: the destination is writable for one byte.
        let n = unsafe { libc::read(0, (&raw mut byte).cast(), 1) };
        if n >= 0 { return Ok((n != 0).then_some(byte)); }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted { return Err(err); }
    }
}

#[cfg(unix)]
fn read_select_key(interrupted: &dyn Fn() -> bool) -> io::Result<u8> {
    decode_select_key(|timeout| loop {
        if interrupted() {
            return Err(io::ErrorKind::Interrupted.into());
        }
        if input_ready(timeout.unwrap_or(50))? {
            return read_raw_byte();
        }
        if timeout.is_some() {
            return Ok(None);
        }
    })
}

#[cfg(not(unix))]
fn read_select_key(_interrupted: &dyn Fn() -> bool) -> io::Result<u8> {
    use std::io::Read as _;
    let mut byte = [0];
    Ok(if io::stdin().read(&mut byte)? == 0 { 27 } else { byte[0] })
}

#[cfg(any(unix, test))]
fn decode_select_key(mut read: impl FnMut(Option<libc::c_int>) -> io::Result<Option<u8>>) -> io::Result<u8> {
    let key = read(None)?.unwrap_or(27);
    if key != 27 { return Ok(key); }
    let final_byte = match read(Some(50))? {
        None => return Ok(27),
        Some(b'[') => loop {
            match read(Some(50))? {
                Some(b @ 0x40..=0x7e) => break b,
                Some(_) => {}
                None => return Ok(0),
            }
        },
        Some(b'O') => match read(Some(50))? {
            Some(b @ (b'A' | b'B')) => b,
            _ => return Ok(0),
        },
        Some(_) => return Ok(0),
    };
    Ok(match final_byte {
        b'A' => b'k', b'B' => b'j', b'H' => 1, b'F' => 2, _ => 0,
    })
}

#[test]
fn parses_terminal_keys_without_leaking_sequence_bytes() {
    for (sequence, expected) in [
        (&b"\x1b[B"[..], b'j'), (&b"\x1b[A"[..], b'k'),
        (&b"\x1bOB"[..], b'j'), (&b"\x1bOA"[..], b'k'),
        (&b"\x1b"[..], 27), (&b"\x1b[1;5H"[..], 1),
        (&b"\x1b[F"[..], 2), (&b"\x1b[3~"[..], 0),
    ] {
        let mut bytes = sequence.iter().copied();
        assert_eq!(decode_select_key(|_| Ok(bytes.next())).unwrap(), expected);
        assert_eq!(bytes.next(), None);
    }
}

pub(crate) fn select_one(title: &str, subtitle: &str, items: &[(String, String)], default: usize) -> io::Result<Option<usize>> {
    select_one_until(title, subtitle, items, default, &|| false)
}

pub(crate) fn select_one_until(title: &str, subtitle: &str, items: &[(String, String)], default: usize, interrupted: &dyn Fn() -> bool) -> io::Result<Option<usize>> {
    Ok(select(title, subtitle, items, default, None, interrupted)?.and_then(|v| v.first().copied()))
}

pub(crate) fn select_many(title: &str, subtitle: &str, items: &[(String, String)], initial_selected: &[usize]) -> io::Result<Option<Vec<usize>>> {
    let mut checked = vec![false; items.len()];
    for &i in initial_selected { if let Some(value) = checked.get_mut(i) { *value = true; } }
    select(title, subtitle, items, initial_selected.first().copied().unwrap_or(0), Some(checked), &|| false)
}

fn select(title: &str, subtitle: &str, items: &[(String, String)], default: usize, mut checked: Option<Vec<bool>>, interrupted: &dyn Fn() -> bool) -> io::Result<Option<Vec<usize>>> {
    if !interactive() || items.is_empty() { return Ok(None); }
    #[cfg(unix)]
    let _guard = RawTtyGuard::open()?;
    let theme = Theme::detect();
    let mut active = default.min(items.len() - 1);
    let mut start = active.saturating_sub(8);
    let mut output = io::stdout().lock();
    let mut empty = false;
    loop {
        let end = (start + 9).min(items.len());
        let view = &items[start..end];
        let mut screen = render(theme, title, subtitle, view, active - start, checked.as_ref().map(|v| &v[start..end]));
        if empty { screen.push_str("  Select at least one model with Space\n"); }
        output.write_all(screen.as_bytes())?;
        output.flush()?;
        let key = read_select_key(interrupted)?;
        if matches!(key, 3 | 27 | b'q') && !matches!(theme, Theme::Plain) {
            write!(output, "\x1b[{}A\x1b[J", screen.lines().count())?;
            output.flush()?;
        }
        match key {
            3 => return Err(io::ErrorKind::Interrupted.into()),
            27 | b'q' => return Ok(None),
            b' ' if checked.is_some() => {
                let flags = checked.as_mut().expect("multi-select");
                flags[active] = !flags[active];
                empty = false;
            }
            b'\r' | b'\n' if checked.is_some() => {
                let selected: Vec<_> = checked.as_ref().expect("multi-select").iter().enumerate()
                    .filter_map(|(i, &value)| value.then_some(i)).collect();
                if selected.is_empty() { empty = true; } else {
                    if !matches!(theme, Theme::Plain) {
                        write!(output, "\x1b[{}A\x1b[J", screen.lines().count())?;
                        output.flush()?;
                    }
                    return Ok(Some(selected));
                }
            }
            b'\r' | b'\n' | b'1'..=b'9' if checked.is_none() => {
                let chosen = if key.is_ascii_digit() { start + usize::from(key - b'1') } else { active };
                if chosen < end {
                    if !matches!(theme, Theme::Plain) {
                        write!(output, "\x1b[{}A\x1b[J", screen.lines().count())?;
                        output.flush()?;
                    }
                    return Ok(Some(vec![chosen]));
                }
            }
            1 => active = 0,
            2 => active = items.len() - 1,
            b'k' => active = active.saturating_sub(1),
            b'j' => active = (active + 1).min(items.len() - 1),
            _ => {}
        }
        if active < start { start = active; }
        if active >= end { start = active - 8; }
        if !matches!(theme, Theme::Plain) { write!(output, "\x1b[{}A\x1b[J", screen.lines().count())?; }
    }
}

pub(crate) fn prompt_line(label: &str, default: &str) -> io::Result<Option<String>> {
    if !interactive() { return Ok(None); }
    print!("{label} [{default}]: ");
    io::stdout().flush()?;
    let mut text = String::new();
    if io::stdin().read_line(&mut text)? == 0 { return Ok(None); }
    let text = text.trim();
    Ok(Some(if text.is_empty() { default.to_owned() } else { text.to_owned() }))
}

pub(crate) fn confirm(label: &str) -> io::Result<bool> {
    ask_yes_no(label, "yes").map(|answer| answer.unwrap_or(false))
}

pub(crate) fn ask_yes_no(label: &str, default: &str) -> io::Result<Option<bool>> {
    loop {
        let Some(value) = prompt_line(label, default)? else { return Ok(None); };
        match value.to_ascii_lowercase().as_str() {
            "y" | "yes" => return Ok(Some(true)),
            "n" | "no" => return Ok(Some(false)),
            _ => println!("Enter yes or no."),
        }
    }
}

#[cfg(unix)]
pub(crate) fn chat_line() -> io::Result<Option<String>> {
    const PASTE_ON: &str = "\x1b[?2004h";
    const PASTE_OFF: &str = "\x1b[?2004l";
    const PASTE_START: &[u8] = b"\x1b[200~";
    const PASTE_END: &[u8] = b"\x1b[201~";
    struct PasteGuard;
    impl Drop for PasteGuard {
        fn drop(&mut self) {
            print!("{PASTE_OFF}");
            let _ = io::stdout().flush();
        }
    }
    let _tty = RawTtyGuard::open()?;
    let _paste = PasteGuard;
    print!("{PASTE_ON}");
    io::stdout().flush()?;
    let mut line = Vec::new();
    let mut escape = Vec::new();
    let mut paste = false;
    loop {
        let Some(byte) = read_raw_byte()? else { return Ok(None); };
        if byte == 3 {
            println!("^C");
            return Ok(Some(String::new()));
        }
        if !escape.is_empty() || byte == 27 {
            escape.push(byte);
            if escape == PASTE_START { paste = true; escape.clear(); }
            else if escape == PASTE_END { paste = false; escape.clear(); }
            else if !PASTE_START.starts_with(&escape) && !PASTE_END.starts_with(&escape) { escape.clear(); }
            continue;
        }
        match byte {
            4 if line.is_empty() => return Ok(None),
            b'\r' | b'\n' if !paste => {
                println!();
                return Ok(Some(String::from_utf8_lossy(&line).into_owned()));
            }
            b'\r' | b'\n' => { line.push(b'\n'); println!(); }
            8 | 127 if !paste => {
                if let Some(mut last) = line.pop() {
                    while last & 0xc0 == 0x80 {
                        let Some(next) = line.pop() else { break; };
                        last = next;
                    }
                    print!("\x08 \x08");
                }
            }
            32..=126 | 128..=255 => { line.push(byte); io::stdout().write_all(&[byte])?; }
            _ => {}
        }
        io::stdout().flush()?;
    }
}

#[test]
fn plain_render_uses_no_ansi_or_untrusted_controls() {
    let text = render(Theme::Plain, "Step 1 of 3 · Machine profile", "Hardware",
        &[("Main desktop".into(), "1120 MiB\n".into())], 0, None);
    assert!(!text.contains('\x1b'));
    assert!(text.contains("› 1. Main desktop"));
}
