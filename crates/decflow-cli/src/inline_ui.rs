use crossterm::{
    cursor,
    event::{self, Event, KeyCode, KeyEvent, KeyModifiers},
    execute, queue,
    style::{Color, ResetColor, SetForegroundColor},
    terminal::{self, ClearType},
};
use std::io::{self, IsTerminal, Write};

/// True only when both stdin and stdout are attached to an interactive terminal.
pub fn is_interactive_tty() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

/// RAII guard restoring terminal raw mode cleanly on normal return or early error.
struct RawGuard;

impl RawGuard {
    fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for RawGuard {
    fn drop(&mut self) {
        let _ = terminal::disable_raw_mode();
    }
}

/// Shell-first inline line editor (NO alternate screen, preserves scrollback!):
/// - Up/Down history recall
/// - Left/Right cursor editing & Backspace/Delete
/// - Tab completion for slash commands (`/config`, `/mcp`, ...)
/// - Ctrl-C clears current line, Ctrl-D returns EOF on empty line
/// - Falls back cleanly to `stdin.read_line()` when piped / non-TTY.
pub fn read_prompt_line(
    prompt: &str,
    history: &[String],
    completions: &[&str],
) -> io::Result<Option<String>> {
    if !is_interactive_tty() {
        print!("{prompt}");
        io::stdout().flush()?;
        let mut line = String::new();
        if io::stdin().read_line(&mut line)? == 0 {
            return Ok(None);
        }
        return Ok(Some(line.trim_end_matches(&['\r', '\n'][..]).to_string()));
    }

    let mut out = io::stdout();
    let mut buf: Vec<char> = Vec::new();
    let mut cur: usize = 0;
    let mut hist_idx: Option<usize> = None;
    let mut saved_draft: Vec<char> = Vec::new();

    let _raw = RawGuard::enter()?;
    render_prompt_line(&mut out, prompt, &buf, cur)?;

    loop {
        if let Event::Key(KeyEvent { code, modifiers, .. }) = event::read()? {
            match (code, modifiers) {
                (KeyCode::Enter, _) => {
                    write!(out, "\r\n")?;
                    out.flush()?;
                    let text: String = buf.into_iter().collect();
                    return Ok(Some(text));
                }
                (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                    if buf.is_empty() {
                        write!(out, "^C\r\n")?;
                        out.flush()?;
                        return Ok(Some(String::new()));
                    }
                    buf.clear();
                    cur = 0;
                    render_prompt_line(&mut out, prompt, &buf, cur)?;
                }
                (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                    if buf.is_empty() {
                        write!(out, "\r\n")?;
                        out.flush()?;
                        return Ok(None);
                    }
                }
                (KeyCode::Backspace, _) => {
                    if cur > 0 {
                        cur -= 1;
                        buf.remove(cur);
                        render_prompt_line(&mut out, prompt, &buf, cur)?;
                    }
                }
                (KeyCode::Delete, _) => {
                    if cur < buf.len() {
                        buf.remove(cur);
                        render_prompt_line(&mut out, prompt, &buf, cur)?;
                    }
                }
                (KeyCode::Left, _) => {
                    if cur > 0 {
                        cur -= 1;
                        render_prompt_line(&mut out, prompt, &buf, cur)?;
                    }
                }
                (KeyCode::Right, _) => {
                    if cur < buf.len() {
                        cur += 1;
                        render_prompt_line(&mut out, prompt, &buf, cur)?;
                    }
                }
                (KeyCode::Home, _) | (KeyCode::Char('a'), KeyModifiers::CONTROL) => {
                    cur = 0;
                    render_prompt_line(&mut out, prompt, &buf, cur)?;
                }
                (KeyCode::End, _) | (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
                    cur = buf.len();
                    render_prompt_line(&mut out, prompt, &buf, cur)?;
                }
                (KeyCode::Up, _) => {
                    if !history.is_empty() {
                        let next = match hist_idx {
                            None => {
                                saved_draft = buf.clone();
                                history.len() - 1
                            }
                            Some(0) => 0,
                            Some(i) => i - 1,
                        };
                        hist_idx = Some(next);
                        buf = history[next].chars().collect();
                        cur = buf.len();
                        render_prompt_line(&mut out, prompt, &buf, cur)?;
                    }
                }
                (KeyCode::Down, _) => {
                    if let Some(i) = hist_idx {
                        if i + 1 < history.len() {
                            hist_idx = Some(i + 1);
                            buf = history[i + 1].chars().collect();
                        } else {
                            hist_idx = None;
                            buf = saved_draft.clone();
                        }
                        cur = buf.len();
                        render_prompt_line(&mut out, prompt, &buf, cur)?;
                    }
                }
                (KeyCode::Tab, _) => {
                    let current: String = buf.iter().collect();
                    if current.starts_with('/') {
                        let matches: Vec<&&str> = completions
                            .iter()
                            .filter(|c| c.starts_with(&current))
                            .collect();
                        if matches.len() == 1 {
                            buf = matches[0].chars().collect();
                            buf.push(' ');
                            cur = buf.len();
                            render_prompt_line(&mut out, prompt, &buf, cur)?;
                        } else if matches.len() > 1 {
                            write!(out, "\r\n  ")?;
                            for m in &matches {
                                write!(out, "{m}  ")?;
                            }
                            write!(out, "\r\n")?;
                            render_prompt_line(&mut out, prompt, &buf, cur)?;
                        }
                    }
                }
                (KeyCode::Char(c), m) if !m.contains(KeyModifiers::CONTROL) && !m.contains(KeyModifiers::ALT) => {
                    buf.insert(cur, c);
                    cur += 1;
                    render_prompt_line(&mut out, prompt, &buf, cur)?;
                }
                _ => {}
            }
        }
    }
}

fn render_prompt_line(out: &mut io::Stdout, prompt: &str, buf: &[char], cur: usize) -> io::Result<()> {
    let text: String = buf.iter().collect();
    let back = buf.len().saturating_sub(cur);
    queue!(
        out,
        cursor::MoveToColumn(0),
        terminal::Clear(ClearType::CurrentLine),
        SetForegroundColor(Color::Cyan),
    )?;
    write!(out, "{prompt}")?;
    queue!(out, ResetColor)?;
    write!(out, "{text}")?;
    if back > 0 {
        queue!(out, cursor::MoveLeft(back as u16))?;
    }
    out.flush()
}

/// Inline arrow-key single-select picker (preserves scrollback; clears only its own lines).
pub fn inline_select(title: &str, items: &[String], default_idx: usize) -> io::Result<Option<usize>> {
    if items.is_empty() {
        return Ok(None);
    }
    if !is_interactive_tty() {
        println!("{title}");
        for (i, it) in items.iter().enumerate() {
            println!("  [{}] {it}", i + 1);
        }
        print!("Select (1-{}): ", items.len());
        io::stdout().flush()?;
        let mut s = String::new();
        io::stdin().read_line(&mut s)?;
        let idx = s.trim().parse::<usize>().ok().and_then(|n| n.checked_sub(1));
        return Ok(idx.filter(|&i| i < items.len()).or(Some(default_idx.min(items.len() - 1))));
    }

    let mut out = io::stdout();
    let mut sel = default_idx.min(items.len() - 1);
    let total_lines = (items.len() + 1) as u16;
    let _raw = RawGuard::enter()?;

    let draw = |out: &mut io::Stdout, sel: usize, first: bool| -> io::Result<()> {
        if !first {
            queue!(out, cursor::MoveUp(total_lines))?;
        }
        queue!(out, cursor::MoveToColumn(0), terminal::Clear(ClearType::CurrentLine), SetForegroundColor(Color::Cyan))?;
        write!(out, "? {title} (↑/↓ Enter, Esc cancel)\r\n")?;
        queue!(out, ResetColor)?;
        for (i, it) in items.iter().enumerate() {
            queue!(out, cursor::MoveToColumn(0), terminal::Clear(ClearType::CurrentLine))?;
            if i == sel {
                queue!(out, SetForegroundColor(Color::Green))?;
                write!(out, "  ❯ {it}\r\n")?;
                queue!(out, ResetColor)?;
            } else {
                write!(out, "    {it}\r\n")?;
            }
        }
        out.flush()
    };

    draw(&mut out, sel, true)?;
    loop {
        if let Event::Key(KeyEvent { code, modifiers, .. }) = event::read()? {
            match (code, modifiers) {
                (KeyCode::Up, _) | (KeyCode::Char('k'), _) => {
                    sel = if sel == 0 { items.len() - 1 } else { sel - 1 };
                    draw(&mut out, sel, false)?;
                }
                (KeyCode::Down, _) | (KeyCode::Char('j'), _) => {
                    sel = (sel + 1) % items.len();
                    draw(&mut out, sel, false)?;
                }
                (KeyCode::Enter, _) => {
                    clear_inline_block(&mut out, total_lines)?;
                    execute!(out, SetForegroundColor(Color::Green))?;
                    write!(out, "✓ ")?;
                    execute!(out, ResetColor)?;
                    write!(out, "{title}: {}\r\n", items[sel])?;
                    out.flush()?;
                    return Ok(Some(sel));
                }
                (KeyCode::Esc, _) | (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                    clear_inline_block(&mut out, total_lines)?;
                    write!(out, "· {title}: cancelled\r\n")?;
                    out.flush()?;
                    return Ok(None);
                }
                _ => {}
            }
        }
    }
}

/// Inline multi-select picker (Space toggles, Enter confirms).
pub fn inline_multi_select(
    title: &str,
    items: &[String],
    defaults: &[bool],
) -> io::Result<Option<Vec<usize>>> {
    if items.is_empty() {
        return Ok(Some(vec![]));
    }
    if !is_interactive_tty() {
        return Ok(Some(
            defaults
                .iter()
                .enumerate()
                .filter_map(|(i, &d)| if d { Some(i) } else { None })
                .collect(),
        ));
    }

    let mut out = io::stdout();
    let mut sel = 0usize;
    let mut checked: Vec<bool> = (0..items.len())
        .map(|i| defaults.get(i).copied().unwrap_or(true))
        .collect();
    let total_lines = (items.len() + 1) as u16;
    let _raw = RawGuard::enter()?;

    let draw = |out: &mut io::Stdout, sel: usize, checked: &[bool], first: bool| -> io::Result<()> {
        if !first {
            queue!(out, cursor::MoveUp(total_lines))?;
        }
        queue!(out, cursor::MoveToColumn(0), terminal::Clear(ClearType::CurrentLine), SetForegroundColor(Color::Cyan))?;
        write!(out, "? {title} (↑/↓ Space toggle, Enter confirm)\r\n")?;
        queue!(out, ResetColor)?;
        for (i, it) in items.iter().enumerate() {
            queue!(out, cursor::MoveToColumn(0), terminal::Clear(ClearType::CurrentLine))?;
            let mark = if checked[i] { "◉" } else { "○" };
            let ptr = if i == sel { "❯" } else { " " };
            if i == sel {
                queue!(out, SetForegroundColor(Color::Green))?;
            }
            write!(out, "  {ptr} {mark} {it}\r\n")?;
            if i == sel {
                queue!(out, ResetColor)?;
            }
        }
        out.flush()
    };

    draw(&mut out, sel, &checked, true)?;
    loop {
        if let Event::Key(KeyEvent { code, modifiers, .. }) = event::read()? {
            match (code, modifiers) {
                (KeyCode::Up, _) | (KeyCode::Char('k'), _) => {
                    sel = if sel == 0 { items.len() - 1 } else { sel - 1 };
                    draw(&mut out, sel, &checked, false)?;
                }
                (KeyCode::Down, _) | (KeyCode::Char('j'), _) => {
                    sel = (sel + 1) % items.len();
                    draw(&mut out, sel, &checked, false)?;
                }
                (KeyCode::Char(' '), _) => {
                    checked[sel] = !checked[sel];
                    draw(&mut out, sel, &checked, false)?;
                }
                (KeyCode::Enter, _) => {
                    let chosen: Vec<usize> = checked
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &c)| if c { Some(i) } else { None })
                        .collect();
                    clear_inline_block(&mut out, total_lines)?;
                    write!(out, "✓ {title}: {} selected\r\n", chosen.len())?;
                    out.flush()?;
                    return Ok(Some(chosen));
                }
                (KeyCode::Esc, _) | (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                    clear_inline_block(&mut out, total_lines)?;
                    return Ok(None);
                }
                _ => {}
            }
        }
    }
}

pub fn inline_input(prompt: &str, default_val: &str) -> io::Result<String> {
    if default_val.is_empty() {
        print!("? {prompt}: ");
    } else {
        print!("? {prompt} [{default_val}]: ");
    }
    io::stdout().flush()?;
    let mut s = String::new();
    io::stdin().read_line(&mut s)?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(default_val.to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

pub fn inline_confirm(prompt: &str, default_yes: bool) -> io::Result<bool> {
    let hint = if default_yes { "Y/n" } else { "y/N" };
    print!("? {prompt} [{hint}]: ");
    io::stdout().flush()?;
    let mut s = String::new();
    io::stdin().read_line(&mut s)?;
    let t = s.trim().to_ascii_lowercase();
    if t.is_empty() {
        return Ok(default_yes);
    }
    Ok(matches!(t.as_str(), "y" | "yes" | "true" | "1"))
}

fn clear_inline_block(out: &mut io::Stdout, lines: u16) -> io::Result<()> {
    queue!(out, cursor::MoveUp(lines))?;
    for _ in 0..lines {
        queue!(out, cursor::MoveToColumn(0), terminal::Clear(ClearType::CurrentLine))?;
        write!(out, "\r\n")?;
    }
    queue!(out, cursor::MoveUp(lines), cursor::MoveToColumn(0))?;
    Ok(())
}

/// Compact one-line status banner shown in `fx`-style shell sessions.
pub fn print_status_banner(line: &str) {
    if is_interactive_tty() {
        let mut out = io::stdout();
        let _ = execute!(out, SetForegroundColor(Color::DarkGrey));
        println!("{line}");
        let _ = execute!(out, ResetColor);
    } else {
        println!("{line}");
    }
}
