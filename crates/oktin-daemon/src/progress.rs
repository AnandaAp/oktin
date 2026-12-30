//! Zero-dependency `tqdm`-style progress bar writer for `oktin-daemon`.
//!
//! Guarantees:
//! - Single synchronized `ProgressWriter` prevents progress redraws and log lines from interleaving.
//! - Redraws are enabled iff `is_tty && TERM != "dumb" && !json_mode`.
//! - `NO_COLOR` disables ANSI color codes without suppressing monochrome TTY redraws.
//! - Falls back to ASCII (`#`/`-`) when UTF-8 output is unavailable.
//! - Normal ticks are rate-limited to `<= 10 Hz`; completion (`finish`) and error (`abort`) bypass.
//! - `total == None || total == Some(0)` renders indeterminate elapsed/rate without NaN or div-by-zero.
//! - RAII `Drop` and `clear_for_signal` ensure clean terminal state on error, unwind, or SIGINT.

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MIN_REDRAW_INTERVAL: Duration = Duration::from_millis(100); // <= 10 Hz
const BAR_WIDTH: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminalCaps {
    pub is_tty: bool,
    pub term_dumb: bool,
    pub no_color: bool,
    pub utf8: bool,
    pub json_mode: bool,
}

impl TerminalCaps {
    pub fn detect(json_mode: bool) -> Self {
        let is_tty = stderr_is_tty();
        let term_dumb = std::env::var("TERM")
            .map(|v| v.eq_ignore_ascii_case("dumb"))
            .unwrap_or(false);
        let no_color = std::env::var("NO_COLOR")
            .map(|v| !v.is_empty())
            .unwrap_or(false)
            || (is_tty && !enable_windows_vt_if_needed());
        let utf8 = detect_utf8();
        Self {
            is_tty,
            term_dumb,
            no_color,
            utf8,
            json_mode,
        }
    }

    pub fn redraw_enabled(self) -> bool {
        self.is_tty && !self.term_dumb && !self.json_mode
    }

    pub fn ansi_color_enabled(self) -> bool {
        self.redraw_enabled() && !self.no_color
    }
}

fn stderr_is_tty() -> bool {
    use std::io::IsTerminal;
    std::io::stderr().is_terminal()
}

fn enable_windows_vt_if_needed() -> bool {
    #[cfg(windows)]
    {
        const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
        const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
        unsafe extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn GetConsoleMode(h_console: *mut core::ffi::c_void, lp_mode: *mut u32) -> i32;
            fn SetConsoleMode(h_console: *mut core::ffi::c_void, dw_mode: u32) -> i32;
        }
        let h = unsafe { GetStdHandle(STD_ERROR_HANDLE) };
        const INVALID_HANDLE_VALUE: *mut core::ffi::c_void = (-1isize) as *mut core::ffi::c_void;
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            return false;
        }
        let mut mode: u32 = 0;
        if unsafe { GetConsoleMode(h, &mut mode) } == 0 {
            return false;
        }
        if (mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 {
            return true;
        }
        unsafe { SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

fn detect_utf8() -> bool {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetConsoleOutputCP() -> u32;
        }
        // 65001 == CP_UTF8; 0 means no console attached (pipe/redirect)
        let cp = unsafe { GetConsoleOutputCP() };
        cp == 65001
    }
    #[cfg(not(windows))]
    {
        for key in ["LC_ALL", "LC_CTYPE", "LANG"] {
            if let Ok(val) = std::env::var(key)
                && !val.is_empty()
            {
                let up = val.to_ascii_uppercase();
                return up.contains("UTF-8") || up.contains("UTF8");
            }
        }
        true
    }
}

struct Inner<W: Write> {
    writer: W,
    caps: TerminalCaps,
    active_line_len: usize,
    last_draw: Option<Instant>,
}

impl<W: Write> Inner<W> {
    fn clear_active_line(&mut self) {
        if self.active_line_len == 0 || !self.caps.redraw_enabled() {
            return;
        }
        if self.caps.no_color {
            let spaces = " ".repeat(self.active_line_len);
            let _ = write!(self.writer, "\r{spaces}\r");
        } else {
            let _ = write!(self.writer, "\r\x1b[2K");
        }
        let _ = self.writer.flush();
        self.active_line_len = 0;
    }

    fn write_bar_line(&mut self, line: &str, final_newline: bool) {
        if self.caps.json_mode {
            return;
        }
        if !self.caps.redraw_enabled() {
            if final_newline {
                let _ = writeln!(self.writer, "{line}");
                let _ = self.writer.flush();
            }
            return;
        }
        self.clear_active_line();
        if final_newline {
            let _ = writeln!(self.writer, "{line}");
            self.active_line_len = 0;
        } else {
            let _ = write!(self.writer, "\r{line}");
            self.active_line_len = line.chars().count();
        }
        let _ = self.writer.flush();
    }
}

/// Thread-safe synchronized writer shared between active progress bars and log emissions.
pub struct ProgressWriter<W: Write + Send = std::io::Stderr> {
    inner: Arc<Mutex<Inner<W>>>,
}

impl<W: Write + Send> Clone for ProgressWriter<W> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl ProgressWriter<std::io::Stderr> {
    pub fn stderr(json_mode: bool) -> Self {
        Self::new(std::io::stderr(), TerminalCaps::detect(json_mode))
    }

    pub fn should_suppress_from_env(log_format: Option<&str>, progress_off: Option<&str>) -> bool {
        let json_logs = log_format
            .map(|v| v.trim().eq_ignore_ascii_case("json"))
            .unwrap_or(false);
        let disabled = progress_off
            .map(|v| {
                let t = v.trim();
                t == "1" || t.eq_ignore_ascii_case("true")
            })
            .unwrap_or(false);
        json_logs || disabled
    }

    pub fn from_env_stderr() -> Self {
        let log_format = std::env::var("OKTIN_LOG_FORMAT").ok();
        let progress_off = std::env::var("OKTIN_PROGRESS_OFF").ok();
        Self::stderr(Self::should_suppress_from_env(
            log_format.as_deref(),
            progress_off.as_deref(),
        ))
    }
}

impl<W: Write + Send> ProgressWriter<W> {
    pub fn new(writer: W, caps: TerminalCaps) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                writer,
                caps,
                active_line_len: 0,
                last_draw: None,
            })),
        }
    }

    /// Prints a log/diagnostic line without interleaving against an active progress bar.
    pub fn println_log(&self, msg: &str) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear_active_line();
        let _ = writeln!(guard.writer, "{msg}");
        let _ = guard.writer.flush();
    }

    /// Explicitly clears any active progress line (safe to invoke from a SIGINT handler flag path).
    pub fn clear_for_signal(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear_active_line();
    }

    /// Creates an RAII progress bar bound to this writer.
    pub fn bar(
        &self,
        label: impl Into<String>,
        total: Option<u64>,
        unit: impl Into<String>,
    ) -> ProgressBar<W> {
        let normalized_total = total.filter(|&t| t > 0);
        ProgressBar {
            writer: self.clone(),
            label: label.into(),
            total: normalized_total,
            unit: unit.into(),
            started: Instant::now(),
            current: 0,
            finished: false,
        }
    }
}

/// Formats a single progress bar frame purely (no I/O) for unit testing and reuse.
pub fn format_bar_line(
    label: &str,
    current: u64,
    total: Option<u64>,
    unit: &str,
    elapsed: Duration,
    caps: TerminalCaps,
) -> String {
    let secs = elapsed.as_secs_f64();
    let rate = if secs > 1e-6 {
        (current as f64) / secs
    } else {
        0.0
    };
    let color = caps.ansi_color_enabled();
    let (fill_ch, empty_ch) = if caps.utf8 {
        ('█', '░')
    } else {
        ('#', '-')
    };

    match total.filter(|&t| t > 0) {
        Some(tot) => {
            let clamped = current.min(tot);
            let frac = (clamped as f64) / (tot as f64);
            let pct = (frac * 100.0).clamp(0.0, 100.0);
            let filled = ((frac * BAR_WIDTH as f64).round() as usize).min(BAR_WIDTH);
            let empty = BAR_WIDTH - filled;
            let bar: String = std::iter::repeat_n(fill_ch, filled)
                .chain(std::iter::repeat_n(empty_ch, empty))
                .collect();
            let eta_str = if rate > 1e-6 && clamped < tot {
                let rem = (tot - clamped) as f64 / rate;
                format_duration(rem)
            } else {
                "00:00".to_string()
            };
            let elapsed_str = format_duration(secs);
            if color {
                format!(
                    "\x1b[1m{label}\x1b[0m: {pct:5.1}%|\x1b[32m{bar}\x1b[0m| {clamped}/{tot} {unit} [{elapsed_str}<{eta_str}, {rate:.1} {unit}/s]"
                )
            } else {
                format!(
                    "{label}: {pct:5.1}%|{bar}| {clamped}/{tot} {unit} [{elapsed_str}<{eta_str}, {rate:.1} {unit}/s]"
                )
            }
        }
        None => {
            let elapsed_str = format_duration(secs);
            if color {
                format!(
                    "\x1b[1m{label}\x1b[0m: {current} {unit} [{elapsed_str}, {rate:.1} {unit}/s]"
                )
            } else {
                format!("{label}: {current} {unit} [{elapsed_str}, {rate:.1} {unit}/s]")
            }
        }
    }
}

fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "00:00".to_string();
    }
    let total_s = secs.round() as u64;
    let h = total_s / 3600;
    let m = (total_s % 3600) / 60;
    let s = total_s % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

/// RAII progress bar that guarantees terminal line cleanup on drop, error, or panic unwind.
pub struct ProgressBar<W: Write + Send = std::io::Stderr> {
    writer: ProgressWriter<W>,
    label: String,
    total: Option<u64>,
    unit: String,
    started: Instant,
    current: u64,
    finished: bool,
}

impl<W: Write + Send> ProgressBar<W> {
    pub fn set(&mut self, current: u64) {
        self.current = current;
        self.draw_at(Instant::now(), false);
    }

    pub fn inc(&mut self, delta: u64) {
        self.current = self.current.saturating_add(delta);
        self.draw_at(Instant::now(), false);
    }

    fn draw_at(&mut self, now: Instant, force: bool) {
        self.draw_inner(now, force, false);
    }

    fn draw_inner(&mut self, now: Instant, force: bool, final_newline: bool) {
        if self.finished {
            return;
        }
        let mut guard = self.writer.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.caps.json_mode {
            return;
        }
        if !force && !guard.caps.redraw_enabled() {
            return;
        }
        if !force
            && guard
                .last_draw
                .is_some_and(|prev| now.duration_since(prev) < MIN_REDRAW_INTERVAL)
        {
            return;
        }
        let elapsed = now.saturating_duration_since(self.started);
        let line = format_bar_line(
            &self.label,
            self.current,
            self.total,
            &self.unit,
            elapsed,
            guard.caps,
        );
        guard.write_bar_line(&line, final_newline);
        guard.last_draw = Some(now);
    }

    /// Bypasses rate limiting and prints the final 100% line with a trailing newline.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        if let Some(tot) = self.total {
            self.current = tot;
        }
        self.draw_inner(Instant::now(), true, true);
        self.finished = true;
    }

    /// Bypasses rate limiting, clears the active bar, and emits a clean error status line.
    pub fn abort(&mut self, reason: &str) {
        if self.finished {
            return;
        }
        let json_mode = self
            .writer
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .caps
            .json_mode;
        if !json_mode {
            self.writer
                .println_log(&format!("{}: aborted ({reason})", self.label));
        }
        self.finished = true;
    }
}

impl<W: Write + Send> Drop for ProgressBar<W> {
    fn drop(&mut self) {
        if !self.finished {
            self.writer.clear_for_signal();
            self.finished = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl SharedBuf {
        fn text(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
        }
    }

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test_terminal_caps_matrix() {
        let base = TerminalCaps {
            is_tty: true,
            term_dumb: false,
            no_color: false,
            utf8: true,
            json_mode: false,
        };
        assert!(base.redraw_enabled());
        assert!(base.ansi_color_enabled());

        let no_tty = TerminalCaps {
            is_tty: false,
            ..base
        };
        assert!(!no_tty.redraw_enabled());
        assert!(!no_tty.ansi_color_enabled());

        let dumb = TerminalCaps {
            term_dumb: true,
            ..base
        };
        assert!(!dumb.redraw_enabled());

        let no_color = TerminalCaps {
            no_color: true,
            ..base
        };
        assert!(
            no_color.redraw_enabled(),
            "NO_COLOR must not disable TTY redraw"
        );
        assert!(!no_color.ansi_color_enabled());

        let json = TerminalCaps {
            json_mode: true,
            ..base
        };
        assert!(!json.redraw_enabled());
    }

    #[test]
    fn test_ascii_fallback_and_indeterminate_total() {
        let ascii_caps = TerminalCaps {
            is_tty: true,
            term_dumb: false,
            no_color: true,
            utf8: false,
            json_mode: false,
        };
        let det = format_bar_line(
            "pull",
            50,
            Some(100),
            "MB",
            Duration::from_secs(5),
            ascii_caps,
        );
        assert!(det.contains("50.0%"), "got: {det}");
        assert!(
            det.contains('#') && det.contains('-'),
            "expected ASCII bar: {det}"
        );
        assert!(
            !det.contains("\x1b["),
            "NO_COLOR must strip ANSI escapes: {det}"
        );

        let ind_none = format_bar_line(
            "prefill",
            120,
            None,
            "tok",
            Duration::from_secs(2),
            ascii_caps,
        );
        assert!(!ind_none.contains("NaN") && !ind_none.contains("inf"));
        assert!(ind_none.contains("60.0 tok/s"), "got: {ind_none}");

        let ind_zero = format_bar_line(
            "prefill",
            120,
            Some(0),
            "tok",
            Duration::from_secs(2),
            ascii_caps,
        );
        assert!(!ind_zero.contains("NaN") && !ind_zero.contains("inf"));
        assert!(ind_zero.contains("60.0 tok/s"), "got: {ind_zero}");
    }

    #[test]
    fn test_throttle_and_final_flush() {
        let buf = SharedBuf::default();
        let caps = TerminalCaps {
            is_tty: true,
            term_dumb: false,
            no_color: false,
            utf8: true,
            json_mode: false,
        };
        let pw = ProgressWriter::new(buf.clone(), caps);
        let mut bar = pw.bar("load", Some(100), "layer");
        let t0 = Instant::now();
        bar.draw_at(t0, false);
        bar.current = 10;
        bar.draw_at(t0 + Duration::from_millis(20), false); // throttled
        bar.current = 20;
        bar.draw_at(t0 + Duration::from_millis(50), false); // throttled
        let mid = buf.text();
        assert!(
            !mid.contains("10/100") && !mid.contains("20/100"),
            "throttled draw leaked: {mid}"
        );

        bar.current = 50;
        bar.draw_at(t0 + Duration::from_millis(120), false); // allowed
        assert!(buf.text().contains("50/100"));

        bar.finish(); // bypasses throttle
        assert!(buf.text().contains("100/100"));
        assert!(buf.text().ends_with('\n'));
    }

    #[test]
    fn test_log_interleaving_and_drop_cleanup() {
        let buf = SharedBuf::default();
        let caps = TerminalCaps {
            is_tty: true,
            term_dumb: false,
            no_color: false,
            utf8: true,
            json_mode: false,
        };
        let pw = ProgressWriter::new(buf.clone(), caps);
        {
            let mut bar = pw.bar("layers", Some(40), "layer");
            bar.set(10);
            pw.println_log("[info] layer 10 loaded");
            // Drop without finish() must clear the active bar cleanly
            bar.set(20);
        }
        let out = buf.text();
        assert!(out.contains("[info] layer 10 loaded\n"));
        assert!(out.contains("\r\x1b[2K"));
    }

    #[test]
    fn test_json_mode_suppresses_all_bar_output() {
        let buf = SharedBuf::default();
        let caps = TerminalCaps {
            is_tty: true,
            term_dumb: false,
            no_color: false,
            utf8: true,
            json_mode: true,
        };
        let pw = ProgressWriter::new(buf.clone(), caps);
        {
            let mut bar = pw.bar("Loading GPU", Some(28), "layer");
            bar.set(14);
            bar.finish();
        }
        {
            let mut bar = pw.bar("Loading GPU", Some(28), "layer");
            bar.abort("cancelled");
        }
        assert!(
            buf.text().is_empty(),
            "json_mode must suppress all progress output, got: {:?}",
            buf.text()
        );
    }

    #[test]
    fn test_should_suppress_from_env() {
        assert!(!ProgressWriter::should_suppress_from_env(None, None));
        assert!(!ProgressWriter::should_suppress_from_env(
            Some("text"),
            Some("0")
        ));
        assert!(ProgressWriter::should_suppress_from_env(Some("json"), None));
        assert!(ProgressWriter::should_suppress_from_env(
            Some(" JSON "),
            None
        ));
        assert!(ProgressWriter::should_suppress_from_env(None, Some("1")));
        assert!(ProgressWriter::should_suppress_from_env(None, Some("true")));
    }
}
