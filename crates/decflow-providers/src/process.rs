use decflow_core::ProviderError;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_STDERR_BYTES: usize = 64 * 1024;

/// Bounded ring buffer capturing child `stderr` concurrently so a noisy subprocess
/// can never deadlock on a full 64 KiB OS pipe.
#[derive(Clone, Default)]
pub struct BoundedStderr {
    buf: Arc<Mutex<VecDeque<u8>>>,
}

impl BoundedStderr {
    pub fn spawn_drain(mut stderr: std::process::ChildStderr) -> (Self, JoinHandle<()>) {
        let store = Self::default();
        let buf_clone = Arc::clone(&store.buf);
        let handle = thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if let Ok(mut q) = buf_clone.lock() {
                            for &b in &chunk[..n] {
                                if q.len() >= MAX_STDERR_BYTES {
                                    q.pop_front();
                                }
                                q.push_back(b);
                            }
                        }
                    }
                }
            }
        });
        (store, handle)
    }

    pub fn lossy_string(&self, max_chars: usize) -> String {
        let bytes: Vec<u8> = self
            .buf
            .lock()
            .map(|q| q.iter().copied().collect())
            .unwrap_or_default();
        let full = String::from_utf8_lossy(&bytes);
        let s: String = full.trim().chars().take(max_chars).collect();
        s
    }
}

/// Configure a `Command` to spawn in its own Unix process group so timeouts can kill
/// the entire process tree cleanly (zero extra crate dependencies).
pub fn configure_process_group(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(not(unix))]
    {
        let _ = cmd;
    }
}

/// Kill a child and (on Unix) its entire process group.
pub fn kill_process_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        let pid = child.id() as i32;
        if pid > 0 {
            // SAFETY: sending SIGKILL (9) to the negative PID targets the child's own process group
            // created via `process_group(0)` in `configure_process_group`.
            unsafe {
                kill(-pid, 9);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub struct ProcessOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr_snippet: String,
    pub timed_out: bool,
}

/// `cmd[0]` with the rest as arguments, never through a shell. `cmd` must not be empty.
pub(crate) fn command(cmd: &[String], cwd: Option<&str>) -> Command {
    let mut command = Command::new(&cmd[0]);
    command.args(&cmd[1..]);
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }
    command
}

/// Execute a `Command` with stdin payload, concurrent stdout + bounded-stderr drain,
/// and enforced wall-clock timeout with process-group kill.
pub fn run_command_with_timeout(
    mut cmd: Command,
    stdin_payload: &[u8],
    timeout: Duration,
    label: &str,
) -> Result<ProcessOutput, ProviderError> {
    configure_process_group(&mut cmd);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| ProviderError::Tool(label.to_string(), format!("failed spawning process: {e}")))?;

    let stderr_opt = child.stderr.take();
    let stdout_opt = child.stdout.take();
    let mut stdin_opt = child.stdin.take();

    let (stderr_buf, stderr_join) = match stderr_opt {
        Some(se) => {
            let (b, j) = BoundedStderr::spawn_drain(se);
            (b, Some(j))
        }
        None => (BoundedStderr::default(), None),
    };

    let stdout_join = stdout_opt.map(|mut so| {
        thread::spawn(move || {
            let mut out = Vec::new();
            let _ = so.read_to_end(&mut out);
            out
        })
    });

    if let Some(mut stdin) = stdin_opt.take() {
        let data = stdin_payload.to_vec();
        thread::spawn(move || {
            let _ = stdin.write_all(&data);
            drop(stdin);
        });
    }

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    kill_process_tree(&mut child);
                    break child.wait().map_err(|e| {
                        ProviderError::Tool(label.to_string(), format!("wait after kill failed: {e}"))
                    })?;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                kill_process_tree(&mut child);
                return Err(ProviderError::Tool(label.to_string(), format!("try_wait failed: {e}")));
            }
        }
    };

    let stdout = stdout_join
        .and_then(|j| j.join().ok())
        .unwrap_or_default();
    if let Some(j) = stderr_join {
        let _ = j.join();
    }
    let stderr_snippet = stderr_buf.lossy_string(400);

    Ok(ProcessOutput {
        status,
        stdout,
        stderr_snippet,
        timed_out,
    })
}

/// Interactive stdio JSON-RPC child handle with bounded stderr draining and timed line reads.
/// Eliminates both 64 KiB stderr deadlocks and infinite blocking reads on hung peers.
pub struct ManagedRpcChild {
    child: Child,
    pub stdin: Option<ChildStdin>,
    lines_rx: Receiver<Result<String, String>>,
    stderr_buf: BoundedStderr,
    _stderr_join: Option<JoinHandle<()>>,
}

impl ManagedRpcChild {
    pub fn spawn(mut cmd: Command, label: &str) -> Result<Self, ProviderError> {
        configure_process_group(&mut cmd);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| ProviderError::Tool(label.to_string(), format!("failed spawning RPC child: {e}")))?;

        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ProviderError::Tool(label.to_string(), "missing RPC stdout".into()))?;
        let (stderr_buf, stderr_join) = match child.stderr.take() {
            Some(se) => {
                let (b, j) = BoundedStderr::spawn_drain(se);
                (b, Some(j))
            }
            None => (BoundedStderr::default(), None),
        };

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(line.clone())).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e.to_string()));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            lines_rx: rx,
            stderr_buf,
            _stderr_join: stderr_join,
        })
    }

    pub fn send_json(&mut self, msg: &serde_json::Value, label: &str) -> Result<(), ProviderError> {
        let Some(w) = self.stdin.as_mut() else {
            return Err(ProviderError::Tool(label.to_string(), "RPC stdin closed".into()));
        };
        let line = serde_json::to_string(msg)
            .map_err(|e| ProviderError::Protocol(format!("JSON encode error: {e}")))?;
        writeln!(w, "{line}")
            .and_then(|_| w.flush())
            .map_err(|e| ProviderError::Transport(format!("{label} write error: {e}")))
    }

    /// Read one line before `deadline`. Returns `Ok(None)` on EOF.
    pub fn read_line_deadline(
        &self,
        deadline: Instant,
        label: &str,
    ) -> Result<Option<String>, ProviderError> {
        let now = Instant::now();
        if now >= deadline {
            return Err(ProviderError::Tool(
                label.to_string(),
                format!("timed out waiting for RPC response (stderr: {})", self.stderr_snippet()),
            ));
        }
        match self.lines_rx.recv_timeout(deadline - now) {
            Ok(Ok(line)) => Ok(Some(line)),
            Ok(Err(e)) => Err(ProviderError::Transport(format!("{label} read error: {e}"))),
            Err(RecvTimeoutError::Disconnected) => Ok(None),
            Err(RecvTimeoutError::Timeout) => Err(ProviderError::Tool(
                label.to_string(),
                format!("timed out waiting for RPC response (stderr: {})", self.stderr_snippet()),
            )),
        }
    }

    pub fn stderr_snippet(&self) -> String {
        self.stderr_buf.lossy_string(300)
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn shutdown(&mut self) {
        self.stdin.take();
        let deadline = Instant::now() + Duration::from_millis(500);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
                _ => {
                    kill_process_tree(&mut self.child);
                    return;
                }
            }
        }
    }

    pub fn kill(&mut self) {
        self.stdin.take();
        kill_process_tree(&mut self.child);
    }
}

impl Drop for ManagedRpcChild {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_timeout_and_drains_large_stderr_without_deadlock() {
        // 1. Timeout kills hanging process quickly.
        let mut cmd = Command::new("/bin/bash");
        cmd.args(["-c", "sleep 30"]);
        let t0 = Instant::now();
        let out = run_command_with_timeout(cmd, b"", Duration::from_millis(200), "hang").unwrap();
        assert!(out.timed_out);
        assert!(t0.elapsed() < Duration::from_secs(5));

        // 2. Writing > 256 KiB to stderr never deadlocks and stdout is preserved.
        let mut cmd2 = Command::new("/bin/bash");
        cmd2.args(["-c", "python3 -c 'import sys; sys.stderr.write(\"E\"*300000); sys.stdout.write(\"OK\")'"]);
        let out2 = run_command_with_timeout(cmd2, b"", Duration::from_secs(5), "noisy").unwrap();
        assert!(!out2.timed_out);
        assert!(out2.status.success());
        assert_eq!(String::from_utf8_lossy(&out2.stdout), "OK");
    }
}
