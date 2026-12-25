use decflow_core::ProviderError;
use serde_json::Value;
use std::io::Read;
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_PAGE_BYTES: u64 = 20_000_000;
const DEFAULT_MAX_RETRIES: u32 = 4;
const BASE_DELAY: Duration = Duration::from_secs(1);
const MAX_DELAY: Duration = Duration::from_secs(60);

/// The crate's one connection pool. ureq 2 keeps a single idle connection per host unless told
/// otherwise, so parallel workers would keep redoing TCP and TLS handshakes. The overall
/// deadline is needed because ureq 2 drops the read timeout on a reused connection.
pub(crate) fn agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout(Duration::from_secs(180))
            .max_idle_connections_per_host(64)
            .build()
    })
}

/// The type and the bytes of a public web page or file.
pub fn fetch(url: &str) -> Result<(String, Vec<u8>), String> {
    let reply = agent().get(url).call().map_err(|e| match e {
        ureq::Error::Status(code, _) => format!("HTTP {code}"),
        ureq::Error::Transport(t) => t.to_string(),
    })?;
    let host = |u: &str| u.split('/').nth(2).unwrap_or("").trim_start_matches("www.").to_string();
    let end = reply.get_url().to_string();
    if host(&end) != host(url) || ["/login", "/signin", "/sign_in"].iter().any(|p| end.contains(p)) {
        return Err(format!("it leads to {}, probably to sign in", host(&end)));
    }
    let mime = reply.content_type().to_string();
    let mut bytes = Vec::new();
    reply.into_reader().take(MAX_PAGE_BYTES).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    Ok((mime, bytes))
}

/// Statuses that mean "try again later" rather than "this request is wrong".
fn is_retryable(status: u16) -> bool {
    matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
}

/// POST JSON to a model API. Model calls have no side effects, so a busy or unreachable
/// endpoint is retried with growing delays. `Retry-After` is respected when the server sends
/// it. Set `DECFLOW_HTTP_MAX_RETRIES=0` to turn retries off.
pub(crate) fn post_json(request: ureq::Request, body: &Value, what: &str) -> Result<Value, ProviderError> {
    let max_retries = std::env::var("DECFLOW_HTTP_MAX_RETRIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_MAX_RETRIES);
    post_json_with(request, body, what, max_retries, BASE_DELAY)
}

fn post_json_with(
    request: ureq::Request,
    body: &Value,
    what: &str,
    max_retries: u32,
    base_delay: Duration,
) -> Result<Value, ProviderError> {
    let mut attempt = 0;
    loop {
        let (error, wait) = match request.clone().send_json(body) {
            Ok(r) => {
                return r
                    .into_json()
                    .map_err(|e| ProviderError::Protocol(format!("invalid JSON from {what}: {e}")));
            }
            Err(ureq::Error::Status(code, r)) => {
                let retry_after = r
                    .header("Retry-After")
                    .and_then(|v| v.trim().parse().ok())
                    .map(Duration::from_secs);
                let text: String = r.into_string().unwrap_or_default().chars().take(500).collect();
                let error = ProviderError::Transport(format!("HTTP {code} from {what}: {text}"));
                if !is_retryable(code) {
                    return Err(error);
                }
                (error, retry_after)
            }
            Err(ureq::Error::Transport(t)) => {
                (ProviderError::Transport(format!("request to {what} failed: {t}")), None)
            }
        };
        if attempt >= max_retries {
            return Err(error);
        }
        thread::sleep(wait.unwrap_or_else(|| backoff(base_delay, attempt)).min(MAX_DELAY));
        attempt += 1;
    }
}

/// Doubling delay plus up to 50% jitter, so parallel workers do not retry together.
fn backoff(base: Duration, attempt: u32) -> Duration {
    let delay = base.saturating_mul(1 << attempt.min(6));
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    delay + delay.mul_f64(f64::from(nanos % 1000) / 2000.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Serves one canned response per connection and returns how many requests arrived.
    fn serve(responses: Vec<&'static str>) -> (String, thread::JoinHandle<usize>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/x", listener.local_addr().unwrap());
        let handle = thread::spawn(move || {
            let mut served = 0;
            for response in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                while !buf.ends_with(b"}") {
                    let n = stream.read(&mut chunk).unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                stream.write_all(response.as_bytes()).unwrap();
                served += 1;
            }
            served
        });
        (url, handle)
    }

    const BUSY: &str = "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    const DOWN: &str = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndown";
    const BAD: &str = "HTTP/1.1 400 Bad Request\r\nContent-Length: 3\r\nConnection: close\r\n\r\nbad";
    const OK: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";

    fn post(url: &str, retries: u32) -> Result<Value, ProviderError> {
        post_json_with(ureq::post(url), &json!({"q": 1}), "test", retries, Duration::from_millis(1))
    }

    #[test]
    fn retries_busy_and_unavailable_then_succeeds() {
        let (url, server) = serve(vec![BUSY, DOWN, OK]);
        assert_eq!(post(&url, 4).unwrap(), json!({"ok": true}));
        assert_eq!(server.join().unwrap(), 3);
    }

    #[test]
    fn gives_up_after_the_retry_limit_and_reports_the_last_error() {
        let (url, server) = serve(vec![DOWN, DOWN]);
        let err = post(&url, 1).unwrap_err().to_string();
        assert!(err.contains("HTTP 503") && err.contains("down"), "{err}");
        assert_eq!(server.join().unwrap(), 2);
    }

    #[test]
    fn does_not_retry_a_bad_request() {
        let (url, server) = serve(vec![BAD]);
        assert!(post(&url, 4).unwrap_err().to_string().contains("HTTP 400"));
        assert_eq!(server.join().unwrap(), 1);
    }
}
