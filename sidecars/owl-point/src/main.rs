use owl_point::{Job, Reply, Result};
use serde_json::{Value, json};
use std::{
    env,
    io::{Read, Write},
    net::TcpStream,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tiny_http::{Header, Request, Response, Server};
use ureq::Agent;
const MAX_BODY: usize = 24 * 1024 * 1024;
struct Backend {
    agent: Agent,
    url: String,
    model: String,
}
impl Backend {
    fn new() -> Result<Self> {
        let url = env::var("OWL_BACKEND").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
        if !url.starts_with("http://") {
            return Err("expected a local HTTP backend".into());
        }
        let config = Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(45)))
            .build();
        Ok(Self {
            agent: config.into(),
            url: url.trim_end_matches('/').into(),
            model: env::var("OWL_MODEL").unwrap_or_else(|_| "gui-owl-1.5-8b".into()),
        })
    }
    fn health(&self) -> Result<bool> {
        let mut r = self
            .agent
            .get(format!("{}/health", self.url))
            .config()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .call()?;
        let json: Value =
            serde_json::from_slice(&r.body_mut().with_config().limit(16384).read_to_vec()?)?;
        Ok(r.status().is_success() && json["status"] == "ok")
    }
    fn ask(&self, png: &str, prompt: &str, grammar: &str, limit: u32) -> Result<Reply> {
        let body = json!({"model":self.model,"temperature":0,"max_tokens":limit,"cache_prompt":true,"grammar":grammar,
 "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":format!("data:image/png;base64,{png}")}},{"type":"text","text":prompt}]}]});
        let mut r = self
            .agent
            .post(format!("{}/v1/chat/completions", self.url))
            .header("Content-Type", "application/json")
            .send(serde_json::to_vec(&body)?)?;
        if !r.status().is_success() {
            return Err("backend failure".into());
        }
        let response: Value = serde_json::from_slice(
            &r.body_mut()
                .with_config()
                .limit(1024 * 1024)
                .read_to_vec()?,
        )?;
        let choice = &response["choices"][0];
        if choice["finish_reason"] != "stop" {
            return Err("incomplete response".into());
        }
        Ok((
            choice["message"]["content"]
                .as_str()
                .ok_or("missing answer")?
                .into(),
            response["timings"]["cache_n"].as_u64(),
        ))
    }
}
fn reply(req: Request, status: u16, json: Value) {
    let r = Response::from_string(json.to_string())
        .with_status_code(status)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
        .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
    let _ = req.respond(r);
}
fn handle(mut req: Request, backend: &Backend) {
    let mut data = Vec::new();
    if !matches!(req.body_length(),Some(n) if (1..=MAX_BODY).contains(&n)) {
        return reply(req, 413, json!({"error":"invalid request size"}));
    }
    if req
        .as_reader()
        .take(MAX_BODY as u64 + 1)
        .read_to_end(&mut data)
        .is_err()
        || data.len() > MAX_BODY
    {
        return reply(req, 400, json!({"error":"invalid request body"}));
    }
    let Ok(job) = Job::parse(&data) else {
        return reply(
            req,
            400,
            json!({"error":"invalid screenshot, target or plan"}),
        );
    };
    match job.propose(|s, g, n| backend.ask(&job.png, s, g, n)) {
        Ok(value) => reply(req, 200, value),
        Err(_) => reply(req, 502, json!({"error":"invalid backend response"})),
    }
}
struct Slot(Arc<AtomicBool>);
impl Drop for Slot {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release)
    }
}
fn main() -> Result<()> {
    let port = env::var("OWL_POINT_PORT")
        .unwrap_or_else(|_| "8081".into())
        .parse::<u16>()?;
    if env::args().nth(1).as_deref() == Some("--health") {
        let mut s = TcpStream::connect(("127.0.0.1", port))?;
        s.set_read_timeout(Some(Duration::from_secs(4)))?;
        s.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")?;
        let mut buf = String::new();
        s.take(2048).read_to_string(&mut buf)?;
        return if buf.contains("200 OK") {
            Ok(())
        } else {
            Err("unhealthy".into())
        };
    }
    let server = Server::http((
        env::var("OWL_POINT_HOST").unwrap_or_else(|_| "127.0.0.1".into()),
        port,
    ))?;
    let backend = Arc::new(Backend::new()?);
    let busy = Arc::new(AtomicBool::new(false));
    for req in server.incoming_requests() {
        match (req.method().as_str(), req.url()) {
            ("GET", "/health") => {
                if backend.health().unwrap_or(false) {
                    reply(req, 200, json!({"status":"ok"}))
                } else {
                    reply(req, 503, json!({"status":"unavailable"}))
                }
            }
            ("POST", "/v1/point") => {
                if !req.headers().iter().any(|h| {
                    h.field.equiv("Content-Type")
                        && h.value
                            .as_str()
                            .split(';')
                            .next()
                            .is_some_and(|s| s.trim().eq_ignore_ascii_case("application/json"))
                }) {
                    reply(req, 415, json!({"error":"expected application/json"}))
                } else if busy.swap(true, Ordering::AcqRel) {
                    reply(req, 429, json!({"error":"busy"}))
                } else {
                    let slot = Slot(busy.clone());
                    let service = backend.clone();
                    std::thread::spawn(move || {
                        let _slot = slot;
                        handle(req, &service)
                    });
                }
            }
            _ => reply(req, 404, json!({"error":"unknown endpoint"})),
        }
    }
    Ok(())
}

#[cfg(test)]
mod http_tests;
