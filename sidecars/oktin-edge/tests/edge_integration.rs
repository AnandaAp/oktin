use oktin_edge::{CommercialGateway, EdgeServer, TenantProfile};
use oktin_ipc::{
    IpcServer, Method, ModelDescriptor, Request, TokenUsage, format_delta, format_done,
    format_models_list, format_pong,
};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn temp_path(name: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    std::env::temp_dir().join(format!("oktin_edge_test_{name}_{nanos}.{ext}"))
}

fn spawn_mock_ipc_daemon(server: IpcServer) -> std::sync::mpsc::Receiver<Request> {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        loop {
            let Ok(mut stream) = server.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                if let Ok(req) = Request::parse_ndjson_line(&line) {
                    let _ = tx.send(req.clone());
                    match req.method {
                        Method::Ping => {
                            let _ = writeln!(stream, "{}", format_pong(&req.id));
                        }
                        Method::ModelsList => {
                            let _ = writeln!(
                                stream,
                                "{}",
                                format_models_list(
                                    &req.id,
                                    &[
                                        ModelDescriptor {
                                            id: "tiny-test-bf16".to_string(),
                                            context_len: 2048,
                                            quantization: "Q4_G64".to_string(),
                                        },
                                        ModelDescriptor {
                                            id: "org/model".to_string(),
                                            context_len: 32768,
                                            quantization: "Q4_G64".to_string(),
                                        }
                                    ]
                                )
                            );
                        }
                        Method::InferStream => {
                            let _ = writeln!(stream, "{}", format_delta(&req.id, "ok "));
                            let _ = writeln!(stream, "{}", format_delta(&req.id, "done"));
                            let _ = writeln!(
                                stream,
                                "{}",
                                format_done(
                                    &req.id,
                                    TokenUsage {
                                        prompt_tokens: 8,
                                        cached_tokens: 0,
                                        output_tokens: 2,
                                        ttft_ms: 5,
                                    }
                                )
                            );
                        }
                        _ => {
                            let _ = writeln!(stream, "{}", format_pong(&req.id));
                        }
                    }
                    let _ = stream.flush();
                }
                line.clear();
            }
        }
    });
    rx
}

#[test]
fn test_edge_sidecar_http_openai_bridge_and_metering() {
    let sock = temp_path("edge_integ", "sock");
    let server = IpcServer::bind_at(&sock).expect("bind UDS");
    spawn_mock_ipc_daemon(server);
    thread::sleep(Duration::from_millis(30));

    // Configure Edge Gateway
    let mut gw = CommercialGateway::new(&sock);
    gw.register_key(
        "sk-test-edge-key",
        TenantProfile {
            tenant_id: "edge-corp".to_string(),
            rps_limit: 50.0,
            price_per_1m_tokens: 2.0,
        },
    );

    let edge = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw)).expect("bind edge");
    let edge_addr = edge.local_addr().expect("local addr");
    thread::spawn(move || {
        let _ = edge.serve();
    });
    thread::sleep(Duration::from_millis(30));

    // 1. GET /healthz (No auth required)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let req = "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n";
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("{\"status\":\"ok\"}"));
    }

    // 2. POST /v1/chat/completions without auth (Must return 401 Unauthorized)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"messages\":[{\"role\":\"user\",\"content\":\"halo\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 401 Unauthorized"));
        assert!(resp.contains("unauthorized"));
    }

    // 3. POST /v1/chat/completions (Buffered JSON with valid Bearer key)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"messages\":[{\"role\":\"user\",\"content\":\"Oktin Edge Test\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-edge-key\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("chat.completion"));
        assert!(resp.contains("\"usage\":"));
    }

    // 4. POST /v1/chat/completions (SSE Streaming)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"SSE stream test\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-edge-key\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("text/event-stream"));
        assert!(resp.contains("data: [DONE]"));
    }

    // 5. GET /v1/metering (Verify token usage recorded and billed)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let req = "GET /v1/metering HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-edge-key\r\n\r\n";
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("\"tenant_id\":\"edge-corp\""));
        assert!(resp.contains("\"total_requests\":2"));
    }

    // 6. Test loopback no-auth mode for local OpenCode integration
    {
        let mut gw2 = CommercialGateway::new(&sock);
        gw2.set_loopback_no_auth(true);
        let edge_noauth = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw2))
            .expect("bind edge noauth");
        let edge_noauth_addr = edge_noauth.local_addr().expect("local addr");
        thread::spawn(move || {
            let _ = edge_noauth.serve();
        });
        thread::sleep(Duration::from_millis(30));

        let mut stream = TcpStream::connect(edge_noauth_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"messages\":[{\"role\":\"user\",\"content\":\"opencode local\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("chat.completion"));
    }

    // 7. Test case-insensitive headers (AUTHORIZATION / CONTENT-LENGTH) and 431 oversized header guard
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let req = "GET /v1/metering HTTP/1.1\r\nHost: localhost\r\nAUTHORIZATION: Bearer sk-test-edge-key\r\n\r\n";
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
    }
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let huge = "X-Pad: ".to_string() + &"a".repeat(20 * 1024);
        let req = format!("GET /health HTTP/1.1\r\nHost: localhost\r\n{huge}\r\n\r\n");
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 431"));
    }

    let _ = std::fs::remove_file(&sock);
}

#[test]
fn model_paths_and_aliases_round_trip_over_http_and_ipc() {
    let sock = temp_path("model_alias", "sock");
    let requests = spawn_mock_ipc_daemon(IpcServer::bind_at(&sock).unwrap());
    let mut gw = CommercialGateway::new(&sock);
    gw.set_loopback_no_auth(true);
    gw.register_model_alias("team/chat", "org/model").unwrap();
    gw.register_model_alias("offline", "missing").unwrap();
    let edge = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw)).unwrap();
    let addr = edge.local_addr().unwrap();
    thread::spawn(move || edge.serve());

    let request = |route: &str, body: &str| {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(
            stream,
            "{route} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        resp
    };
    let list = request("GET /v1/models", "");
    assert!(list.contains(r#""id":"team/chat""#));
    assert!(list.contains(r#""id":"org/model""#));
    assert!(!list.contains("offline"));
    for id in [
        "org/model",
        "org%2Fmodel",
        "team/chat",
        "team%2fchat?detail=true",
    ] {
        let detail = request(&format!("GET /v1/models/{id}"), "");
        assert!(detail.starts_with("HTTP/1.1 200"), "{detail}");
        assert!(detail.contains(r#""root":"org/model""#));
        assert!(detail.contains(r#""max_model_len":32768"#));
    }
    for id in [
        "unknown",
        "org%252Fmodel",
        "offline",
        "team//chat",
        "team/%2e%2e",
    ] {
        let resp = request(&format!("GET /v1/models/{id}"), "");
        assert!(resp.starts_with("HTTP/1.1 404"), "{resp}");
    }
    for stream in [false, true] {
        let body = format!(
            r#"{{"metadata":{{"model":"wrong"}},"model":"team\u002fchat","stream":{stream},"max_tokens":5,"messages":[{{"role":"user","content":"hello"}}]}}"#
        );
        let resp = request("POST /v1/chat/completions", &body);
        assert!(resp.contains(r#""model":"team/chat""#), "{resp}");
        assert_eq!(resp.contains("data: [DONE]"), stream);
        let mut seen = requests
            .try_iter()
            .filter(|r| matches!(r.method, Method::SessionConfig | Method::InferStream));
        for expected in [Method::SessionConfig, Method::InferStream] {
            let req = seen.next().unwrap();
            assert_eq!(req.method, expected);
            assert_eq!(req.model.as_deref(), Some("org/model"));
        }
    }
    let _ = std::fs::remove_file(sock);
}
