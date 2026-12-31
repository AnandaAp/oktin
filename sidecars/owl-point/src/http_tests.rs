use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use std::thread;

#[test]
fn http_validates_the_frame_and_rejects_an_incomplete_answer() -> Result<()> {
    let mock = Server::http("127.0.0.1:0")?;
    let frontend = Server::http("127.0.0.1:0")?;
    let url = format!("http://{}/v1/point", frontend.server_addr());
    let timeout = Duration::from_secs(5);
    let agent: Agent = Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into();
    let backend = Backend {
        agent: agent.clone(),
        url: format!("http://{}", mock.server_addr()),
        model: "local-vision".into(),
    };
    let mut image = Vec::new();
    png::Encoder::new(&mut image, 32, 32)
        .write_header()?
        .write_image_data(&[0; 32 * 32])?;
    let body = serde_json::to_vec(&json!({"target":"Save","png":STANDARD.encode(&image)}))?;

    let upstream = thread::spawn(move || -> Result<()> {
        let req = mock
            .recv_timeout(timeout)?
            .ok_or("missing health request")?;
        assert_eq!(req.url(), "/health");
        reply(req, 200, json!({"status":"ok"}));
        for why in ["stop", "length"] {
            let mut req = mock
                .recv_timeout(timeout)?
                .ok_or("missing vision request")?;
            assert_eq!(req.url(), "/v1/chat/completions");
            let payload: Value = serde_json::from_reader(req.as_reader())?;
            assert_eq!(payload["model"], "local-vision");
            assert_eq!(payload["temperature"], 0);
            let data = &payload["messages"][0]["content"][0]["image_url"]["url"];
            assert_eq!(
                data,
                &format!("data:image/png;base64,{}", STANDARD.encode(&image))
            );
            reply(
                req,
                200,
                json!({"choices":[{"finish_reason":why,"message":{"content":r#"{"point_2d":[500,250]}"#}}],"timings":{"cache_n":15}}),
            );
        }
        Ok(())
    });
    let worker = thread::spawn(move || -> Result<()> {
        assert!(backend.health()?);
        for _ in 0..3 {
            handle(
                frontend
                    .recv_timeout(timeout)?
                    .ok_or("missing point request")?,
                &backend,
            );
        }
        Ok(())
    });
    for (payload, expected) in [(&b"{}"[..], 400), (&body, 200), (&body, 502)] {
        let mut r = agent
            .post(&url)
            .header("Content-Type", "application/json")
            .send(payload)?;
        assert_eq!(r.status(), expected);
        assert_eq!(r.headers()["Cache-Control"], "no-store");
        let value: Value = serde_json::from_slice(&r.body_mut().read_to_vec()?)?;
        if expected == 200 {
            assert_eq!(value["xy"], json!([16., 8.]));
            assert_eq!(value["requires_review"], true);
            assert_eq!(value["cache_n"], 15);
        } else {
            assert!(value["error"].is_string());
            assert!(value.get("xy").is_none());
        }
    }
    upstream.join().unwrap()?;
    worker.join().unwrap()?;
    Ok(())
}
