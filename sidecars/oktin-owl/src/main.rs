use base64::{Engine, engine::general_purpose::STANDARD};
use oktin_cuda::resident::{DeviceBuf, ResidentCudaEngine, SamplingConfig};
use oktin_loader::{ModelFormatLoader, SafeTensorsLoader, TensorDtype};
use oktin_owl::{Result, grid, patches, prompt};
use serde_json::{Value, json};
use std::{
    ffi::c_void,
    io::{Cursor, Read},
    path::Path,
    time::Instant,
};
use tiny_http::{Header, Request, Response, Server};
use tokenizers::Tokenizer;

const MODEL: &str = "gui-owl-1.5-8b";
const LIMIT: usize = 16 * 1024 * 1024;

unsafe extern "C" {
    fn owl_vision(
        weights: *const *mut c_void,
        pixels: *mut c_void,
        h: i32,
        w: i32,
        scratch: *mut c_void,
        out: *mut f32,
    ) -> i32;
}

struct Tower(Vec<DeviceBuf>);
impl Tower {
    fn load(loader: &SafeTensorsLoader) -> Result<Self> {
        let mut weights = Vec::new();
        let mut add = |name: &str, shape: &[usize]| -> Result<()> {
            let key = format!("model.visual.{name}");
            let e = loader
                .tensor_entries()
                .iter()
                .find(|e| e.name == key)
                .ok_or_else(|| format!("missing {key}"))?;
            if e.dtype != TensorDtype::BF16 || e.shape != shape {
                return Err(format!("invalid {key}: {:?} {:?}", e.shape, e.dtype).into());
            }
            weights.push(DeviceBuf::upload_bytes(loader.weights_slice(&key)?)?);
            Ok(())
        };
        add("patch_embed.proj.weight", &[1152, 3, 2, 16, 16])?;
        add("patch_embed.proj.bias", &[1152])?;
        add("pos_embed.weight", &[2304, 1152])?;
        let mut pair = |name: &str, out: usize, input: usize| -> Result<()> {
            let mut shape = vec![out];
            if input > 0 {
                shape.push(input)
            }
            add(&format!("{name}.weight"), &shape)?;
            add(&format!("{name}.bias"), &[out])
        };
        for layer in 0..27 {
            for (name, out, input) in [
                ("norm1", 1152, 0),
                ("attn.qkv", 3456, 1152),
                ("attn.proj", 1152, 1152),
                ("norm2", 1152, 0),
                ("mlp.linear_fc1", 4304, 1152),
                ("mlp.linear_fc2", 1152, 4304),
            ] {
                pair(&format!("blocks.{layer}.{name}"), out, input)?;
            }
        }
        for i in 0..4 {
            let name = if i == 0 {
                "merger".into()
            } else {
                format!("deepstack_merger_list.{}", i - 1)
            };
            pair(&format!("{name}.norm"), if i == 0 { 1152 } else { 4608 }, 0)?;
            pair(&format!("{name}.linear_fc1"), 4608, 4608)?;
            pair(&format!("{name}.linear_fc2"), 4096, 4608)?;
        }
        Ok(Self(weights))
    }
    fn encode(&self, bytes: &[u8]) -> Result<(DeviceBuf, usize, usize)> {
        let reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let (width, height) = reader.into_dimensions()?;
        let (h, w) = grid(width, height)?;
        let rgb = image::load_from_memory(bytes)?.into_rgb8();
        let rgb = image::imageops::resize(
            &rgb,
            (w * 32) as u32,
            (h * 32) as u32,
            image::imageops::FilterType::CatmullRom,
        );
        let px = DeviceBuf::upload_bytes(&patches(&rgb))?;
        let n = (4 * h * w).next_multiple_of(64);
        let work = DeviceBuf::alloc(2 * n * (2 * 1152 + 4304 + 3 * 16 * 80 + n + 80))?;
        let out = DeviceBuf::alloc(4 * 4 * h * w * 4096)?;
        let pointers: Vec<_> = self.0.iter().map(DeviceBuf::as_ptr).collect();
        // Each entry's dtype and shape were checked at upload. The scratch arena
        // covers x, normalized input, MLP, packed QKV, one score matrix and context.
        let rc = unsafe {
            owl_vision(
                pointers.as_ptr(),
                px.as_ptr(),
                h as i32,
                w as i32,
                work.as_ptr(),
                out.as_f32_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("vision CUDA error {rc}").into());
        }
        Ok((out, h, w))
    }
}
struct Owl {
    tok: Tokenizer,
    pieces: Vec<(u32, String)>,
    tower: Tower,
    decoder: ResidentCudaEngine,
    prefix: Option<Vec<u32>>,
    frame: Option<(Vec<u8>, DeviceBuf, usize, usize)>,
}
impl Owl {
    fn load(root: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(root.join("tokenizer.json"))?;
        let loader = SafeTensorsLoader::open_qwen3_vl(&root.join("model.safetensors.index.json"))?;
        let meta = loader.metadata();
        if meta.hidden_size != 4096
            || meta.layer_count != 36
            || meta.vocab_size != 151936
            || meta.head_dim != Some(128)
            || meta.num_attention_heads != 32
            || meta.num_key_value_heads != 8
            || tok.token_to_id("<|image_pad|>") != Some(151655)
        {
            return Err("expected Qwen3-VL-8B".into());
        }
        let revision = std::env::var("OKTIN_OWL_REVISION").ok();
        let cache = oktin_owl::cache_tag(revision.as_deref())?;
        let tower = Tower::load(&loader)?;
        let mut decoder = oktin_daemon::cuda_loader::load_resident_cuda_with_options(
            &loader,
            16384,
            true,
            None,
            oktin_protocol::KvMode::Bf16,
            cache.as_deref(),
        )?;
        decoder.set_sampling(SamplingConfig {
            repeat_penalty: 1.,
            ..Default::default()
        });
        // The Qwen byte-level vocabulary represents spaces as Ġ. Limit the
        // fallback search to tokens from the point grammar's alphabet.
        let mut pieces: Vec<_> = tok
            .get_vocab(false)
            .into_iter()
            .filter(|(s, _)| {
                s.chars()
                    .all(|c| "0123456789point_2dnull{}[],:\"ĠĊĉ ".contains(c))
            })
            .filter_map(|(_, id)| tok.decode(&[id], true).ok().map(|text| (id, text)))
            .collect();
        pieces.sort_unstable_by_key(|(id, _)| *id);
        Ok(Self {
            pieces,
            tok,
            tower,
            decoder,
            prefix: None,
            frame: None,
        })
    }
    fn prefill_image(
        &mut self,
        before: String,
        after: &str,
        raw: &str,
        limit: usize,
    ) -> Result<(u32, usize, usize, bool)> {
        let image = STANDARD.decode(raw)?;
        let cached = self.frame.as_ref().is_some_and(|(v, ..)| v == &image);
        if !cached {
            self.prefix = None;
            self.frame = None;
            let (features, h, w) = self.tower.encode(&image)?;
            self.frame = Some((image, features, h, w));
        }
        let (_, features, h, w) = self.frame.as_ref().unwrap();
        let mut ids = self.tok.encode(before, false)?.get_ids().to_vec();
        let first = ids.len();
        ids.extend(std::iter::repeat_n(151655, h * w));
        ids.extend_from_slice(self.tok.encode(after, false)?.get_ids());
        if ids.len() + limit > self.decoder.cfg.max_seq {
            return Err("context limit exceeded".into());
        }

        let reuse = self.prefix.take().is_some_and(|p| p == ids[..first]) && cached;
        let cache_n = if reuse { first + h * w } else { 0 };
        let next = self
            .decoder
            .prefill_qwen3_vl(&ids, first, *h, *w, features, reuse)?;
        self.prefix = Some(ids[..first].to_vec());

        Ok((next, ids.len(), cache_n, cached))
    }
    fn complete(&mut self, req: &Value) -> Result<Value> {
        let (before, after, raw) = prompt(req)?;
        let start = Instant::now();
        let limit = req["max_tokens"].as_u64().unwrap_or(512).clamp(1, 4096) as usize;

        let (answer, prompt_tokens, completion_tokens, cache_n, cached, end, ms) =
            if let Some(raw) = raw {
                let (next, count, cache_n, cached) =
                    self.prefill_image(before, &after, raw, limit)?;
                let (text, generated, end, ms) =
                    self.decode_image(req, &after, limit, next, count)?;
                (text, count, generated, cache_n, cached, end, ms)
            } else {
                self.prefix = None;
                self.decoder.clear_kv();
                let tokens = self.tok.encode(after, false)?;
                if tokens.len() + limit > self.decoder.cfg.max_seq {
                    return Err("context limit exceeded".into());
                }
                let mut decode = None;
                let mut answer = Vec::new();
                self.decoder
                    .generate_stream(tokens.get_ids(), limit, Some(151645), |id| {
                        decode.get_or_insert_with(Instant::now);
                        if id == 151643 {
                            return false;
                        }
                        answer.push(id);
                        true
                    })?;
                let end = if answer.len() == limit {
                    "length"
                } else {
                    "stop"
                };
                (
                    self.tok.decode(&answer, true)?,
                    tokens.len(),
                    answer.len(),
                    0,
                    false,
                    end,
                    decode.map_or(0., |t| t.elapsed().as_secs_f64() * 1000.),
                )
            };
        let prefill_ms = start.elapsed().as_secs_f64() * 1000. - ms;
        Ok(json!({
            "id":"chatcmpl-owl","object":"chat.completion","model":MODEL,
            "choices":[{"index":0,"message":{"role":"assistant","content":answer},"finish_reason":end}],
            "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,"total_tokens":prompt_tokens+completion_tokens},
            "timings":{"predicted_ms":ms,"prefill_ms":prefill_ms,"vision_cached":cached,"cache_n":cache_n}
        }))
    }
    fn decode_image(
        &mut self,
        req: &Value,
        after: &str,
        limit: usize,
        mut next: u32,
        count: usize,
    ) -> Result<(String, usize, &'static str, f64)> {
        let decode = Instant::now();
        let mut answer = Vec::new();
        let grammar = req["grammar"].as_str().or_else(|| {
            after
                .contains("Output only JSON {\"point_2d\"")
                .then_some("point_2d")
        });
        let mut checked = None;
        let point = grammar.is_some_and(|g| g.contains("point_2d"));
        while answer.len() < limit {
            if point {
                let prefix = self.tok.decode(&answer, true)?;
                let candidate = self.tok.decode(&[next], true)?;
                if candidate.is_empty()
                    || oktin_owl::point_status(&format!("{prefix}{candidate}"))
                        == oktin_owl::PointStatus::Invalid
                {
                    next = oktin_owl::best_point_token(
                        &prefix,
                        &self.pieces,
                        &self.decoder.last_logits()?,
                    )
                    .ok_or("no legal point continuation")?;
                }
            }
            if [151643, 151645].contains(&next) {
                break;
            }
            answer.push(next);
            if grammar.is_some() {
                let partial = self.tok.decode(&answer, true)?;
                if let Ok(s) = oktin_owl::checked_text(grammar, partial) {
                    checked = Some(s);
                    break;
                }
            }
            if answer.len() < limit {
                next = self.decoder.forward_token(next, count + answer.len() - 1)?;
            }
        }
        let end = if checked.is_none() && answer.len() == limit {
            "length"
        } else {
            "stop"
        };
        let text = match checked {
            Some(s) => s,
            None => oktin_owl::checked_text(grammar, self.tok.decode(&answer, true)?)?,
        };
        let ms = decode.elapsed().as_secs_f64() * 1000.;
        Ok((text, answer.len(), end, ms))
    }
    fn handle(&mut self, r: &mut Request) -> Result<Value> {
        match (r.method().as_str(), r.url()) {
            ("GET", "/health") => Ok(json!({"status":"ok","engine":"oktin-owl"})),
            ("GET", "/v1/models") => {
                Ok(json!({"object":"list","data":[{"id":MODEL,"object":"model"}]}))
            }
            ("POST", "/v1/chat/completions") => {
                let mut buf = Vec::new();
                r.as_reader().take(LIMIT as u64 + 1).read_to_end(&mut buf)?;
                if buf.len() > LIMIT {
                    return Err("request too large".into());
                }
                let req: Value = serde_json::from_slice(&buf)?;
                if req["stream"] == true {
                    return Err("streaming is unsupported".into());
                }
                self.complete(&req)
            }
            _ => Err("unknown endpoint".into()),
        }
    }
}
fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--health") {
        use std::io::Write;
        let mut socket = std::net::TcpStream::connect("127.0.0.1:8080")?;
        socket.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")?;
        let mut buf = String::new();
        socket.take(2048).read_to_string(&mut buf)?;
        return if buf.contains("200 OK") && buf.contains("oktin-owl") {
            Ok(())
        } else {
            Err("unhealthy".into())
        };
    }
    let mut owl = Owl::load(Path::new("/models"))?;
    let server = Server::http("0.0.0.0:8080")?;
    eprintln!("Oktin Qwen3-VL ready");
    for mut req in server.incoming_requests() {
        let (status, value) = match owl.handle(&mut req) {
            Ok(v) => (200, v),
            Err(e) => {
                eprintln!("request failed: {e}");
                (400, json!({"error":{"message":e.to_string()}}))
            }
        };
        let _ = req.respond(
            Response::from_string(value.to_string())
                .with_status_code(status)
                .with_header(Header::from_bytes("Content-Type", "application/json").unwrap()),
        );
    }
    Ok(())
}
