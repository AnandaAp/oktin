use super::*;
#[test]
fn merged_grid_is_bounded_and_matches_aspect() {
    let (h, w) = grid(1024, 768).unwrap();
    assert!((h * w).abs_diff(2048) < 80);
    assert!((w as f32 / h as f32 - 4. / 3.).abs() < 0.04);
    assert!(grid(0, 720).is_err());
    assert!(grid(65535, 65535).is_err());
}
#[test]
fn qwen_patch_order_and_temporal_duplication() {
    let img = image::RgbImage::from_fn(64, 32, |x, y| image::Rgb([x as u8, y as u8, 255]));
    let p = patches(&img);
    assert_eq!(p.len(), 8 * 1536);
    for (i, (x, y)) in [(0, 0), (16, 0), (0, 16), (16, 16), (32, 0)]
        .into_iter()
        .enumerate()
    {
        let row = &p[i * 1536..][..1536];
        assert_eq!(row[0], x as u8);
        assert_eq!(row[512], y as u8);
        assert_eq!(row[1024], 255);
        assert_eq!(row[..256], row[256..512]);
    }
}
#[test]
fn preserves_chat_order_and_validates_frames() {
    let body = serde_json::json!({"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
        {"type":"text","text":"Locate"}]}]});
    let (before, after, _) = prompt(&body).unwrap();
    assert_eq!(before, "<|im_start|>user\n<|vision_start|>");
    assert_eq!(
        after,
        "<|vision_end|>Locate<|im_end|>\n<|im_start|>assistant\n"
    );
    assert!(prompt(&serde_json::json!({"messages":[]})).is_err());
}
#[test]
fn jpeg_after_text_and_system() {
    let frame =
        serde_json::json!({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,abc"}});
    let mut req = serde_json::json!({"messages":[{"role":"system","content":"rules"},{"role":"user","content":[{"type":"text","text":"read"},frame]}]});
    let (before, after, image) = prompt(&req).unwrap();
    assert_eq!(image, Some("abc"));
    assert_eq!(
        before,
        "<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\nread<|vision_start|>"
    );
    assert_eq!(after, "<|vision_end|><|im_end|>\n<|im_start|>assistant\n");
    req["messages"][1]["content"][0] = frame;
    assert!(prompt(&req).is_err());
}
#[test]
fn invalid_inputs() {
    for msg in [
        serde_json::json!({}),
        serde_json::json!({"role":"bad","content":"x"}),
        serde_json::json!({"role":"user","content":1}),
        serde_json::json!({"role":"user","content":[{"type":"text"}]}),
        serde_json::json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com"}}]}),
    ] {
        assert!(prompt(&serde_json::json!({"messages":[msg]})).is_err());
    }
    assert!(grid(16, 512).is_ok());
    assert!(grid(16, 513).is_err());
    assert!(grid(15, 100).is_err());
    assert!(grid(4096, 4096).is_ok());
    assert!(grid(4096, 4097).is_err());
    assert_eq!(grid(768, 1024).unwrap(), (52, 39));
}
#[test]
fn owl_point_output_contract() {
    let grammar = r#"root ::= ws "{" ws "\"point_2d\"""#;
    assert_eq!(
        checked_text(Some(grammar), "{\"point_2d\": [3,1000]}".into()).unwrap(),
        "{\"point_2d\":[3,1000]}"
    );
    for text in [
        "{}",
        "{\"point_2d\":[-1,2]}",
        "{\"point_2d\":[0,1001]}",
        "{\"point_2d\":[0]}",
        "{\"point_2d\":[0,1],\"extra\":2}",
    ] {
        assert!(checked_text(Some(grammar), text.into()).is_err());
    }
    let yes = r#"root ::= "yes" | "no""#;
    assert_eq!(checked_text(Some(yes), "Yes.".into()).unwrap(), "yes");
    assert!(checked_text(Some(yes), "not sure".into()).is_err());
    assert_eq!(checked_text(None, "hi".into()).unwrap(), "hi");
}
#[test]
fn stops_at_the_first_complete_point() {
    for s in [
        "[264,62]",
        r#"{"point_2d":[264,62]}"#,
        "{\"point_2d\":[264,62]}\n\nReasoning:",
    ] {
        assert_eq!(
            checked_text(Some("point_2d"), s.into()).unwrap(),
            r#"{"point_2d":[264,62]}"#
        );
    }
    assert!(checked_text(Some("point_2d"), "[3,4".into()).is_err());
    assert!(checked_text(Some("point_2d"), "try [2,3]".into()).is_err());
    assert!(checked_text(Some("point_2d"), "[3,4,5]".into()).is_err());
}
#[test]
fn text_only_health_probe_preserves_chat_template() {
    let body = serde_json::json!({"messages":[{"role":"user","content":"Reply only OK"}]});
    let (pre, body, frame) = prompt(&body).unwrap();
    assert!(pre.is_empty());
    assert!(frame.is_none());
    assert_eq!(
        body,
        "<|im_start|>user\nReply only OK<|im_end|>\n<|im_start|>assistant\n"
    );
}
#[test]
fn weight_cache_requires_a_pinned_revision() {
    assert_eq!(cache_tag(None).unwrap(), None);
    assert!(cache_tag(Some("main")).is_err());
    assert!(cache_tag(Some("abcd")).is_err());
    assert!(cache_tag(Some(&"z".repeat(40))).is_err());
    let rev = "06d5faecff74840bab2be2425e9c42667a5d04fc";
    assert_eq!(
        cache_tag(Some(rev)).unwrap().unwrap(),
        format!("qwen3-vl:q4-v1:{rev}")
    );
}
