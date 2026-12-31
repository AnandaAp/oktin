use super::CommercialGateway;
use crate::helpers::{
    find_top_level_key, parse_u64_field, slice_balanced_object, top_level_string,
};
use oktin_ipc::escape_json;

fn valid_id(id: &str) -> bool {
    id.split('/').all(|part| !matches!(part, "" | "." | ".."))
        && !id.contains(['\\', '?', '#'])
        && !id.chars().any(|c| c.is_control() || c.is_whitespace())
}

// Interpret the entire suffix as a model ID. Never resolve it as a file path.
pub(super) fn decode_id(suffix: &str) -> Option<String> {
    let mut bytes = suffix.bytes();
    let mut decoded = Vec::with_capacity(suffix.len());
    while let Some(b) = bytes.next() {
        decoded.push(if b == b'%' {
            let hi = char::from(bytes.next()?).to_digit(16)?;
            let lo = char::from(bytes.next()?).to_digit(16)?;
            (hi * 16 + lo) as u8
        } else {
            b
        });
    }
    let id = String::from_utf8(decoded).ok()?;
    valid_id(&id).then_some(id)
}

impl CommercialGateway {
    /// Configure an explicit, one-hop public name for a daemon model.
    pub fn register_model_alias(&mut self, alias: &str, target: &str) -> Result<(), &'static str> {
        if !valid_id(alias) || !valid_id(target) || alias == target {
            return Err("expected two distinct model IDs");
        }
        if self.aliases.contains_key(alias)
            || self.aliases.contains_key(target)
            || self.aliases.values().any(|v| v == alias)
        {
            return Err("duplicate or chained model alias");
        }
        self.aliases.insert(alias.to_owned(), target.to_owned());
        Ok(())
    }

    pub(super) fn canonical<'a>(&'a self, id: &'a str) -> &'a str {
        self.aliases.get(id).map_or(id, String::as_str)
    }

    pub(super) fn ipc_model(&self, id: Option<&str>) -> Option<String> {
        id.map(|id| self.canonical(id).to_owned())
    }
}

pub(super) struct Entry<'a> {
    pub id: String,
    pub context: u64,
    json: &'a str,
}

// Preserve daemon metadata verbatim for canonical entries. Parse each record once,
// including quoted braces and nested fields, regardless of spacing in the IPC reply.
pub(super) fn entries(line: &str) -> Option<Vec<Entry<'_>>> {
    let mut rest = find_top_level_key(line, "models")?
        .strip_prefix('[')?
        .trim_start();
    let fallback = context(line).unwrap_or(2048);
    let mut models = Vec::new();
    if rest.starts_with(']') {
        return Some(models);
    }
    loop {
        let obj = slice_balanced_object(rest)?;
        models.push(Entry {
            id: top_level_string(obj, "id")?,
            context: context(obj).unwrap_or(fallback),
            json: obj,
        });
        rest = rest[obj.len()..].trim_start();
        if rest.starts_with(']') {
            return Some(models);
        }
        rest = rest.strip_prefix(',')?.trim_start();
    }
}

pub(super) fn context(obj: &str) -> Option<u64> {
    ["context_window", "max_model_len", "context_len"]
        .into_iter()
        .find_map(|k| parse_u64_field(obj, k))
}

fn descriptor(id: &str, entry: &Entry<'_>, now: u64) -> String {
    let (id, root, ctx) = (escape_json(id), escape_json(&entry.id), entry.context);
    format!(
        r#"{{"id":"{id}","object":"model","root":"{root}","created":{now},"owned_by":"oktin","context_len":{ctx},"context_window":{ctx},"max_model_len":{ctx}}}"#
    )
}

pub(super) fn response(
    gw: &CommercialGateway,
    models: &[Entry<'_>],
    requested: Option<&str>,
    now: u64,
) -> Option<String> {
    let lookup = |target: &str| models.iter().find(|entry| entry.id == target);
    if let Some(id) = requested {
        let root = gw.canonical(id);
        return Some(descriptor(id, lookup(root)?, now));
    }
    // A configured public name has the same precedence in discovery and execution.
    let mut data = models
        .iter()
        .filter(|entry| !gw.aliases.contains_key(&entry.id))
        .map(|entry| entry.json.to_owned())
        .collect::<Vec<_>>();
    for (alias, target) in &gw.aliases {
        if let Some(obj) = lookup(target) {
            data.push(descriptor(alias, obj, now));
        }
    }
    let data = data.join(",");
    Some(format!(
        r#"{{"object":"list","data":[{data}],"created":{now}}}"#
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn path_decoding_is_single_pass() {
        for raw in ["org/Model-v1.2", "org%2fModel-v1.2", "org%2FModel-v1.2"] {
            assert_eq!(decode_id(raw).as_deref(), Some("org/Model-v1.2"));
        }
        assert_eq!(decode_id("a%252Fb").as_deref(), Some("a%2Fb"));
        for raw in [
            "",
            "/",
            "a/",
            "a//b",
            "a/%2e%2e/b",
            "a/.",
            "a%5Cb",
            "a%20b",
            "x%23y",
            "a%3Fb",
            "%",
            "%ZZ",
            "%ff",
            "%00",
        ] {
            assert_eq!(decode_id(raw), None, "{raw}");
        }
    }

    #[test]
    fn aliases_are_direct_and_require_a_listed_target_for_discovery() {
        let mut gw = CommercialGateway::new("unused");
        gw.register_model_alias("public/chat", "org/model").unwrap();
        gw.register_model_alias("legacy", "org/model").unwrap();
        gw.register_model_alias("offline", "gone").unwrap();
        for (alias, target) in [
            ("legacy", "other"),
            ("org/model", "other"),
            ("other", "legacy"),
            ("a", "a"),
            ("", "b"),
            ("a", ".."),
        ] {
            assert!(gw.register_model_alias(alias, target).is_err());
        }
        let line = r#"{"models": [ {"id":"legacy","context_len":1}, {"id":"org/model","context_len":262144,"extra":"}]"} ]}"#;
        let models = entries(line).unwrap();
        let data = response(&gw, &models, None, 0).unwrap();
        assert_eq!(data.matches(r#""id":"legacy""#).count(), 1);
        assert!(data.contains(r#""extra":"}]""#));
        assert!(!data.contains("offline"));
        assert!(response(&gw, &models, Some("offline"), 0).is_none());
        let detail = response(&gw, &models, Some("public/chat"), 0).unwrap();
        assert!(detail.contains(r#""root":"org/model""#));
        assert!(detail.contains(r#""max_model_len":262144"#));
        assert_eq!(gw.ipc_model(Some("legacy")).as_deref(), Some("org/model"));
        assert_eq!(gw.ipc_model(None), None);
        assert_eq!(gw.canonical("other"), "other");
        assert!(entries(r#"{"models":[{"id":"a"}"#).is_none());
    }

    #[test]
    fn only_top_level_fields_select_the_model() {
        let line = r#"{"models":[{"metadata":{"id":"wrong"},"id":"team\u002fchat"}],"max_model_len":4096}"#;
        assert!(entries(r#"{"models":[]}"#).unwrap().is_empty());
        assert_eq!(entries(line).unwrap()[0].id, "team/chat");
        assert_eq!(
            crate::helpers::extract_model_context_window(line, "team/chat"),
            4096
        );
        assert!(entries(r#"{"models":[{"id":null,"metadata":{"id":"other"}}]}"#).is_none());
    }
}
