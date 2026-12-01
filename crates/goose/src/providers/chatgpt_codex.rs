use crate::config::paths::Paths;
use crate::conversation::message::{Message, MessageContent};
use crate::providers::api_client::{AuthProvider, RequestBuilderDecorator};
use crate::providers::base::{
    ConfigKey, MessageStream, Provider, ProviderDef, ProviderMetadata,
    DEFAULT_CONNECT_TIMEOUT_SECS, DEFAULT_PROVIDER_TIMEOUT_SECS,
};
use crate::providers::codex_trace::{offers_tools, record_response_end, ResponseEnd};
use crate::providers::openai_compatible::handle_status;
use crate::providers::private_file::write_private_file;
use crate::providers::retry::ProviderRetry;
use anyhow::{anyhow, Result};
use async_stream::try_stream;
use async_trait::async_trait;
use axum::{extract::Query, response::Html, routing::get, Router};
use base64::Engine;
use chrono::{DateTime, Utc};
use futures::future::BoxFuture;
use futures::{StreamExt, TryStreamExt};
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::formats::openai_responses::{
    is_encrypted_reasoning_error, reasoning_input_item, replay_for,
    responses_api_to_streaming_message, stamp_replay_model, strip_reasoning_items,
};
use oi_kit_providers::model::ModelConfig;
use oi_kit_providers::request_log::{start_log, LoggerHandleExt};
use oi_kit_providers::usage::{parse_chatgpt_usage, AccountUsage};
use rmcp::model::{ContentBlock, Role, Tool};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::Digest;
use std::collections::HashMap;
use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};
use tokio::pin;
use tokio::sync::{oneshot, Mutex as TokioMutex};
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::io::StreamReader;

const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const ISSUER: &str = "https://auth.openai.com";
pub const CODEX_API_ENDPOINT: &str = "https://chatgpt.com/backend-api/codex";
const CODEX_MODELS_ENDPOINT: &str = "https://chatgpt.com/backend-api/codex/models";
// openai/codex `backend-client`: `PathStyle::ChatGptApi` => `{base_url}/wham/usage`.
pub(crate) const CHATGPT_USAGE_ENDPOINT: &str = "https://chatgpt.com/backend-api/wham/usage";
const OAUTH_SCOPES: &[&str] = &["openid", "profile", "email", "offline_access"];
// Canonical localhost callback port for Codex OAuth (default localhost:1455 per OpenAI docs).
// https://developers.openai.com/codex/auth/
const OAUTH_PORT: u16 = 1455;
// Allow time for users to complete the browser-based OAuth flow.
const OAUTH_TIMEOUT_SECS: u64 = 300;
const HTML_AUTO_CLOSE_TIMEOUT_MS: u64 = 2000;

const CHATGPT_CODEX_PROVIDER_NAME: &str = "chatgpt_codex";
pub const CHATGPT_CODEX_DEFAULT_MODEL: &str = "gpt-5.6-sol";

const CHATGPT_CODEX_DOC_URL: &str = "https://openai.com/chatgpt";

/// Reasoning levels per model slug, as the Codex catalog reports them
/// (`supported_reasoning_levels`). Filled by every catalog fetch.
static REASONING_LEVELS: LazyLock<std::sync::Mutex<HashMap<String, Vec<String>>>> =
    LazyLock::new(Default::default);

fn reasoning_levels_for_model(model_name: &str) -> Option<Vec<String>> {
    REASONING_LEVELS.lock().ok()?.get(model_name).cloned()
}

fn catalog_levels_unknown() -> bool {
    REASONING_LEVELS
        .lock()
        .map_or(true, |levels| levels.is_empty())
}

/// The effort menu for `model_name` (N774, N785): the catalog's levels; a
/// model the loaded catalog does not list is sent no `reasoning`, so it offers
/// none. `None` only while no catalog could be loaded (not signed in).
fn menu_reasoning_levels(model_name: &str) -> Option<Vec<String>> {
    if catalog_levels_unknown() {
        return None;
    }
    Some(reasoning_levels_for_model(model_name).unwrap_or_default())
}

fn remember_reasoning_levels(models: &[CodexCatalogEntry]) {
    if let Ok(mut levels) = REASONING_LEVELS.lock() {
        for model in models {
            levels.insert(
                model.slug.clone(),
                model
                    .supported_reasoning_levels
                    .iter()
                    .map(|level| level.effort().to_string())
                    .collect(),
            );
        }
    }
}

/// The Codex catalog endpoint requires a semver `client_version` and withholds
/// entries whose minimum client version the caller does not satisfy. goose
/// reports its own version, which is ahead of the Codex CLI release line, so the
/// account's whole catalog is listed rather than a snapshot of it.
fn codex_client_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CodexCatalogEntry {
    slug: String,
    #[serde(default)]
    visibility: Option<String>,
    /// An entry that omits this flag never asserted API support, so it is
    /// treated as unsupported instead of being advertised and failing later at
    /// request time.
    #[serde(default)]
    supported_in_api: bool,
    #[serde(default)]
    priority: Option<i64>,
    #[serde(default)]
    supported_reasoning_levels: Vec<CodexReasoningLevel>,
}

/// The catalog lists each level either as a bare name or as an object that
/// carries the name in `effort` next to a description.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum CodexReasoningLevel {
    Name(String),
    Preset { effort: String },
}

impl CodexReasoningLevel {
    fn effort(&self) -> &str {
        match self {
            Self::Name(effort) | Self::Preset { effort } => effort,
        }
    }
}

/// `models` is required. A successful response that omits it - an error
/// envelope or a schema change - must fail to deserialize so the refresh job
/// keeps the last good inventory rather than storing an empty one.
#[derive(Debug, Deserialize)]
struct CodexCatalog {
    models: Vec<CodexCatalogEntry>,
}

/// Entries marked `hide` are Codex-internal (legacy or review-only models) and
/// are not offered to users, so they are left out of the selectable list.
fn selectable_models(catalog: CodexCatalog) -> Vec<CodexCatalogEntry> {
    let mut entries: Vec<CodexCatalogEntry> = catalog
        .models
        .into_iter()
        .filter(|model| model.visibility.as_deref() != Some("hide"))
        .filter(|model| model.supported_in_api)
        .collect();
    entries.sort_by_key(|model| (model.priority.unwrap_or(i64::MAX), model.slug.clone()));
    entries
}

#[cfg(test)]
fn selectable_model_names(catalog: CodexCatalog) -> Vec<String> {
    selectable_models(catalog)
        .into_iter()
        .map(|model| model.slug)
        .collect()
}

#[derive(Debug)]
struct ChatGptCodexAuthState {
    oauth_mutex: TokioMutex<()>,
}

impl ChatGptCodexAuthState {
    fn new() -> Self {
        Self {
            oauth_mutex: TokioMutex::new(()),
        }
    }

    fn instance() -> Arc<Self> {
        Arc::clone(&CHATGPT_CODEX_AUTH_STATE)
    }
}

static CHATGPT_CODEX_AUTH_STATE: LazyLock<Arc<ChatGptCodexAuthState>> =
    LazyLock::new(|| Arc::new(ChatGptCodexAuthState::new()));

const SUPPORTED_IMAGE_TYPES: &[&str] = &["image/png", "image/jpeg", "image/gif", "image/webp"];
const MAX_IMAGE_URL_LEN: usize = 20 * 1024 * 1024;
const MAX_IMAGE_DIMENSION: u32 = 16_384;
const MAX_DECODED_IMAGE_BYTES: u64 = 128 * 1024 * 1024;

fn image_placeholder(mime_type: &str) -> Value {
    json!({ "type": "input_text", "text": format!("[Image: {mime_type}]") })
}

fn oversized_image_placeholder(len: usize) -> Value {
    json!({
        "type": "input_text",
        "text": format!("image data URL is too large: {len} bytes exceeds {MAX_IMAGE_URL_LEN} byte limit")
    })
}

fn image_decode_limits() -> image::io::Limits {
    let mut limits = image::io::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_DECODED_IMAGE_BYTES);
    limits
}

fn webp_frame_dimensions(chunk: &[u8], payload: &[u8]) -> Option<(u32, u32)> {
    match chunk {
        b"VP8 " => {
            if payload.get(3..6)? != [0x9d, 0x01, 0x2a] {
                return None;
            }
            let width = u16::from_le_bytes(payload.get(6..8)?.try_into().ok()?) & 0x3fff;
            let height = u16::from_le_bytes(payload.get(8..10)?.try_into().ok()?) & 0x3fff;
            Some((width.into(), height.into()))
        }
        b"VP8L" => {
            if payload.first()? != &0x2f {
                return None;
            }
            let bits = u32::from_le_bytes(payload.get(1..5)?.try_into().ok()?);
            let width = (bits & 0x3fff) + 1;
            let height = ((bits >> 14) & 0x3fff) + 1;
            Some((width, height))
        }
        _ => None,
    }
}

fn webp_chunk(bytes: &[u8], offset: usize) -> Option<(&[u8], &[u8], usize)> {
    let header_end = offset.checked_add(8)?;
    let chunk = bytes.get(offset..offset.checked_add(4)?)?;
    let chunk_len = u32::from_le_bytes(
        bytes
            .get(offset.checked_add(4)?..header_end)?
            .try_into()
            .ok()?,
    ) as usize;
    let payload_end = header_end.checked_add(chunk_len)?;
    let payload = bytes.get(header_end..payload_end)?;
    let next_offset = payload_end.checked_add(chunk_len % 2)?;
    bytes.get(..next_offset)?;
    Some((chunk, payload, next_offset))
}

fn webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WEBP" {
        return None;
    }
    let riff_len = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    if 8usize.checked_add(riff_len)? != bytes.len() {
        return None;
    }
    let (chunk, payload, mut offset) = webp_chunk(bytes, 12)?;
    if let Some(dimensions) = webp_frame_dimensions(chunk, payload) {
        return Some(dimensions);
    }
    if chunk != b"VP8X" {
        return None;
    }

    let flags = *payload.first()?;
    if flags & 0b1100_0011 != 0 || flags & 0b0000_0010 != 0 || payload.get(1..4)? != [0, 0, 0] {
        return None;
    }
    let width_bytes = payload.get(4..7)?;
    let height_bytes = payload.get(7..10)?;
    let dimensions = (
        u32::from_le_bytes([width_bytes[0], width_bytes[1], width_bytes[2], 0]) + 1,
        u32::from_le_bytes([height_bytes[0], height_bytes[1], height_bytes[2], 0]) + 1,
    );

    let mut frame_dimensions = None;
    while offset < bytes.len() {
        let (chunk, payload, next_offset) = webp_chunk(bytes, offset)?;
        if chunk == b"ANIM" || chunk == b"ANMF" {
            return None;
        }
        if let Some(found) = webp_frame_dimensions(chunk, payload) {
            if frame_dimensions.replace(found).is_some() {
                return None;
            }
        }
        offset = next_offset;
    }

    (frame_dimensions == Some(dimensions)).then_some(dimensions)
}

fn webp_is_safe_to_decode(bytes: &[u8]) -> bool {
    let Some((width, height)) = webp_dimensions(bytes) else {
        return false;
    };
    width > 0
        && height > 0
        && width <= MAX_IMAGE_DIMENSION
        && height <= MAX_IMAGE_DIMENSION
        && u64::from(width) * u64::from(height) * 4 <= MAX_DECODED_IMAGE_BYTES
}

fn image_mime_type(bytes: &[u8], declared_mime: &str) -> Option<&'static str> {
    let format = image::guess_format(bytes).ok()?;
    let detected_mime = match format {
        image::ImageFormat::Png => "image/png",
        image::ImageFormat::Jpeg => "image/jpeg",
        image::ImageFormat::Gif => "image/gif",
        image::ImageFormat::WebP => "image/webp",
        _ => return None,
    };
    if !detected_mime.eq_ignore_ascii_case(declared_mime) {
        return None;
    }

    if format == image::ImageFormat::Gif {
        use image::{AnimationDecoder, ImageDecoder};

        let mut decoder = image::codecs::gif::GifDecoder::new(io::Cursor::new(bytes)).ok()?;
        decoder.set_limits(image_decode_limits()).ok()?;
        let mut frames = decoder.into_frames();
        frames.next()?.ok()?;
        if frames.next().is_some() {
            return None;
        }
    } else {
        if format == image::ImageFormat::WebP && !webp_is_safe_to_decode(bytes) {
            return None;
        }
        let mut reader = image::io::Reader::with_format(io::Cursor::new(bytes), format);
        reader.limits(image_decode_limits());
        reader.decode().ok()?;
    }

    Some(detected_mime)
}

fn tool_result_image(data: &str, mime_type: &str) -> Value {
    let (declared_mime, payload) = if data
        .get(.."data:".len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
    {
        let Some(rest) = data.get("data:".len()..) else {
            return image_placeholder(mime_type);
        };
        let Some((metadata, payload)) = rest.split_once(',') else {
            return image_placeholder(mime_type);
        };
        let mut metadata = metadata.split(';');
        let declared_mime = metadata.next().unwrap_or_default();
        if !metadata.any(|parameter| parameter.eq_ignore_ascii_case("base64")) {
            return image_placeholder(declared_mime);
        }
        (declared_mime, payload)
    } else {
        (mime_type, data)
    };
    if !SUPPORTED_IMAGE_TYPES.contains(&declared_mime.to_ascii_lowercase().as_str()) {
        return image_placeholder(declared_mime);
    }

    let image_url_len = "data:".len() + declared_mime.len() + ";base64,".len() + payload.len();
    if image_url_len > MAX_IMAGE_URL_LEN {
        return oversized_image_placeholder(image_url_len);
    }
    let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(payload) else {
        return image_placeholder(declared_mime);
    };
    let Some(mime_type) = image_mime_type(&bytes, declared_mime) else {
        return image_placeholder(declared_mime);
    };
    let image_url = format!("data:{mime_type};base64,{payload}");
    json!({ "type": "input_image", "image_url": image_url })
}

fn build_input_items(messages: &[Message], model_name: &str) -> Result<Vec<Value>> {
    let mut items = Vec::new();

    for message in messages {
        let role = match message.role {
            Role::User => Some("user"),
            Role::Assistant => Some("assistant"),
        };
        let mut content_items: Vec<Value> = Vec::new();

        let flush_text = |items: &mut Vec<Value>,
                          role: Option<&str>,
                          content: &mut Vec<Value>,
                          phase: Option<&Value>| {
            if let Some(role) = role {
                if !content.is_empty() {
                    let mut item = json!({ "role": role, "content": std::mem::take(content) });
                    if let Some(phase) = phase {
                        item["phase"] = phase.clone();
                    }
                    items.push(item);
                }
            } else {
                content.clear();
            }
        };

        for content in &message.content {
            match content {
                MessageContent::Text(text) => {
                    if !text.text.is_empty() {
                        let content_type = if message.role == Role::Assistant {
                            "output_text"
                        } else {
                            "input_text"
                        };
                        content_items.push(json!({ "type": content_type, "text": text.text }));
                    }
                }
                MessageContent::Image(img) => {
                    content_items.push(json!({
                        "type": "input_image",
                        "image_url": format!("data:{};base64,{}", img.mime_type, img.data),
                    }));
                }
                MessageContent::Thinking(thinking) if message.role == Role::Assistant => {
                    items.extend(reasoning_input_item(message, thinking, model_name));
                }
                MessageContent::ToolRequest(request) => {
                    let phase =
                        replay_for(request, model_name).and_then(|replay| replay.get("phase"));
                    flush_text(&mut items, role, &mut content_items, phase);
                    if let Ok(tool_call) = &request.tool_call {
                        let arguments_str = match tool_call.arguments.as_ref() {
                            Some(args) => serde_json::to_string(args)?,
                            None => "{}".to_string(),
                        };
                        items.push(json!({
                            "type": "function_call",
                            "call_id": request.id,
                            "name": tool_call.name,
                            "arguments": arguments_str
                        }));
                    }
                }
                MessageContent::ToolResponse(response) => {
                    flush_text(&mut items, role, &mut content_items, None);
                    match &response.tool_result {
                        Ok(contents) => {
                            let output: Vec<Value> = contents
                                .content
                                .iter()
                                .filter_map(|c| match c {
                                    ContentBlock::Text(t) => {
                                        Some(json!({ "type": "input_text", "text": t.text }))
                                    }
                                    ContentBlock::Image(img) => {
                                        Some(tool_result_image(&img.data, &img.mime_type))
                                    }
                                    _ => None,
                                })
                                .collect();
                            if !output.is_empty() {
                                items.push(json!({
                                    "type": "function_call_output",
                                    "call_id": response.id,
                                    "output": output
                                }));
                            }
                        }
                        Err(error_data) => {
                            items.push(json!({
                                "type": "function_call_output",
                                "call_id": response.id,
                                "output": format!("Error: {}", error_data.message)
                            }));
                        }
                    }
                }
                _ => {}
            }
        }

        flush_text(&mut items, role, &mut content_items, None);
    }

    Ok(items)
}

fn get_reasoning_effort(model_name: &str, valid_levels: &[String]) -> String {
    let config = crate::config::Config::global();
    let effort = config
        .get_chatgpt_codex_reasoning_effort()
        .map(String::from)
        .unwrap_or_else(|_| "medium".to_string());

    if valid_levels.contains(&effort) {
        effort
    } else {
        tracing::warn!(
            "Invalid CHATGPT_CODEX_REASONING_EFFORT '{}' for model '{}', using 'medium'",
            effort,
            model_name
        );
        "medium".to_string()
    }
}

fn reasoning_effort_for_config(
    model_config: &ModelConfig,
    valid_levels: &[String],
) -> Option<String> {
    // The menu offers exactly the catalog's levels (N774); a stray value gets
    // the closest one, by the same order every provider uses.
    model_config
        .thinking_effort()
        .map(|effort| {
            oi_kit_providers::formats::openai::nearest_reasoning_effort(
                Some(valid_levels),
                &model_config.model_name,
                effort,
            )
        })
        .unwrap_or_else(|| Some(get_reasoning_effort(&model_config.model_name, valid_levels)))
}

fn uses_developer_prompt(model_name: &str) -> bool {
    let Some(version) = model_name.strip_prefix("gpt-") else {
        return false;
    };
    let version = version.split('-').next().unwrap_or_default();
    let (major, minor) = version.split_once('.').unwrap_or((version, "0"));
    matches!(
        (major.parse::<u32>(), minor.parse::<u32>()),
        (Ok(major), Ok(minor)) if (major, minor) >= (6, 2)
    )
}

fn create_codex_request(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
    reasoning_levels: Option<&[String]>,
) -> Result<Value> {
    let mut input_items = build_input_items(messages, &model_config.model_name)?;
    let developer_prompt = uses_developer_prompt(&model_config.model_name);
    if developer_prompt && !system.is_empty() {
        input_items.insert(
            0,
            json!({
                "role": "developer",
                "content": [{ "type": "input_text", "text": system }],
            }),
        );
    }
    let reasoning_effort =
        reasoning_levels.and_then(|levels| reasoning_effort_for_config(model_config, levels));

    let mut payload = json!({
        "model": model_config.model_name,
        "input": input_items,
        "store": false,
        "include": ["reasoning.encrypted_content"],
    });

    let payload_obj = payload
        .as_object_mut()
        .ok_or_else(|| anyhow!("Codex payload must be a JSON object"))?;

    if !developer_prompt {
        payload_obj.insert("instructions".to_string(), json!(system));
    }

    if !tools.is_empty() {
        let tools_spec: Vec<Value> = tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                })
            })
            .collect();

        payload_obj.insert("tools".to_string(), json!(tools_spec));
        payload_obj.insert("tool_choice".to_string(), json!("auto"));
        payload_obj.insert("parallel_tool_calls".to_string(), json!(true));
    }

    if let Some(reasoning_effort) = reasoning_effort {
        payload_obj.insert(
            "reasoning".to_string(),
            json!({ "effort": reasoning_effort }),
        );
    }

    Ok(payload)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TokenData {
    access_token: String,
    refresh_token: String,
    id_token: Option<String>,
    expires_at: DateTime<Utc>,
    account_id: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct TokenCache {
    cache_path: PathBuf,
}

fn get_cache_path() -> PathBuf {
    Paths::in_config_dir("chatgpt_codex/tokens.json")
}

impl TokenCache {
    pub(crate) fn new() -> Self {
        let cache_path = get_cache_path();
        if let Some(parent) = cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        Self { cache_path }
    }

    fn load(&self) -> Option<TokenData> {
        if let Ok(contents) = std::fs::read_to_string(&self.cache_path) {
            serde_json::from_str(&contents).ok()
        } else {
            None
        }
    }
    pub(crate) fn has_token(&self) -> bool {
        self.load().is_some()
    }

    fn save(&self, token_data: &TokenData) -> Result<()> {
        let contents = serde_json::to_string(token_data)?;
        write_private_file(&self.cache_path, &contents)?;
        Ok(())
    }

    fn clear(&self) {
        let _ = std::fs::remove_file(&self.cache_path);
    }
}

#[derive(Debug, Deserialize)]
struct JwtClaims {
    chatgpt_account_id: Option<String>,
    #[serde(rename = "https://api.openai.com/auth")]
    auth_claims: Option<AuthClaims>,
    organizations: Option<Vec<OrgInfo>>,
}

#[derive(Debug, Deserialize)]
struct AuthClaims {
    chatgpt_account_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OrgInfo {
    id: String,
}

fn parse_jwt_claims(token: &str) -> Option<JwtClaims> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(parts[1])
        .ok()?;
    serde_json::from_slice(&payload).ok()
}

fn account_id_from_claims(claims: &JwtClaims) -> Option<String> {
    if let Some(id) = claims.chatgpt_account_id.as_ref() {
        return Some(id.clone());
    }
    if let Some(auth) = claims.auth_claims.as_ref() {
        if let Some(id) = auth.chatgpt_account_id.as_ref() {
            return Some(id.clone());
        }
    }
    if let Some(orgs) = claims.organizations.as_ref() {
        if let Some(org) = orgs.first() {
            return Some(org.id.clone());
        }
    }
    None
}

fn extract_account_id(token_data: &TokenData) -> Option<String> {
    if let Some(id_token) = token_data.id_token.as_deref() {
        if let Some(claims) = parse_jwt_claims(id_token) {
            if let Some(account_id) = account_id_from_claims(&claims) {
                return Some(account_id);
            }
        }
    }

    parse_jwt_claims(&token_data.access_token).and_then(|claims| account_id_from_claims(&claims))
}

struct PkceChallenge {
    verifier: String,
    challenge: String,
}

fn generate_pkce() -> PkceChallenge {
    let verifier = nanoid::nanoid!(43);
    let digest = sha2::Sha256::digest(verifier.as_bytes());
    let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest);
    PkceChallenge {
        verifier,
        challenge,
    }
}

fn generate_state() -> String {
    nanoid::nanoid!(32)
}

fn build_authorize_url(redirect_uri: &str, pkce: &PkceChallenge, state: &str) -> Result<String> {
    let scopes = OAUTH_SCOPES.join(" ");
    let params = [
        ("response_type", "code"),
        ("client_id", CLIENT_ID),
        ("redirect_uri", redirect_uri),
        ("scope", &scopes),
        ("code_challenge", &pkce.challenge),
        ("code_challenge_method", "S256"),
        ("id_token_add_organizations", "true"),
        ("codex_cli_simplified_flow", "true"),
        ("state", state),
        ("originator", "goose"),
    ];
    let query = serde_urlencoded::to_string(params)?;
    Ok(format!("{}/oauth/authorize?{}", ISSUER, query))
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: String,
    id_token: Option<String>,
    expires_in: Option<i64>,
}

async fn exchange_code_for_tokens_with_issuer(
    issuer: &str,
    code: &str,
    redirect_uri: &str,
    pkce: &PkceChallenge,
) -> Result<TokenResponse> {
    let client = reqwest::Client::new();
    let params = [
        ("grant_type", "authorization_code"),
        ("code", code),
        ("redirect_uri", redirect_uri),
        ("client_id", CLIENT_ID),
        ("code_verifier", &pkce.verifier),
    ];

    let resp = client
        .post(format!("{}/oauth/token", issuer))
        .header("Content-Type", "application/x-www-form-urlencoded")
        .form(&params)
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Token exchange failed ({}): {}", status, text));
    }

    Ok(resp.json().await?)
}

async fn refresh_access_token_with_issuer(
    issuer: &str,
    refresh_token: &str,
) -> Result<TokenResponse> {
    let client = reqwest::Client::new();
    let params = [
        ("grant_type", "refresh_token"),
        ("refresh_token", refresh_token),
        ("client_id", CLIENT_ID),
    ];

    let resp = client
        .post(format!("{}/oauth/token", issuer))
        .header("Content-Type", "application/x-www-form-urlencoded")
        .form(&params)
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Token refresh failed ({}): {}", status, text));
    }

    Ok(resp.json().await?)
}

const HTML_SUCCESS_TEMPLATE: &str = r#"<!doctype html>
<html>
  <head>
    <title>goose - ChatGPT Authorization Successful</title>
    <style>
      body {
        font-family: system-ui, -apple-system, sans-serif;
        display: flex;
        justify-content: center;
        align-items: center;
        height: 100vh;
        margin: 0;
        background: #131010;
        color: #f1ecec;
      }
      .container { text-align: center; padding: 2rem; }
      h1 { color: #f1ecec; margin-bottom: 1rem; }
      p { color: #b7b1b1; }
    </style>
  </head>
  <body>
    <div class="container">
      <h1>Authorization Successful</h1>
      <p>You can close this window and return to goose.</p>
    </div>
    <script>const AUTO_CLOSE_TIMEOUT_MS = __AUTO_CLOSE_TIMEOUT_MS__; setTimeout(() => window.close(), AUTO_CLOSE_TIMEOUT_MS)</script>
  </body>
</html>"#;

fn html_success() -> String {
    HTML_SUCCESS_TEMPLATE.replace(
        "__AUTO_CLOSE_TIMEOUT_MS__",
        &HTML_AUTO_CLOSE_TIMEOUT_MS.to_string(),
    )
}

fn html_error(error: &str) -> String {
    let safe_error = v_htmlescape::escape_fmt(error);
    format!(
        r#"<!doctype html>
<html>
  <head>
    <title>goose - ChatGPT Authorization Failed</title>
    <style>
      body {{
        font-family: system-ui, -apple-system, sans-serif;
        display: flex;
        justify-content: center;
        align-items: center;
        height: 100vh;
        margin: 0;
        background: #131010;
        color: #f1ecec;
      }}
      .container {{ text-align: center; padding: 2rem; }}
      h1 {{ color: #fc533a; margin-bottom: 1rem; }}
      p {{ color: #b7b1b1; }}
      .error {{
        color: #ff917b;
        font-family: monospace;
        margin-top: 1rem;
        padding: 1rem;
        background: #3c140d;
        border-radius: 0.5rem;
      }}
    </style>
  </head>
  <body>
    <div class="container">
      <h1>Authorization Failed</h1>
      <p>An error occurred during authorization.</p>
      <div class="error">{}</div>
    </div>
  </body>
</html>"#,
        safe_error
    )
}

#[derive(Deserialize)]
struct CallbackParams {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
    error_description: Option<String>,
}

fn oauth_callback_router(
    expected_state: String,
    tx: Arc<TokioMutex<Option<oneshot::Sender<Result<String>>>>>,
) -> Router {
    Router::new().route(
        "/auth/callback",
        get(move |Query(params): Query<CallbackParams>| {
            let tx = tx.clone();
            let expected = expected_state.clone();
            async move {
                if let Some(error) = params.error {
                    let msg = params.error_description.unwrap_or(error);
                    if let Some(sender) = tx.lock().await.take() {
                        let _ = sender.send(Err(anyhow!("{}", msg)));
                    }
                    return Html(html_error(&msg));
                }

                let code = match params.code {
                    Some(c) => c,
                    None => {
                        let msg = "Missing authorization code";
                        if let Some(sender) = tx.lock().await.take() {
                            let _ = sender.send(Err(anyhow!("{}", msg)));
                        }
                        return Html(html_error(msg));
                    }
                };

                if params.state.as_deref() != Some(&expected) {
                    let msg = "Invalid state - potential CSRF attack";
                    if let Some(sender) = tx.lock().await.take() {
                        let _ = sender.send(Err(anyhow!("{}", msg)));
                    }
                    return Html(html_error(msg));
                }

                if let Some(sender) = tx.lock().await.take() {
                    let _ = sender.send(Ok(code));
                }
                Html(html_success())
            }
        }),
    )
}

async fn spawn_oauth_server(app: Router) -> Result<tokio::task::JoinHandle<()>> {
    let addr = SocketAddr::from(([127, 0, 0, 1], OAUTH_PORT));
    let listener = tokio::net::TcpListener::bind(addr).await.map_err(|e| {
        if e.kind() == io::ErrorKind::AddrInUse {
            anyhow!(
                "OAuth callback server failed to bind to {}: port {} is already in use. \
                 Please stop the process using this port and try again.",
                addr,
                OAUTH_PORT
            )
        } else {
            anyhow!("OAuth callback server failed to bind to {}: {}", addr, e)
        }
    })?;
    Ok(tokio::spawn(async move {
        let server = axum::serve(listener, app);
        let _ = server.await;
    }))
}

struct ServerHandleGuard(Option<tokio::task::JoinHandle<()>>);

impl ServerHandleGuard {
    fn new(handle: tokio::task::JoinHandle<()>) -> Self {
        Self(Some(handle))
    }

    fn abort(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

impl Drop for ServerHandleGuard {
    fn drop(&mut self) {
        self.abort();
    }
}

async fn wait_for_oauth_code(rx: oneshot::Receiver<Result<String>>) -> Result<String> {
    let code_result =
        tokio::time::timeout(std::time::Duration::from_secs(OAUTH_TIMEOUT_SECS), rx).await;
    code_result
        .map_err(|_| anyhow!("OAuth flow timed out"))??
        .map_err(|e| anyhow!("OAuth callback error: {}", e))
}

#[derive(Debug, Deserialize)]
struct DeviceUserCode {
    device_auth_id: String,
    #[serde(alias = "usercode")]
    user_code: String,
    #[serde(default)]
    interval: Value,
}

#[derive(Debug, Deserialize)]
struct DeviceAuthGrant {
    authorization_code: String,
    code_verifier: String,
}

const DEVICE_AUTH_TIMEOUT_SECS: u64 = 15 * 60;

/// Sign-in with a device code (same protocol as `codex login --device-auth`):
/// the user enters the code on the OpenAI page on any device, Goose polls.
async fn perform_device_flow(auth_state: &ChatGptCodexAuthState) -> Result<TokenData> {
    let _guard = auth_state.oauth_mutex.try_lock().map_err(|_| {
        anyhow!("Another OAuth flow is already in progress; please try again later")
    })?;

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/api/accounts/deviceauth/usercode", ISSUER))
        .json(&json!({ "client_id": CLIENT_ID }))
        .send()
        .await?;
    if !resp.status().is_success() {
        return Err(anyhow!("Device code request failed ({})", resp.status()));
    }
    let device: DeviceUserCode = resp.json().await?;
    let interval = match &device.interval {
        Value::String(s) => s.trim().parse::<u64>().ok(),
        Value::Number(n) => n.as_u64(),
        _ => None,
    }
    .unwrap_or(5)
    .max(1);

    let verify_url = format!("{}/codex/device", ISSUER);
    crate::providers::oauth_device_flow::announce_device_code(
        &device.user_code,
        &verify_url,
        DEVICE_AUTH_TIMEOUT_SECS,
    );

    let deadline =
        std::time::Instant::now() + std::time::Duration::from_secs(DEVICE_AUTH_TIMEOUT_SECS);
    let grant: DeviceAuthGrant = loop {
        let resp = client
            .post(format!("{}/api/accounts/deviceauth/token", ISSUER))
            .json(&json!({
                "device_auth_id": device.device_auth_id,
                "user_code": device.user_code,
            }))
            .send()
            .await?;
        let status = resp.status();
        if status.is_success() {
            break resp.json().await?;
        }
        if status != reqwest::StatusCode::FORBIDDEN && status != reqwest::StatusCode::NOT_FOUND {
            return Err(anyhow!("Device code check failed ({})", status));
        }
        if std::time::Instant::now() >= deadline {
            return Err(anyhow!("Device code expired"));
        }
        tokio::time::sleep(std::time::Duration::from_secs(interval)).await;
    };

    let pkce = PkceChallenge {
        verifier: grant.code_verifier,
        challenge: String::new(),
    };
    let redirect_uri = format!("{}/deviceauth/callback", ISSUER);
    let tokens = exchange_code_for_tokens_with_issuer(
        ISSUER,
        &grant.authorization_code,
        &redirect_uri,
        &pkce,
    )
    .await?;
    Ok(token_data_from_tokens(tokens))
}

fn token_data_from_tokens(tokens: TokenResponse) -> TokenData {
    let expires_at = Utc::now() + chrono::Duration::seconds(tokens.expires_in.unwrap_or(3600));
    let mut token_data = TokenData {
        access_token: tokens.access_token,
        refresh_token: tokens.refresh_token,
        id_token: tokens.id_token,
        expires_at,
        account_id: None,
    };
    token_data.account_id = extract_account_id(&token_data);
    token_data
}

async fn perform_oauth_flow(auth_state: &ChatGptCodexAuthState) -> Result<TokenData> {
    let _guard = auth_state.oauth_mutex.try_lock().map_err(|_| {
        anyhow!("Another OAuth flow is already in progress; please try again later")
    })?;

    let pkce = generate_pkce();
    let csrf_state = generate_state();
    let redirect_uri = format!("http://localhost:{}/auth/callback", OAUTH_PORT);
    let auth_url = build_authorize_url(&redirect_uri, &pkce, &csrf_state)?;

    let (tx, rx) = oneshot::channel::<Result<String>>();
    let tx = Arc::new(TokioMutex::new(Some(tx)));
    let app = oauth_callback_router(csrf_state.clone(), tx);
    let server_handle = spawn_oauth_server(app).await?;
    let mut server_guard = ServerHandleGuard::new(server_handle);

    if webbrowser::open(&auth_url).is_err() {
        tracing::info!("Please open this URL in your browser:\n{}", auth_url);
    }

    let code_result = wait_for_oauth_code(rx).await;
    server_guard.abort();
    let code = code_result?;

    let tokens = exchange_code_for_tokens_with_issuer(ISSUER, &code, &redirect_uri, &pkce).await?;

    Ok(token_data_from_tokens(tokens))
}

#[derive(Debug)]
struct ChatGptCodexAuthProvider {
    cache: TokenCache,
    state: Arc<ChatGptCodexAuthState>,
}

impl ChatGptCodexAuthProvider {
    fn new(state: Arc<ChatGptCodexAuthState>) -> Self {
        Self {
            cache: TokenCache::new(),
            state,
        }
    }

    fn clear_cached_tokens(&self) {
        self.cache.clear();
    }

    /// Refreshes an expired access token and persists the rotated credentials.
    async fn refresh_token(&self, token_data: &mut TokenData) -> Result<()> {
        let new_tokens =
            refresh_access_token_with_issuer(ISSUER, &token_data.refresh_token).await?;
        token_data.access_token = new_tokens.access_token;
        token_data.refresh_token = new_tokens.refresh_token;
        if new_tokens.id_token.is_some() {
            token_data.id_token = new_tokens.id_token;
        }
        token_data.expires_at =
            Utc::now() + chrono::Duration::seconds(new_tokens.expires_in.unwrap_or(3600));
        if token_data.account_id.is_none() {
            token_data.account_id = extract_account_id(token_data);
        }
        self.cache.save(token_data)?;
        Ok(())
    }

    /// Token for read-only model discovery: refreshes an expired token but never
    /// starts the interactive OAuth flow, so listing models cannot open a
    /// browser. A missing token reports `NotConfigured` instead.
    async fn get_cached_token(&self) -> Result<TokenData, ProviderError> {
        let Some(mut token_data) = self.cache.load() else {
            return Err(ProviderError::NotConfigured);
        };
        if token_data.expires_at <= Utc::now() + chrono::Duration::seconds(60) {
            self.refresh_token(&mut token_data)
                .await
                .map_err(|e| ProviderError::Authentication(e.to_string()))?;
        }
        Ok(token_data)
    }

    /// Token for a request. Never starts the interactive OAuth flow: a request
    /// from the phone must not open a browser on this PC or hold the callback
    /// port. Without a usable token it fails with a sign-in error, and signing in
    /// goes through `configure_oauth` (providers/config/authenticate).
    async fn get_request_token(&self) -> Result<TokenData, ProviderError> {
        self.get_cached_token()
            .await
            .map_err(|e| ProviderError::Authentication(format!("ChatGPT sign-in required: {e}")))
    }
}

#[async_trait]
impl AuthProvider for ChatGptCodexAuthProvider {
    async fn get_auth_header(&self) -> Result<(String, String)> {
        let token_data = self.get_request_token().await?;
        Ok((
            "Authorization".to_string(),
            format!("Bearer {}", token_data.access_token),
        ))
    }
}

const CODEX_SESSION_ID_HEADER: &str = "session-id";

fn build_codex_http_client() -> Result<reqwest::Client, ProviderError> {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
        .read_timeout(std::time::Duration::from_secs(
            DEFAULT_PROVIDER_TIMEOUT_SECS,
        ))
        .build()
        .map_err(|e| ProviderError::ExecutionError(e.to_string()))
}

fn codex_session_request_builder() -> Result<RequestBuilderDecorator> {
    crate::session_context::session_id_request_builder_with_header_override(Some(
        CODEX_SESSION_ID_HEADER,
    ))
    .map_err(anyhow::Error::from)
}

#[derive(serde::Serialize)]
pub struct ChatGptCodexProvider {
    #[serde(skip)]
    auth_provider: Arc<ChatGptCodexAuthProvider>,
    #[serde(skip)]
    name: String,
    #[serde(skip)]
    models_endpoint: String,
    #[serde(skip)]
    client: reqwest::Client,
    #[serde(skip)]
    request_builder: RequestBuilderDecorator,
}

impl ChatGptCodexProvider {
    pub async fn cleanup() -> Result<()> {
        TokenCache::new().clear();
        Ok(())
    }

    pub async fn from_env(
        _tls_config: Option<crate::providers::api_client::TlsConfig>,
    ) -> Result<Self> {
        let auth_provider = Arc::new(ChatGptCodexAuthProvider::new(
            ChatGptCodexAuthState::instance(),
        ));
        let client = build_codex_http_client().map_err(anyhow::Error::from)?;
        let request_builder = codex_session_request_builder()?;

        let provider = Self {
            auth_provider,
            name: CHATGPT_CODEX_PROVIDER_NAME.to_string(),
            models_endpoint: CODEX_MODELS_ENDPOINT.to_string(),
            client,
            request_builder,
        };
        // The effort menu reads the catalog's levels (N785): load it once per
        // process when the provider starts, as the first request would.
        if catalog_levels_unknown() {
            if let Err(error) = provider.fetch_catalog().await {
                tracing::debug!("Codex catalog not loaded at start: {error}");
            }
        }
        Ok(provider)
    }

    /// The levels the Codex catalog lists for `model_name`. A model the catalog
    /// does not list gets no `reasoning` field, so the server default applies.
    async fn reasoning_levels(&self, model_name: &str) -> Option<Vec<String>> {
        if let Some(levels) = reasoning_levels_for_model(model_name) {
            return Some(levels);
        }
        if let Err(error) = self.fetch_catalog().await {
            tracing::warn!("Codex catalog unavailable for reasoning levels: {error}");
        }
        reasoning_levels_for_model(model_name)
    }

    async fn fetch_catalog(&self) -> Result<Vec<String>, ProviderError> {
        let token_data = self.auth_provider.get_cached_token().await?;
        fetch_catalog_with_token(&self.models_endpoint, &token_data).await
    }

    async fn post_streaming(&self, payload: &Value) -> Result<reqwest::Response, ProviderError> {
        let token_data = self.auth_provider.get_request_token().await?;

        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(account_id) = &token_data.account_id {
            headers.insert(
                reqwest::header::HeaderName::from_static("chatgpt-account-id"),
                reqwest::header::HeaderValue::from_str(account_id)
                    .map_err(|e| ProviderError::ExecutionError(e.to_string()))?,
            );
        }

        let request = self
            .client
            .post(format!("{}/responses", CODEX_API_ENDPOINT))
            .header(
                "Authorization",
                format!("Bearer {}", token_data.access_token),
            )
            .header("Content-Type", "application/json")
            .headers(headers)
            .json(payload);

        let request = (self.request_builder)(request)
            .map_err(|e| ProviderError::ExecutionError(e.to_string()))?;
        let response = oi_kit_providers::http_status::send_bounded(
            request,
            std::time::Duration::from_secs(DEFAULT_PROVIDER_TIMEOUT_SECS),
        )
        .await?;

        handle_status(response).await
    }
}

async fn fetch_catalog_with_token(
    models_endpoint: &str,
    token_data: &TokenData,
) -> Result<Vec<String>, ProviderError> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
        .timeout(std::time::Duration::from_secs(
            DEFAULT_PROVIDER_TIMEOUT_SECS,
        ))
        .build()
        .map_err(|e| ProviderError::ExecutionError(e.to_string()))?;

    let mut url = reqwest::Url::parse(models_endpoint)
        .map_err(|e| ProviderError::ExecutionError(e.to_string()))?;
    url.query_pairs_mut()
        .append_pair("client_version", codex_client_version());

    let mut request = client.get(url).bearer_auth(&token_data.access_token);
    if let Some(account_id) = &token_data.account_id {
        request = request.header("chatgpt-account-id", account_id);
    }

    let response = request
        .send()
        .await
        .map_err(|e| ProviderError::RequestFailed(e.to_string()))?;
    let response = handle_status(response).await?;
    let catalog: CodexCatalog = oi_kit_providers::http_status::read_json_response(response).await?;
    let models = selectable_models(catalog);
    remember_reasoning_levels(&models);
    Ok(models.into_iter().map(|model| model.slug).collect())
}

/// `GET /wham/usage` with the account of the token (see
/// `oi_kit_providers::usage::parse_chatgpt_usage` for the sources). Shared
/// with `codex-acp`, which reads the token from Codex's own login.
pub(crate) async fn fetch_usage_with_token(
    usage_endpoint: &str,
    access_token: &str,
    account_id: Option<&str>,
) -> Result<AccountUsage, ProviderError> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(DEFAULT_CONNECT_TIMEOUT_SECS))
        .timeout(std::time::Duration::from_secs(
            DEFAULT_PROVIDER_TIMEOUT_SECS,
        ))
        .build()
        .map_err(|e| ProviderError::ExecutionError(e.to_string()))?;

    let mut request = client.get(usage_endpoint).bearer_auth(access_token);
    if let Some(account_id) = account_id {
        request = request.header("chatgpt-account-id", account_id);
    }

    let response = request
        .send()
        .await
        .map_err(|e| ProviderError::RequestFailed(e.to_string()))?;
    let response = handle_status(response).await?;
    let payload: Value = oi_kit_providers::http_status::read_json_response(response).await?;
    parse_chatgpt_usage(&payload)
}

impl oi_kit_providers::base::ProviderDescriptor for ChatGptCodexProvider {
    fn metadata() -> ProviderMetadata {
        ProviderMetadata::new(
            CHATGPT_CODEX_PROVIDER_NAME,
            "ChatGPT Codex",
            "Use your ChatGPT Plus/Pro subscription for GPT-5 Codex models via OAuth",
            CHATGPT_CODEX_DEFAULT_MODEL,
            vec![CHATGPT_CODEX_DEFAULT_MODEL],
            CHATGPT_CODEX_DOC_URL,
            vec![ConfigKey::new_oauth(
                "CHATGPT_CODEX_TOKEN",
                true,
                true,
                None,
                false,
            )],
        )
        .with_setup(
            crate::providers::catalog::ProviderSetupMetadata::new(
                crate::providers::catalog::ProviderSetupCategory::Model,
                crate::providers::catalog::ProviderSetupMethod::OauthDeviceCode,
                crate::providers::catalog::ProviderSetupGroup::Default,
            )
            .with_docs_url("https://chatgpt.com")
            .with_native_connect_query("ChatGPT Codex")
            .with_capabilities(false, true, false),
        )
    }
}

impl ProviderDef for ChatGptCodexProvider {
    type Provider = Self;

    fn from_env(
        _extensions: Vec<crate::config::ExtensionConfig>,
        tls_config: Option<crate::providers::api_client::TlsConfig>,
    ) -> BoxFuture<'static, Result<Self::Provider>> {
        Box::pin(Self::from_env(tls_config))
    }
}

#[async_trait]
impl Provider for ChatGptCodexProvider {
    fn get_name(&self) -> &str {
        &self.name
    }

    /// The Codex catalog is already scoped to the account's API-supported
    /// models and carries the endpoint's own priority order; the canonical
    /// registry would re-sort recognized models by release date and lose it.
    fn skip_canonical_filtering(&self) -> bool {
        true
    }

    /// The Codex catalog's `supported_reasoning_levels`, which is what
    /// `reasoning_effort_for_config` sends from (N774), loaded at start (N785).
    fn declared_reasoning_efforts(&self, model_name: &str) -> Option<Vec<String>> {
        menu_reasoning_levels(model_name)
    }

    async fn stream(
        &self,
        model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        let reasoning_levels = self.reasoning_levels(&model_config.model_name).await;
        let mut payload = create_codex_request(
            model_config,
            system,
            messages,
            tools,
            reasoning_levels.as_deref(),
        )
        .map_err(|e| ProviderError::ExecutionError(e.to_string()))?;
        payload["stream"] = serde_json::Value::Bool(true);

        // The trace only watches: a failed write must not reach the chat.
        let mut log = start_log(model_config, &payload).unwrap_or_else(|error| {
            tracing::warn!("Codex request not logged: {error}");
            None
        });
        let session_id = crate::session_context::current_session_id();

        let response = match self
            .with_retry(|| async { self.post_streaming(&payload).await })
            .await
        {
            Err(ProviderError::RequestFailed(message))
                if is_encrypted_reasoning_error(&message) =>
            {
                tracing::warn!(
                    error = %message,
                    "API rejected replayed reasoning; retrying once without it"
                );
                let _ = log.error(&message);
                strip_reasoning_items(&mut payload);
                log = start_log(model_config, &payload).unwrap_or_else(|error| {
                    tracing::warn!("Codex request not logged: {error}");
                    None
                });
                self.with_retry(|| async { self.post_streaming(&payload).await })
                    .await
            }
            other => other,
        }
        .inspect_err(|error| {
            let _ = log.error(error);
        })?;

        let stream = response.bytes_stream().map_err(io::Error::other);
        let model_name = model_config.model_name.clone();
        let response_end = Arc::new(std::sync::Mutex::new(ResponseEnd::default()));

        Ok(Box::pin(try_stream! {
            let stream_reader = StreamReader::new(stream);
            let watched_end = Arc::clone(&response_end);
            let framed = FramedRead::new(stream_reader, LinesCodec::new())
                .inspect_ok(move |line| {
                    if let Ok(mut end) = watched_end.lock() {
                        end.observe(line);
                    }
                })
                .map_err(anyhow::Error::from);

            let message_stream = responses_api_to_streaming_message(framed);
            pin!(message_stream);
            while let Some(message) = message_stream.next().await {
                let (mut message, usage) = message.map_err(|e| {
                    let _ = log.error(&e);
                    e.downcast::<ProviderError>()
                        .unwrap_or_else(ProviderError::stream_decode_error)
                })?;
                if let Some(message) = &mut message {
                    stamp_replay_model(message, &model_name);
                }
                let _ = log.write(&message, usage.as_ref().map(|usage| &usage.usage));
                yield (message, usage);
            }

            if let Ok(end) = response_end.lock() {
                let summary = end.summary(session_id.as_deref(), &model_name, offers_tools(&payload));
                let _ = log.write(&json!({ "codex_response_end": summary }), None);
                record_response_end(session_id.as_deref(), &model_name, &payload, &end);
            }
        }))
    }

    async fn configure_oauth(&self) -> Result<(), ProviderError> {
        let previous_token = self.auth_provider.cache.load();
        self.auth_provider.clear_cached_tokens();

        // Started from a remote ACP client (the phone app): device code instead
        // of the localhost callback, which only works in a browser on this PC.
        let result = if crate::providers::oauth_device_flow::device_code_announce_active() {
            perform_device_flow(self.auth_provider.state.as_ref()).await
        } else {
            perform_oauth_flow(self.auth_provider.state.as_ref()).await
        }
        .and_then(|token_data| self.auth_provider.cache.save(&token_data));

        if let Err(e) = result {
            if let Some(previous_token) = previous_token.as_ref() {
                if self.auth_provider.cache.load().is_none() {
                    let _ = self.auth_provider.cache.save(previous_token);
                }
            }
            return Err(ProviderError::Authentication(format!(
                "OAuth flow failed: {}",
                e
            )));
        }

        Ok(())
    }

    async fn fetch_supported_models(&self) -> Result<Vec<String>, ProviderError> {
        self.fetch_catalog().await
    }

    async fn fetch_usage(&self) -> Result<Option<AccountUsage>, ProviderError> {
        let token_data = self.auth_provider.get_request_token().await?;
        fetch_usage_with_token(
            CHATGPT_USAGE_ENDPOINT,
            &token_data.access_token,
            token_data.account_id.as_deref(),
        )
        .await
        .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::message::{Message, RESPONSES_REPLAY_KEY};
    use goose_test_support::TEST_IMAGE_B64;
    use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, ErrorCode, ErrorData};
    use rmcp::object;
    use test_case::test_case;
    use wiremock::matchers::{body_string_contains, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn input_kinds(payload: &Value) -> Vec<String> {
        payload["input"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|item| {
                        if let Some(role) = item.get("role").and_then(|r| r.as_str()) {
                            format!("message:{role}")
                        } else {
                            item.get("type")
                                .and_then(|t| t.as_str())
                                .unwrap_or("unknown")
                                .to_string()
                        }
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn extended_webp(
        canvas_width: u32,
        canvas_height: u32,
        frame_width: u32,
        frame_height: u32,
    ) -> Vec<u8> {
        let pixels = vec![0; (frame_width * frame_height * 4) as usize];
        let mut frame = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut frame)
            .encode(&pixels, frame_width, frame_height, image::ColorType::Rgba8)
            .unwrap();

        let frame_chunk = &frame[12..];
        let riff_len = (4 + 18 + frame_chunk.len()) as u32;
        let width = (canvas_width - 1).to_le_bytes();
        let height = (canvas_height - 1).to_le_bytes();
        let mut webp = Vec::new();
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&riff_len.to_le_bytes());
        webp.extend_from_slice(b"WEBPVP8X");
        webp.extend_from_slice(&10u32.to_le_bytes());
        webp.extend_from_slice(&[0, 0, 0, 0]);
        webp.extend_from_slice(&width[..3]);
        webp.extend_from_slice(&height[..3]);
        webp.extend_from_slice(frame_chunk);
        webp
    }

    #[test]
    #[serial_test::serial]
    fn inventory_configured_uses_oauth_token_cache() {
        let root = tempfile::tempdir().unwrap();
        let root_path = root.path().to_string_lossy().to_string();
        let _guard = env_lock::lock_env([("GOOSE_PATH_ROOT", Some(root_path.as_str()))]);

        TokenCache::new().clear();
        assert!(!TokenCache::new().has_token());

        TokenCache::new()
            .save(&TokenData {
                access_token: "access".to_string(),
                refresh_token: "refresh".to_string(),
                id_token: None,
                expires_at: Utc::now() + chrono::Duration::hours(1),
                account_id: Some("account".to_string()),
            })
            .unwrap();

        assert!(TokenCache::new().has_token());
    }

    #[cfg(unix)]
    #[test]
    fn token_cache_replaces_loose_file_with_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let cache_path = directory.path().join("tokens.json");
        std::fs::write(&cache_path, "{}").unwrap();
        std::fs::set_permissions(&cache_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let cache = TokenCache {
            cache_path: cache_path.clone(),
        };

        cache
            .save(&TokenData {
                access_token: "access".to_string(),
                refresh_token: "refresh".to_string(),
                id_token: None,
                expires_at: Utc::now() + chrono::Duration::hours(1),
                account_id: None,
            })
            .unwrap();

        let mode = std::fs::metadata(cache_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test_case(
        vec![
            Message::user().with_text("user text"),
            Message::assistant().with_text("assistant prelude").with_tool_request(
                "call-1",
                Ok(CallToolRequestParams::new("tool_name").with_arguments(object!({"param": "value"}))),
            ),
            Message::user().with_tool_response(
                "call-1",
                Ok(CallToolResult::success(vec![ContentBlock::text("tool output")])),
            ),
            Message::assistant().with_text("assistant follow-up"),
        ],
        vec![
            "message:user".to_string(),
            "message:assistant".to_string(),
            "function_call".to_string(),
            "function_call_output".to_string(),
            "message:assistant".to_string(),
        ];
        "preserves order when assistant includes text"
    )]
    #[test_case(
        vec![
            Message::user().with_text("user text"),
            Message::assistant().with_tool_request(
                "call-1",
                Ok(CallToolRequestParams::new("tool_name").with_arguments(object!({"param": "value"}))),
            ),
            Message::user().with_tool_response(
                "call-1",
                Ok(CallToolResult::success(vec![ContentBlock::text("tool output")])),
            ),
            Message::assistant().with_text("assistant follow-up"),
        ],
        vec![
            "message:user".to_string(),
            "function_call".to_string(),
            "function_call_output".to_string(),
            "message:assistant".to_string(),
        ];
        "skips empty assistant message and preserves tool order"
    )]
    #[test_case(
        vec![
            Message::user().with_text("user text"),
            Message::assistant().with_tool_request(
                "call-1",
                Ok(CallToolRequestParams::new("tool_name").with_arguments(object!({"param": "value"}))),
            ),
            Message::user().with_tool_response(
                "call-1",
                Err(ErrorData::new(ErrorCode::INTERNAL_ERROR, "boom", None)),
            ),
        ],
        vec![
            "message:user".to_string(),
            "function_call".to_string(),
            "function_call_output".to_string(),
        ];
        "includes tool error output"
    )]
    #[test_case(
        vec![
            Message::user()
                .with_text("describe this")
                .with_image(TEST_IMAGE_B64, "image/png"),
        ],
        vec![
            "message:user".to_string(),
        ];
        "image content included in user message"
    )]
    fn test_codex_input_order(messages: Vec<Message>, expected: Vec<String>) {
        let items = build_input_items(&messages, "gpt-5.6").unwrap();
        let payload = json!({ "input": items });
        let kinds = input_kinds(&payload);
        assert_eq!(kinds, expected);
    }

    fn assistant_with_replay(replay: Value) -> Message {
        let mut metadata = serde_json::Map::new();
        metadata.insert(RESPONSES_REPLAY_KEY.to_string(), replay);
        Message::assistant()
            .with_text("Ich sehe nach.")
            .with_tool_request_with_metadata(
                "call_1",
                Ok(CallToolRequestParams::new("shell").with_arguments(object!({}))),
                Some(&metadata),
                None,
            )
    }

    fn terra_message() -> Message {
        use crate::conversation::message::InferenceMetadata;

        let mut metadata = serde_json::Map::new();
        metadata.insert(
            RESPONSES_REPLAY_KEY.to_string(),
            json!({
                "model": "gpt-6.1-terra",
                "phase": "commentary",
            }),
        );
        Message::assistant()
            .with_text("Ich sehe nach.")
            .with_thinking("", "enc-1")
            .with_tool_request_with_metadata(
                "call_1",
                Ok(CallToolRequestParams::new("shell").with_arguments(object!({}))),
                Some(&metadata),
                None,
            )
            .with_inference(InferenceMetadata {
                provider: "chatgpt_codex".to_string(),
                requested_model: "gpt-6.1-terra".to_string(),
                resolved_model: None,
                provider_session_id: None,
            })
    }

    #[test]
    fn replay_goes_back_in_the_order_the_model_wrote_it() {
        let messages = vec![Message::user().with_text("Los"), terra_message()];

        let items = build_input_items(&messages, "gpt-6.1-terra").unwrap();

        assert_eq!(items[1]["type"], "reasoning");
        assert_eq!(items[1]["encrypted_content"], "enc-1");
        assert_eq!(items[2]["role"], "assistant");
        assert_eq!(items[2]["phase"], "commentary");
        assert_eq!(items[3]["type"], "function_call");
    }

    #[test]
    fn replay_is_not_sent_to_another_model() {
        let messages = vec![terra_message()];

        let items = build_input_items(&messages, "gpt-6-sol").unwrap();

        assert_eq!(items[0]["role"], "assistant");
        assert!(items[0].get("phase").is_none());
        assert_eq!(items[1]["type"], "function_call");
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn replay_stamped_by_the_stream_matches_the_request_model() {
        let mut message = assistant_with_replay(json!({ "phase": "commentary" }));

        stamp_replay_model(&mut message, "gpt-6.1-terra");
        let items = build_input_items(&[message], "gpt-6.1-terra").unwrap();

        assert_eq!(items[0]["phase"], "commentary");
    }

    #[test]
    fn user_text_never_carries_a_phase() {
        let messages = vec![Message::user().with_text("Los")];

        let items = build_input_items(&messages, "gpt-6.1-terra").unwrap();

        assert!(items[0].get("phase").is_none());
    }

    #[test]
    fn test_create_codex_request_asks_for_encrypted_reasoning() {
        let model_config = ModelConfig::new("gpt-6.1-terra");
        let payload = create_codex_request(&model_config, "", &[], &[], None).unwrap();

        assert_eq!(payload["store"], false);
        assert_eq!(payload["include"], json!(["reasoning.encrypted_content"]));
    }

    #[test]
    fn test_tool_response_image_forwarded() {
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![
                ContentBlock::text("img"),
                ContentBlock::image(TEST_IMAGE_B64, "image/png"),
            ])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(output[0], json!({ "type": "input_text", "text": "img" }));
        assert_eq!(output[1]["type"], "input_image");
        assert!(output[1]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
    }

    #[test]
    fn test_tool_response_unsupported_image_type() {
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![
                ContentBlock::text("img"),
                ContentBlock::image(TEST_IMAGE_B64, "image/svg+xml"),
            ])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output,
            &json!([
                { "type": "input_text", "text": "img" },
                { "type": "input_text", "text": "[Image: image/svg+xml]" }
            ])
        );
    }

    #[test]
    fn test_tool_response_oversized_image() {
        let data = "A".repeat(MAX_IMAGE_URL_LEN);
        let image_url_len = "data:".len() + "image/png".len() + ";base64,".len() + data.len();
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data.clone(),
                "image/png",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output,
            &json!([{
                "type": "input_text",
                "text": format!(
                    "image data URL is too large: {image_url_len} bytes exceeds {MAX_IMAGE_URL_LEN} byte limit"
                )
            }])
        );
    }

    #[test]
    fn test_tool_response_data_url_normalized() {
        let data = format!("DATA:IMAGE/PNG;BASE64,{TEST_IMAGE_B64}");
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/png",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({
                "type": "input_image",
                "image_url": format!("data:image/png;base64,{TEST_IMAGE_B64}")
            })
        );
    }

    #[test]
    fn test_tool_response_data_url_requires_base64_marker() {
        let data = format!("data:image/png,{TEST_IMAGE_B64}");
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/png",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({ "type": "input_text", "text": "[Image: image/png]" })
        );
    }

    #[test]
    fn test_tool_response_rejects_truncated_image() {
        let data = base64::engine::general_purpose::STANDARD.encode([0x89, 0x50, 0x4e, 0x47]);
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/png",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({ "type": "input_text", "text": "[Image: image/png]" })
        );
    }

    #[test]
    fn test_tool_response_rejects_animated_gif() {
        let mut gif = Vec::new();
        {
            let mut encoder = image::codecs::gif::GifEncoder::new(&mut gif);
            encoder
                .encode_frames([
                    image::Frame::new(image::RgbaImage::new(1, 1)),
                    image::Frame::new(image::RgbaImage::new(1, 1)),
                ])
                .unwrap();
        }
        let data = base64::engine::general_purpose::STANDARD.encode(gif);
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/gif",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({ "type": "input_text", "text": "[Image: image/gif]" })
        );
    }

    #[test]
    fn test_tool_response_rejects_gif_with_huge_dimensions() {
        let gif = [
            b'G', b'I', b'F', b'8', b'9', b'a', 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0x3b,
        ];
        let data = base64::engine::general_purpose::STANDARD.encode(gif);
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/gif",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({ "type": "input_text", "text": "[Image: image/gif]" })
        );
    }

    #[test]
    fn test_tool_response_rejects_webp_with_huge_dimensions() {
        let webp = [
            b'R', b'I', b'F', b'F', 22, 0, 0, 0, b'W', b'E', b'B', b'P', b'V', b'P', b'8', b'X',
            10, 0, 0, 0, 0, 0, 0, 0, 0xff, 0x3f, 0, 0xff, 0x3f, 0,
        ];
        let data = base64::engine::general_purpose::STANDARD.encode(webp);
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/webp",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({ "type": "input_text", "text": "[Image: image/webp]" })
        );
    }

    #[test]
    fn test_tool_response_accepts_valid_webp() {
        let mut webp = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut webp)
            .encode(&[0, 0, 0, 255], 1, 1, image::ColorType::Rgba8)
            .unwrap();
        let data = base64::engine::general_purpose::STANDARD.encode(webp);
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/webp",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert!(output[0]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/webp;base64,"));
    }

    #[test]
    fn test_tool_response_accepts_valid_extended_webp() {
        let data = base64::engine::general_purpose::STANDARD.encode(extended_webp(2, 2, 2, 2));
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/webp",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert!(output[0]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/webp;base64,"));
    }

    #[test]
    fn test_tool_response_rejects_mismatched_webp_dimensions() {
        let data = base64::engine::general_purpose::STANDARD.encode(extended_webp(1, 1, 2, 2));
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                data,
                "image/webp",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({ "type": "input_text", "text": "[Image: image/webp]" })
        );
    }

    #[test]
    fn test_webp_preflight_rejects_trailing_chunks() {
        let mut webp = extended_webp(1, 1, 1, 1);
        webp.extend_from_slice(b"ANMF\0\0\0\0");
        assert!(!webp_is_safe_to_decode(&webp));
    }

    #[test]
    fn test_tool_response_rejects_mismatched_mime_type() {
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                TEST_IMAGE_B64,
                "image/jpeg",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output[0],
            json!({ "type": "input_text", "text": "[Image: image/jpeg]" })
        );
    }

    #[test]
    fn test_tool_response_invalid_image_bytes() {
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![
                ContentBlock::text("img"),
                ContentBlock::image("not-valid-base64!!!", "image/png"),
            ])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output,
            &json!([
                { "type": "input_text", "text": "img" },
                { "type": "input_text", "text": "[Image: image/png]" }
            ])
        );
    }

    #[test]
    fn test_tool_response_non_image_payload() {
        let messages = vec![Message::user().with_tool_response(
            "call-1",
            Ok(CallToolResult::success(vec![ContentBlock::image(
                "aGVsbG8=",
                "image/png",
            )])),
        )];
        let output = &build_input_items(&messages, "gpt-5.6").unwrap()[0]["output"];
        assert_eq!(
            output,
            &json!([{ "type": "input_text", "text": "[Image: image/png]" }])
        );
    }

    #[test]
    fn test_image_url_format() {
        let messages = vec![Message::user().with_image(TEST_IMAGE_B64, "image/png")];
        let items = build_input_items(&messages, "gpt-5.6").unwrap();
        // The image is inside the content array of the user message
        let content = items[0]["content"].as_array().unwrap();
        let image_item = &content[0];
        assert_eq!(image_item["type"], "input_image");
        let url = image_item["image_url"].as_str().unwrap();
        assert!(
            url.starts_with("data:image/png;base64,"),
            "image_url should start with data:image/png;base64, but was: {}",
            url
        );
    }

    #[test]
    fn test_create_codex_request_reasoning_effort_from_unified_thinking() {
        let mut params = std::collections::HashMap::new();
        params.insert("thinking_effort".to_string(), json!("max"));
        let mut config = ModelConfig::new("gpt-5.5");
        config.request_params = Some(params);

        let payload = create_codex_request(
            &config,
            "sys",
            &[],
            &[],
            Some(&["low", "medium", "high", "xhigh"].map(String::from)[..]),
        )
        .unwrap();
        assert_eq!(payload["reasoning"]["effort"], "xhigh");
        assert!(payload.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_create_codex_request_caps_unified_thinking_to_supported_level() {
        let mut params = std::collections::HashMap::new();
        params.insert("thinking_effort".to_string(), json!("max"));
        let mut config = ModelConfig::new("some-model");
        config.request_params = Some(params);

        let payload = create_codex_request(
            &config,
            "sys",
            &[],
            &[],
            Some(&["medium", "high"].map(String::from)[..]),
        )
        .unwrap();
        assert_eq!(payload["reasoning"]["effort"], "high");
        assert!(payload.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_create_codex_request_off_sets_none_for_gpt_5_6_models() {
        let mut params = std::collections::HashMap::new();
        params.insert("thinking_effort".to_string(), json!("off"));
        let mut config = ModelConfig::new("gpt-5.6-sol");
        config.request_params = Some(params);

        let payload = create_codex_request(
            &config,
            "sys",
            &[],
            &[],
            Some(&["none", "low", "medium", "high", "xhigh"].map(String::from)[..]),
        )
        .unwrap();
        assert_eq!(payload["reasoning"]["effort"], "none");
        assert!(payload.get("reasoning_effort").is_none());
    }

    /// N774: the menu offers the catalog's levels and each one is sent as itself,
    /// for a model with `none` and one without.
    #[test]
    fn codex_menu_levels_are_the_levels_sent() {
        for levels in [
            vec!["none", "low", "medium", "high", "xhigh"],
            vec!["low", "medium", "high", "xhigh"],
        ] {
            let levels: Vec<String> = levels.into_iter().map(String::from).collect();
            let efforts =
                oi_kit_providers::formats::openai::thinking_efforts_for_reasoning_efforts(&levels);
            let offered: Vec<&str> = efforts.iter().map(|e| e.reasoning_level()).collect();
            assert_eq!(offered, levels);
            for effort in efforts {
                let config = ModelConfig::new("gpt-5.6-sol").with_thinking_effort(effort);
                let payload =
                    create_codex_request(&config, "sys", &[], &[], Some(&levels)).unwrap();
                assert_eq!(
                    payload["reasoning"]["effort"],
                    effort.reasoning_level(),
                    "{levels:?} {effort}"
                );
            }
        }
    }

    // ChatGPT Codex does not support temperature and will return an error
    #[test]
    fn test_create_codex_request_omits_temperature() {
        let config = ModelConfig::new("gpt-5.5").with_temperature(Some(0.2));

        let payload = create_codex_request(&config, "sys", &[], &[], None).unwrap();
        assert!(payload.get("temperature").is_none());
    }

    #[test_case(
        JwtClaims {
            chatgpt_account_id: Some("account-1".to_string()),
            auth_claims: None,
            organizations: None,
        },
        Some("account-1".to_string());
        "uses top-level account id"
    )]
    #[test_case(
        JwtClaims {
            chatgpt_account_id: None,
            auth_claims: Some(AuthClaims {
                chatgpt_account_id: Some("account-2".to_string()),
            }),
            organizations: None,
        },
        Some("account-2".to_string());
        "uses auth claims account id"
    )]
    #[test_case(
        JwtClaims {
            chatgpt_account_id: None,
            auth_claims: None,
            organizations: Some(vec![OrgInfo {
                id: "org-1".to_string(),
            }]),
        },
        Some("org-1".to_string());
        "falls back to first organization"
    )]
    fn test_account_id_from_claims(claims: JwtClaims, expected: Option<String>) {
        assert_eq!(account_id_from_claims(&claims), expected);
    }

    fn unsigned_jwt(claims: Value) -> String {
        let encode = |value: Value| {
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(value.to_string())
        };
        format!(
            "{}.{}.signature",
            encode(json!({"alg": "RS256", "typ": "JWT"})),
            encode(claims)
        )
    }

    fn token_data_with(id_token: Option<String>, access_token: String) -> TokenData {
        TokenData {
            access_token,
            refresh_token: "refresh".to_string(),
            id_token,
            expires_at: Utc::now(),
            account_id: None,
        }
    }

    #[test_case(
        Some(unsigned_jwt(json!({"chatgpt_account_id": "from-id-token"}))),
        unsigned_jwt(json!({"chatgpt_account_id": "from-access-token"})),
        Some("from-id-token".to_string());
        "prefers the id token"
    )]
    #[test_case(
        Some("not-a-jwt".to_string()),
        unsigned_jwt(json!({"chatgpt_account_id": "from-access-token"})),
        Some("from-access-token".to_string());
        "falls back to the access token"
    )]
    #[test_case(
        None,
        "not-a-jwt".to_string(),
        None;
        "returns none without readable claims"
    )]
    fn test_extract_account_id(
        id_token: Option<String>,
        access_token: String,
        expected: Option<String>,
    ) {
        assert_eq!(
            extract_account_id(&token_data_with(id_token, access_token)),
            expected
        );
    }

    #[tokio::test]
    async fn test_exchange_code_for_tokens() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oauth/token"))
            .and(body_string_contains("grant_type=authorization_code"))
            .and(body_string_contains("code=code-123"))
            .and(body_string_contains(
                "redirect_uri=http%3A%2F%2Flocalhost%2Fcallback",
            ))
            .and(body_string_contains("code_verifier=verifier-123"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "access-1",
                "refresh_token": "refresh-1",
                "id_token": "id-1",
                "expires_in": 3600
            })))
            .mount(&server)
            .await;

        let pkce = PkceChallenge {
            verifier: "verifier-123".to_string(),
            challenge: "challenge-123".to_string(),
        };
        let tokens = exchange_code_for_tokens_with_issuer(
            &server.uri(),
            "code-123",
            "http://localhost/callback",
            &pkce,
        )
        .await
        .unwrap();

        assert_eq!(tokens.access_token, "access-1");
        assert_eq!(tokens.refresh_token, "refresh-1");
        assert_eq!(tokens.id_token.as_deref(), Some("id-1"));
        assert_eq!(tokens.expires_in, Some(3600));
    }

    #[tokio::test]
    async fn test_refresh_access_token() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oauth/token"))
            .and(body_string_contains("grant_type=refresh_token"))
            .and(body_string_contains("refresh_token=refresh-123"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "access-2",
                "refresh_token": "refresh-2",
                "id_token": "id-2",
                "expires_in": 1800
            })))
            .mount(&server)
            .await;

        let tokens = refresh_access_token_with_issuer(&server.uri(), "refresh-123")
            .await
            .unwrap();

        assert_eq!(tokens.access_token, "access-2");
        assert_eq!(tokens.refresh_token, "refresh-2");
        assert_eq!(tokens.id_token.as_deref(), Some("id-2"));
        assert_eq!(tokens.expires_in, Some(1800));
    }

    #[test]
    fn test_create_codex_request_omits_reasoning_for_a_model_the_catalog_does_not_list() {
        let mut params = std::collections::HashMap::new();
        params.insert("thinking_effort".to_string(), json!("high"));
        let mut config = ModelConfig::new("unlisted-model");
        config.request_params = Some(params);

        let payload = create_codex_request(&config, "sys", &[], &[], None).unwrap();
        assert!(payload.get("reasoning").is_none());
    }

    #[test]
    fn catalog_levels_are_read_as_names_or_presets() {
        let catalog: CodexCatalog = serde_json::from_value(json!({
            "models": [{
                "slug": "level-test-model",
                "supported_in_api": true,
                "supported_reasoning_levels": [
                    "low",
                    {"effort": "high", "description": "Greater depth"}
                ]
            }]
        }))
        .unwrap();

        remember_reasoning_levels(&catalog.models);

        assert_eq!(
            reasoning_levels_for_model("level-test-model"),
            Some(vec!["low".to_string(), "high".to_string()])
        );
        assert_eq!(reasoning_levels_for_model("never-listed"), None);
    }

    #[test_case("gpt-5.4", false)]
    #[test_case("gpt-5.6-sol", false)]
    #[test_case("gpt-6-astra", false)]
    #[test_case("gpt-6.1-sol", false)]
    #[test_case("gpt-6.2", true)]
    #[test_case("gpt-6.2-sol", true)]
    #[test_case("gpt-6.2-astra", true)]
    #[test_case("gpt-6.2-sol-2026-11-18", true)]
    #[test_case("gpt-6.3-astra", true)]
    #[test_case("gpt-6.10-sol", true)]
    #[test_case("gpt-7-sol", true)]
    #[test_case("gpt-7.0-astra", true)]
    #[test_case("unknown-model", false)]
    fn test_persistent_prompt_placement(model_name: &str, developer_prompt: bool) {
        let model = ModelConfig::new(model_name);
        let messages = [Message::user().with_text("question")];
        let payload = create_codex_request(&model, "system prompt", &messages, &[], None).unwrap();
        let user = json!({
            "role": "user",
            "content": [{ "type": "input_text", "text": "question" }],
        });

        if developer_prompt {
            assert!(payload.get("instructions").is_none());
            assert_eq!(
                payload["input"],
                json!([
                    {
                        "role": "developer",
                        "content": [{ "type": "input_text", "text": "system prompt" }],
                    },
                    user,
                ])
            );
        } else {
            assert_eq!(payload["instructions"], "system prompt");
            assert_eq!(payload["input"], json!([user]));
        }
    }

    #[test_case("gpt-5.4", false)]
    #[test_case("gpt-6.2-sol", true)]
    #[test_case("gpt-6.2-astra", true)]
    fn test_empty_prompt_adds_no_developer_message(model_name: &str, developer_prompt: bool) {
        let model = ModelConfig::new(model_name);
        let messages = [Message::user().with_text("question")];
        let payload = create_codex_request(&model, "", &messages, &[], None).unwrap();

        if developer_prompt {
            assert!(payload.get("instructions").is_none());
        } else {
            assert_eq!(payload["instructions"], "");
        }
        assert_eq!(input_kinds(&payload), vec!["message:user"]);
    }

    #[test_case("gpt-6.2-sol")]
    #[test_case("gpt-6.2-astra")]
    fn test_persistent_prompt_prefix_across_tool_and_user_turns(model_name: &str) {
        let model = ModelConfig::new(model_name);
        let tools = [Tool::new(
            "lookup",
            "Look up a value",
            object!({
                "type": "object",
                "properties": { "key": { "type": "string" } },
                "required": ["key"],
            }),
        )];
        let mut messages = vec![Message::user().with_text("question")];
        let first = create_codex_request(&model, "system prompt", &messages, &tools, None).unwrap();
        messages.extend([
            Message::assistant().with_tool_request(
                "call-1",
                Ok(CallToolRequestParams::new("lookup").with_arguments(object!({"key": "value"}))),
            ),
            Message::user().with_tool_response(
                "call-1",
                Ok(CallToolResult::success(vec![ContentBlock::text("result")])),
            ),
        ]);
        let tool_turn =
            create_codex_request(&model, "system prompt", &messages, &tools, None).unwrap();
        messages.extend([
            Message::assistant().with_text("answer"),
            Message::user().with_text("follow-up"),
        ]);
        let follow_up =
            create_codex_request(&model, "system prompt", &messages, &tools, None).unwrap();

        let first_input = first["input"].as_array().unwrap();
        let tool_input = tool_turn["input"].as_array().unwrap();
        let follow_up_input = follow_up["input"].as_array().unwrap();
        assert!(tool_input.starts_with(first_input));
        assert!(follow_up_input.starts_with(tool_input));
        assert_eq!(follow_up["tools"], first["tools"]);
        assert!(follow_up.get("instructions").is_none());
        assert_eq!(
            input_kinds(&follow_up),
            vec![
                "message:developer",
                "message:user",
                "function_call",
                "function_call_output",
                "message:assistant",
                "message:user",
            ]
        );
        assert_eq!(follow_up_input[2]["call_id"], "call-1");
        assert_eq!(follow_up_input[3]["call_id"], "call-1");
    }

    fn provider_with_endpoint(
        server_uri: &str,
        cache_path: std::path::PathBuf,
    ) -> ChatGptCodexProvider {
        ChatGptCodexProvider {
            auth_provider: Arc::new(ChatGptCodexAuthProvider {
                cache: TokenCache { cache_path },
                state: ChatGptCodexAuthState::instance(),
            }),
            name: CHATGPT_CODEX_PROVIDER_NAME.to_string(),
            models_endpoint: format!("{}/models", server_uri),
            client: build_codex_http_client().unwrap(),
            request_builder: codex_session_request_builder().unwrap(),
        }
    }

    #[tokio::test]
    async fn codex_request_builder_sets_session_id_header() {
        let builder = codex_session_request_builder().unwrap();
        let client = build_codex_http_client().unwrap();

        let req1 = crate::session_context::with_session_id(Some("sess-a".to_string()), async {
            builder(client.post("https://example.invalid/responses"))
                .unwrap()
                .build()
                .unwrap()
        })
        .await;
        assert_eq!(req1.headers().get("session-id").unwrap(), "sess-a");
        assert!(req1.headers().get("agent-session-id").is_none());

        let req2 = crate::session_context::with_session_id(Some("sess-b".to_string()), async {
            builder(client.post("https://example.invalid/responses"))
                .unwrap()
                .build()
                .unwrap()
        })
        .await;
        assert_eq!(req2.headers().get("session-id").unwrap(), "sess-b");
    }

    fn save_token(cache_path: &std::path::Path) {
        TokenCache {
            cache_path: cache_path.to_path_buf(),
        }
        .save(&TokenData {
            access_token: "access-token".to_string(),
            refresh_token: "refresh-token".to_string(),
            id_token: None,
            expires_at: Utc::now() + chrono::Duration::hours(1),
            account_id: Some("account-1".to_string()),
        })
        .unwrap();
    }

    #[test]
    fn selectable_model_names_filters_by_api_support_and_orders_by_priority() {
        let catalog: CodexCatalog = serde_json::from_value(json!({
            "models": [
                { "slug": "gpt-6-luna", "visibility": "list", "supported_in_api": true, "priority": 4 },
                { "slug": "codex-auto-review", "visibility": "hide", "supported_in_api": true, "priority": 43 },
                { "slug": "gpt-6-astra", "visibility": "list", "supported_in_api": true, "priority": 2 },
                { "slug": "not-served-over-the-api", "visibility": "list", "supported_in_api": false, "priority": 1 },
                { "slug": "flag-omitted", "visibility": "list", "priority": 0 },
                { "slug": "unranked", "supported_in_api": true }
            ]
        }))
        .unwrap();

        assert_eq!(
            selectable_model_names(catalog),
            vec![
                "gpt-6-astra".to_string(),
                "gpt-6-luna".to_string(),
                "unranked".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn fetch_recommended_models_keeps_catalog_priority_order() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [
                    { "slug": "gpt-6-luna", "supported_in_api": true, "priority": 4 },
                    { "slug": "gpt-6-astra", "supported_in_api": true, "priority": 2 }
                ]
            })))
            .mount(&server)
            .await;

        let directory = tempfile::tempdir().unwrap();
        let cache_path = directory.path().join("tokens.json");
        save_token(&cache_path);
        let provider = provider_with_endpoint(&server.uri(), cache_path);

        let models = provider.fetch_recommended_models(false).await.unwrap();

        // Canonical release dates (Luna 2026-09-22, Astra 2026-09-04) would put
        // Luna first, so this pins the endpoint's priority order.
        assert_eq!(
            models,
            vec!["gpt-6-astra".to_string(), "gpt-6-luna".to_string()]
        );
    }

    #[tokio::test]
    async fn fetch_supported_models_rejects_a_catalog_without_models() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({ "error": { "message": "not found" } })),
            )
            .mount(&server)
            .await;

        let directory = tempfile::tempdir().unwrap();
        let cache_path = directory.path().join("tokens.json");
        save_token(&cache_path);
        let provider = provider_with_endpoint(&server.uri(), cache_path);

        let error = provider.fetch_supported_models().await.unwrap_err();

        assert!(
            matches!(error, ProviderError::RequestFailed(_)),
            "expected RequestFailed, got {error:?}"
        );
    }

    #[tokio::test]
    async fn fetch_supported_models_reads_the_codex_catalog() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(wiremock::matchers::query_param(
                "client_version",
                codex_client_version(),
            ))
            .and(wiremock::matchers::header(
                "authorization",
                "Bearer access-token",
            ))
            .and(wiremock::matchers::header(
                "chatgpt-account-id",
                "account-1",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [
                    {
                        "slug": "gpt-6.1-sol",
                        "visibility": "list",
                        "supported_in_api": true,
                        "priority": 1
                    },
                    {
                        "slug": "gpt-5.5",
                        "visibility": "hide",
                        "supported_in_api": true,
                        "priority": 13
                    }
                ]
            })))
            .mount(&server)
            .await;

        let directory = tempfile::tempdir().unwrap();
        let cache_path = directory.path().join("tokens.json");
        save_token(&cache_path);
        let provider = provider_with_endpoint(&server.uri(), cache_path);

        let models = provider.fetch_supported_models().await.unwrap();

        assert_eq!(models, vec!["gpt-6.1-sol".to_string()]);
    }

    fn usage_token() -> TokenData {
        TokenData {
            access_token: "access-token".to_string(),
            refresh_token: "refresh-token".to_string(),
            id_token: None,
            expires_at: Utc::now() + chrono::Duration::hours(1),
            account_id: Some("account-1".to_string()),
        }
    }

    #[tokio::test]
    async fn usage_is_read_with_the_account_of_the_token() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/wham/usage"))
            .and(wiremock::matchers::header(
                "authorization",
                "Bearer access-token",
            ))
            .and(wiremock::matchers::header(
                "chatgpt-account-id",
                "account-1",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "plan_type": "plus",
                "rate_limit": {
                    "allowed": true,
                    "limit_reached": false,
                    "primary_window": {
                        "used_percent": 42,
                        "limit_window_seconds": 18000,
                        "reset_after_seconds": 100,
                        "reset_at": 1788652800
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let usage = fetch_usage_with_token(
            &format!("{}/wham/usage", server.uri()),
            &usage_token().access_token,
            usage_token().account_id.as_deref(),
        )
        .await
        .unwrap();

        assert_eq!(usage.plan.as_deref(), Some("plus"));
        assert_eq!(usage.windows[0].used_percent, Some(42.0));
    }

    #[tokio::test]
    async fn usage_maps_a_rejected_token_to_authentication() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/wham/usage"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;

        let error = fetch_usage_with_token(
            &format!("{}/wham/usage", server.uri()),
            &usage_token().access_token,
            usage_token().account_id.as_deref(),
        )
        .await
        .unwrap_err();

        assert!(matches!(error, ProviderError::Authentication(_)));
    }

    #[tokio::test]
    async fn fetch_supported_models_is_not_configured_without_a_cached_token() {
        let server = MockServer::start().await;
        let directory = tempfile::tempdir().unwrap();
        let provider = provider_with_endpoint(&server.uri(), directory.path().join("missing.json"));

        let error = provider.fetch_supported_models().await.unwrap_err();

        assert_eq!(error, ProviderError::NotConfigured);
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn fetch_supported_models_propagates_server_error() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;

        let directory = tempfile::tempdir().unwrap();
        let cache_path = directory.path().join("tokens.json");
        save_token(&cache_path);
        let provider = provider_with_endpoint(&server.uri(), cache_path);

        let error = provider.fetch_supported_models().await.unwrap_err();

        assert!(
            matches!(error, ProviderError::ServerError(_)),
            "expected ServerError, got {error:?}"
        );
    }
}
