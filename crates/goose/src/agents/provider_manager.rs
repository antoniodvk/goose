use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use oi_kit_providers::model::ModelConfig;
use tracing::warn;

use crate::config::Config;
use crate::providers::base::Provider;
use crate::providers::provider_registry::ProviderEntry;
use crate::session::extension_data::EnabledExtensionsState;
use crate::session::Session;

type SessionSlot = Arc<tokio::sync::Mutex<Option<Arc<dyn Provider>>>>;
type SharedProviders = HashMap<String, (u64, Arc<dyn Provider>)>;

#[derive(Default)]
pub struct ProviderManager {
    shared: tokio::sync::Mutex<SharedProviders>,
    sessions: Mutex<HashMap<String, SessionSlot>>,
    disabled_extension_keys: Arc<HashSet<String>>,
}

impl ProviderManager {
    pub(super) fn with_disabled_extensions(disabled_extension_keys: Arc<HashSet<String>>) -> Self {
        Self {
            disabled_extension_keys,
            ..Self::default()
        }
    }

    pub async fn provider_for(&self, session: &Session) -> Result<Arc<dyn Provider>> {
        let name = provider_name_for(session)?;
        let slot = self.slot(&session.id);
        let mut slot = slot.lock().await;
        if let Some(provider) = slot.as_ref().filter(|p| p.get_name() == name) {
            return Ok(provider.clone());
        }

        let (provider, session_bound) = self.build(session, &name).await?;
        *slot = session_bound.then_some(provider.clone());
        Ok(provider)
    }

    /// Builds the provider a switch selects without leasing it to the session.
    /// The switch leases it with `install` once the selection is persisted:
    /// until then lookups still read the previous selection, and leasing early
    /// lets such a lookup discard the new provider so it is built twice.
    pub async fn build_for_switch(&self, session: &Session) -> Result<(Arc<dyn Provider>, bool)> {
        let name = provider_name_for(session)?;
        let leased = self.slot(&session.id).lock().await.clone();
        if let Some(provider) = leased.filter(|p| p.get_name() == name) {
            return Ok((provider, true));
        }
        self.build(session, &name).await
    }

    /// Leases a provider from `build_for_switch` after `persist` has recorded
    /// the selection, holding the slot so no lookup sees one without the other.
    pub async fn install(
        &self,
        session_id: &str,
        provider: Arc<dyn Provider>,
        session_bound: bool,
        persist: impl Future<Output = Result<()>>,
    ) -> Result<()> {
        let slot = self.slot(session_id);
        let mut slot = slot.lock().await;
        persist.await?;
        *slot = session_bound.then_some(provider);
        Ok(())
    }

    async fn build(&self, session: &Session, name: &str) -> Result<(Arc<dyn Provider>, bool)> {
        let entry = crate::providers::get_from_registry(name).await?;
        if !entry.session_bound() {
            return Ok((self.shared(name, &entry).await?, false));
        }

        let mut extensions = EnabledExtensionsState::extensions_or_default(
            Some(&session.extension_data),
            Config::global(),
        );
        extensions.retain(|config| !self.disabled_extension_keys.contains(&config.key()));
        let mut extensions = resolve_for_agent(extensions).await;
        add_session_id(&mut extensions, &session.id);
        let provider = entry
            .create_with_working_dir(extensions, session.working_dir.clone())
            .await?;
        let model_config = entry.normalize_model_config(model_config_for(session)?)?;
        if let Err(e) = provider.apply_model_selection(&model_config).await {
            warn!("Failed to apply model selection to provider: {e}");
        }
        provider
            .update_mode(&session.id, session.goose_mode)
            .await
            .map_err(|e| anyhow!("Failed to propagate mode to provider: {e}"))?;
        Ok((provider, true))
    }

    /// The provider already serving the session, if any; never builds one.
    pub async fn pinned(&self, session: &Session) -> Option<Arc<dyn Provider>> {
        let name = provider_name_for(session).ok()?;
        self.slot(&session.id)
            .lock()
            .await
            .clone()
            .filter(|provider| provider.get_name() == name)
    }

    pub async fn set_provider(&self, session_id: &str, provider: Arc<dyn Provider>) {
        *self.slot(session_id).lock().await = Some(provider);
    }

    pub fn release(&self, session_id: &str) {
        self.sessions.lock().unwrap().remove(session_id);
    }

    fn slot(&self, session_id: &str) -> SessionSlot {
        self.sessions
            .lock()
            .unwrap()
            .entry(session_id.to_string())
            .or_default()
            .clone()
    }

    async fn shared(&self, name: &str, entry: &ProviderEntry) -> Result<Arc<dyn Provider>> {
        let generation = Config::global().generation();
        let mut shared = self.shared.lock().await;
        if let Some((cached_generation, provider)) = shared.get(name) {
            if *cached_generation == generation {
                return Ok(provider.clone());
            }
        }
        let provider = entry.create(Vec::new()).await?;
        shared.insert(name.to_string(), (generation, provider.clone()));
        Ok(provider)
    }
}

/// A session-bound provider that runs its own agent (claude-acp, codex-acp, antigravity-acp …) starts the
/// stdio and HTTP extensions itself, so it must get them as goose would start them: secrets from
/// `env_keys` filled in and `${VAR}` in headers and URLs substituted (`ExtensionConfig::resolve`, the same
/// step `ExtensionManager::start` takes). Unresolved, a server like Context7 started without its key.
/// An extension whose secret is missing is left out, as goose's own start of it would fail too.
async fn resolve_for_agent(
    extensions: Vec<crate::agents::extension::ExtensionConfig>,
) -> Vec<crate::agents::extension::ExtensionConfig> {
    let mut resolved = Vec::with_capacity(extensions.len());
    for extension in extensions {
        let name = extension.name();
        match extension.resolve(Config::global()).await {
            Ok(extension) => resolved.push(extension),
            Err(e) => warn!("Leaving extension {name} out for the agent provider: {e}"),
        }
    }
    resolved
}

/// goose starts its own stdio extensions with the session id in `AGENT_SESSION_ID`
/// (`ExtensionManager::start`); those an agent provider starts need it too, or a server such as
/// `hintergrund` cannot tell which session it serves.
fn add_session_id(extensions: &mut [crate::agents::extension::ExtensionConfig], session_id: &str) {
    for extension in extensions {
        if let crate::agents::extension::ExtensionConfig::External(
            oi_kit_agent::extension::ExtensionConfig::Stdio { envs, .. },
        ) = extension
        {
            let mut env = envs.get_env();
            env.insert("AGENT_SESSION_ID".to_string(), session_id.to_string());
            *envs = crate::agents::extension::Envs::new(env);
        }
    }
}

pub fn provider_name_for(session: &Session) -> Result<String> {
    match &session.provider_name {
        Some(name) => Ok(name.clone()),
        None => Config::global()
            .get_goose_provider()
            .map_err(|_| anyhow!("Could not configure agent: missing provider")),
    }
}

pub fn model_config_for(session: &Session) -> Result<ModelConfig> {
    if let Some(model_config) = &session.model_config {
        return Ok(model_config.clone());
    }
    let config = Config::global();
    let provider_name = provider_name_for(session)?;
    let model_name = config
        .get_goose_model()
        .map_err(|_| anyhow!("Could not resolve model config: missing model"))?;
    crate::model_config::model_config_from_user_config(&provider_name, &model_name)
        .map_err(|e| anyhow!("Could not resolve model config: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::extension::ExtensionConfig;
    use agent_client_protocol::schema::v1::{EnvVariable, McpServer};

    #[tokio::test]
    async fn agent_providers_get_extension_secrets_filled_in() {
        // merge_environments reads the process environment before the secret store.
        std::env::set_var("C314_AGENT_SECRET", "ctx7sk-test");
        let extension: ExtensionConfig = serde_json::from_value(serde_json::json!({
            "type": "stdio",
            "name": "context7",
            "cmd": "npx",
            "args": ["-y", "@upstash/context7-mcp"],
            "env_keys": ["C314_AGENT_SECRET"],
            "timeout": 300
        }))
        .unwrap();

        let resolved = resolve_for_agent(vec![extension]).await;

        let servers = crate::acp::extension_configs_to_mcp_servers(&resolved);
        let json = serde_json::to_string(&servers).unwrap();
        assert!(json.contains("C314_AGENT_SECRET"), "{json}");
        assert!(json.contains("ctx7sk-test"), "{json}");
    }

    #[test]
    fn agent_providers_get_the_session_id_in_stdio_extensions() {
        let extension: ExtensionConfig = serde_json::from_value(serde_json::json!({
            "type": "stdio",
            "name": "hintergrund",
            "cmd": "node",
            "args": ["hintergrund-mcp.mjs"],
            "envs": {"AGENT_SESSION_ID": "stale-session"},
            "timeout": 300
        }))
        .unwrap();
        let mut extensions = vec![extension];

        add_session_id(&mut extensions, "20261125_1");

        let servers = crate::acp::extension_configs_to_mcp_servers(&extensions);
        let [McpServer::Stdio(server)] = servers.as_slice() else {
            panic!("expected one stdio server: {servers:?}");
        };
        assert_eq!(
            server.env,
            vec![EnvVariable::new("AGENT_SESSION_ID", "20261125_1")]
        );
    }
}
