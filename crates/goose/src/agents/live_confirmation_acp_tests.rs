//! Fork (C385): a provider that asks for permission inside its stream (claude-acp) gets its
//! confirmation request shown and answered once, and the finished turn is not cancelled.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use anyhow::Result;
use futures::StreamExt;
use rmcp::model::{JsonObject, Tool};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::agents::{
    AgentEvent, GoosePlatform, SessionConfig, StateMachineServices, StateMachineServicesConfig,
};
use crate::config::permission::PermissionManager;
use crate::config::GooseMode;
use crate::conversation::message::{ActionRequiredData, Message, MessageContent};
use crate::permission::{Permission, PermissionConfirmation};
use crate::providers::base::{MessageStream, PermissionRouting, Provider};
use crate::session::{SessionManager, SessionType};
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;

const CALL_ID: &str = "toolu_live";

/// Streams a permission request, waits for the live answer, then finishes with text,
/// as `AcpProvider::stream` does for a `PermissionRequest`.
struct LiveConfirmingProvider {
    calls: AtomicUsize,
    answer_tx: StdMutex<Option<oneshot::Sender<()>>>,
    answer_rx: StdMutex<Option<oneshot::Receiver<()>>>,
}

impl LiveConfirmingProvider {
    fn new() -> Self {
        let (tx, rx) = oneshot::channel();
        Self {
            calls: AtomicUsize::new(0),
            answer_tx: StdMutex::new(Some(tx)),
            answer_rx: StdMutex::new(Some(rx)),
        }
    }
}

#[async_trait::async_trait]
impl Provider for LiveConfirmingProvider {
    fn get_name(&self) -> &str {
        "test-live-confirming"
    }

    async fn stream(
        &self,
        _: &ModelConfig,
        _: &str,
        _: &[Message],
        _: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let answer = self.answer_rx.lock().unwrap().take();
        Ok(Box::pin(async_stream::stream! {
            if let Some(answer) = answer {
                let request = Message::assistant()
                    .with_action_required(CALL_ID, "Bash".to_string(), JsonObject::new(), None)
                    .user_only();
                yield Ok((Some(request), None));
                let _ = answer.await;
            }
            yield Ok((Some(Message::assistant().with_text("done")), None));
        }))
    }

    fn permission_routing(&self) -> PermissionRouting {
        PermissionRouting::ActionRequired
    }

    async fn handle_permission_confirmation(
        &self,
        request_id: &str,
        _confirmation: &PermissionConfirmation,
    ) -> bool {
        request_id == CALL_ID
            && self
                .answer_tx
                .lock()
                .unwrap()
                .take()
                .is_some_and(|tx| tx.send(()).is_ok())
    }
}

fn confirmation_request_id(message: &Message) -> Option<String> {
    message.content.iter().find_map(|content| match content {
        MessageContent::ActionRequired(action) => match &action.data {
            ActionRequiredData::ToolConfirmation { id, .. } => Some(id.clone()),
            _ => None,
        },
        _ => None,
    })
}

#[tokio::test]
async fn live_acp_confirmation_is_requested_once_and_the_turn_ends_normally() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let data_dir = temp_dir.path().join("data");
    let session_manager = Arc::new(SessionManager::new(data_dir.clone()));
    let mut config = StateMachineServicesConfig::new(
        session_manager.clone(),
        Arc::new(PermissionManager::new(data_dir)),
        None,
        true,
        GoosePlatform::GooseCli,
    );
    config.hooks = Some(crate::hooks::HookManager::from_plugins_for_test(vec![]));
    let services = StateMachineServices::with_config(config);
    let session = session_manager
        .create_session(
            PathBuf::default(),
            "test".to_string(),
            SessionType::Hidden,
            GooseMode::Auto,
        )
        .await?;
    let provider = Arc::new(LiveConfirmingProvider::new());
    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let cancel = CancellationToken::new();
    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: Some(10),
    };
    let mut confirmation_requests = Vec::new();
    let mut texts = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        let stream = services
            .reply(
                Message::user().with_text("run it"),
                session_config,
                Some(cancel.clone()),
            )
            .await?;
        tokio::pin!(stream);
        while let Some(event) = stream.next().await {
            let AgentEvent::Message(message) = event? else {
                continue;
            };
            if let Some(request_id) = confirmation_request_id(&message) {
                confirmation_requests.push(request_id.clone());
                // As the ACP server does once the client answers a permission request.
                if services
                    .submit_tool_confirmation(&session.id, &request_id, Permission::AllowOnce)
                    .await
                    .is_err()
                {
                    cancel.cancel();
                }
            }
            let text = message.as_concat_text();
            if !text.is_empty() {
                texts.push(text);
            }
        }
        anyhow::Ok(())
    })
    .await??;

    assert_eq!(confirmation_requests, [CALL_ID]);
    assert!(
        !cancel.is_cancelled(),
        "the finished turn must end with EndTurn, not Cancelled"
    );
    assert_eq!(texts, ["done"]);
    assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    Ok(())
}
