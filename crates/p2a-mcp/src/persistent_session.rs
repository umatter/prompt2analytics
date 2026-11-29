//! Persistent session management using SurrealDB.
//!
//! This module adds database persistence (session rows, conversations,
//! messages, tool calls, settings and dataset metadata) to the live session
//! registry. [`SessionManager`] stays the only registry of live sessions and
//! the only owner of `last_accessed` and the TTL; the persistent manager holds
//! a shared reference to it, makes a stored session live again after a
//! restart, and never deletes rows on a read path.

#[cfg(feature = "db")]
use crate::db::{
    Conversation, ConversationWithMessages, DbConnection, DbError, DbSession, Message,
    PersistenceLimits, Settings,
};
use crate::session::{
    AdmissionGuard, DatasetAdmission, DatasetStore, Session, SessionError, SessionId,
    SessionManager, fmt_bytes, is_past_ttl, is_session_id,
};
use crate::tools::handlers::data::{NotAdmitted, admit_parquet};
use std::sync::Arc;

/// A session manager that persists sessions to SurrealDB.
///
/// Live sessions (with their in-memory datasets) belong to the shared
/// [`SessionManager`]; this type adds the database rows for conversations,
/// settings and session metadata.
#[cfg(feature = "db")]
pub struct PersistentSessionManager {
    /// The live session registry, shared with the rest of the server
    sessions: Arc<SessionManager>,
    /// Database connection for persistence
    db: Arc<DbConnection>,
    /// Whether a sweep has scanned the messages and tool calls in full.
    full_orphan_scan_done: std::sync::atomic::AtomicBool,
    /// Held for the whole of a sweep, so two never run at once.
    sweep_lock: tokio::sync::Mutex<()>,
}

#[cfg(feature = "db")]
impl PersistentSessionManager {
    /// Create a persistent session manager over a SurrealKV store at `db_path`
    /// (in memory when `None`), sharing the live registry `sessions` and
    /// applying `limits` to every write.
    pub async fn new(
        db_path: Option<&str>,
        sessions: Arc<SessionManager>,
        limits: PersistenceLimits,
    ) -> Result<Self, DbError> {
        let db = match db_path {
            Some(path) => DbConnection::connect_surrealkv(path).await?,
            None => DbConnection::connect_memory().await?,
        };
        Ok(Self::from_connection(db, sessions, limits))
    }

    /// Create a persistent session manager over an open connection.
    pub fn from_connection(
        db: DbConnection,
        sessions: Arc<SessionManager>,
        limits: PersistenceLimits,
    ) -> Self {
        Self {
            sessions,
            db: Arc::new(db.with_limits(limits)),
            full_orphan_scan_done: std::sync::atomic::AtomicBool::new(false),
            sweep_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// The live session registry this manager shares.
    pub fn sessions(&self) -> &Arc<SessionManager> {
        &self.sessions
    }

    /// Create a new live session and persist its row.
    pub async fn create_session(
        &self,
        user_id: Option<String>,
    ) -> Result<SessionId, PersistentSessionError> {
        let id = self.sessions.create_session(user_id.clone()).await?;
        if let Err(e) = self.register_session(&id, user_id).await {
            let _ = self.sessions.delete_session(&id).await;
            return Err(e);
        }
        tracing::info!(session_id = %id, "Created new persistent session");
        Ok(id)
    }

    /// Store the row of a live session (created by the shared
    /// `SessionManager`) unless it already exists.
    pub async fn register_session(
        &self,
        session_id: &str,
        user_id: Option<String>,
    ) -> Result<(), PersistentSessionError> {
        if self.db.get_session(session_id).await?.is_some() {
            tracing::debug!(session_id = %session_id, "Session already registered in database");
            return Ok(());
        }
        let db_session = DbSession::new(session_id.to_string(), user_id);
        self.db.upsert_session(&db_session).await?;
        tracing::info!(session_id = %session_id, "Registered existing session in database");
        Ok(())
    }

    /// Get a live session by ID, touching it.
    ///
    /// A session that is not live but whose row was accessed within the TTL
    /// (a SurrealKV store after a restart) is adopted into the live registry,
    /// subject to its capacity. A row older than the TTL gives `Expired`, no
    /// row gives `NotFound`. This never deletes rows: the removal listener and
    /// the sweep do that.
    pub async fn get_session(&self, id: &str) -> Result<Arc<Session>, PersistentSessionError> {
        match self.sessions.get_session(id).await {
            Ok(session) => return Ok(session),
            Err(SessionError::NotFound) => {}
            Err(e) => return Err(e.into()),
        }
        // Only ids of the form `create_session` produces can have rows.
        if !is_session_id(id) {
            return Err(SessionError::NotFound.into());
        }
        let Some(row) = self.db.get_session(id).await? else {
            return Err(SessionError::NotFound.into());
        };
        if is_past_ttl(
            row.last_accessed_chrono(),
            chrono::Utc::now(),
            self.sessions.ttl_minutes(),
        ) {
            return Err(SessionError::Expired.into());
        }
        Ok(self.sessions.adopt(id, row.user_id).await?)
    }

    /// Get the dataset store for a session.
    pub async fn get_dataset_store(
        &self,
        session_id: &str,
    ) -> Result<DatasetStore, PersistentSessionError> {
        let session = self.get_session(session_id).await?;
        Ok(DatasetStore::from_session(&session))
    }

    /// End a session: delete all of its rows and remove it from the live
    /// registry. `NotFound` only when it was neither live nor stored.
    ///
    /// The rows go first, so this call's delete never runs concurrently
    /// with the one the removal listener starts when the live session goes;
    /// that second delete also catches a row written in between.
    pub async fn delete_session(&self, id: &str) -> Result<(), PersistentSessionError> {
        let was_stored = self.db.get_session(id).await?.is_some();
        self.db.delete_session(id).await?;
        let was_live = match self.sessions.delete_session(id).await {
            Ok(()) => true,
            Err(SessionError::NotFound) => false,
            Err(e) => return Err(e.into()),
        };
        if !was_live && !was_stored {
            return Err(SessionError::NotFound.into());
        }
        tracing::info!(session_id = %id, "Deleted persistent session");
        Ok(())
    }

    /// List all sessions (from database).
    pub async fn list_sessions(&self) -> Result<Vec<DbSession>, PersistentSessionError> {
        Ok(self.db.list_sessions().await?)
    }

    // ==================== Conversation Operations ====================

    /// Create a new conversation for a session.
    pub async fn create_conversation(
        &self,
        session_id: &str,
        title: &str,
    ) -> Result<Conversation, PersistentSessionError> {
        // The session must be live; its row must exist so the conversation
        // is never an orphan (registration can have failed at creation).
        let session = self.get_session(session_id).await?;
        self.register_session(session_id, session.user_id.clone())
            .await?;

        // Create conversation
        let conv = self.db.create_conversation(session_id, title).await?;

        // Set as active conversation
        self.db
            .set_active_conversation(session_id, Some(&conv.id_string()))
            .await?;

        tracing::info!(
            session_id = %session_id,
            conversation_id = %conv.id_string(),
            "Created new conversation"
        );
        Ok(conv)
    }

    /// The conversation `conversation_id` if the live session `session_id`
    /// owns it. The session is looked up (and touched) first; a conversation
    /// that is missing or belongs to another session is the same
    /// `NotFound("Conversation not found")`, without the id.
    pub async fn authorize_conversation(
        &self,
        session_id: &str,
        conversation_id: &str,
    ) -> Result<Conversation, PersistentSessionError> {
        self.get_session(session_id).await?;
        match self.db.get_conversation(conversation_id).await {
            Ok(conv) if conv.session_id == session_id => Ok(conv),
            Ok(_) | Err(DbError::NotFound(_)) => {
                Err(DbError::NotFound(CONVERSATION_NOT_FOUND.to_string()).into())
            }
            Err(e) => Err(e.into()),
        }
    }

    /// The message `message_id` if the live session `session_id` owns its
    /// conversation; otherwise `NotFound("Message not found")`, the same for
    /// a missing and a foreign message.
    pub async fn authorize_message(
        &self,
        session_id: &str,
        message_id: &str,
    ) -> Result<Message, PersistentSessionError> {
        self.get_session(session_id).await?;
        let not_found =
            || PersistentSessionError::from(DbError::NotFound(MESSAGE_NOT_FOUND.to_string()));
        let message = match self.db.get_message(message_id).await {
            Ok(message) => message,
            Err(DbError::NotFound(_)) => return Err(not_found()),
            Err(e) => return Err(e.into()),
        };
        match self.db.get_conversation(&message.conversation_id).await {
            Ok(conv) if conv.session_id == session_id => Ok(message),
            Ok(_) | Err(DbError::NotFound(_)) => Err(not_found()),
            Err(e) => Err(e.into()),
        }
    }

    /// Get a conversation by ID.
    pub async fn get_conversation(&self, id: &str) -> Result<Conversation, PersistentSessionError> {
        Ok(self.db.get_conversation(id).await?)
    }

    /// Get a conversation with all its messages.
    pub async fn get_conversation_with_messages(
        &self,
        id: &str,
    ) -> Result<ConversationWithMessages, PersistentSessionError> {
        Ok(self.db.get_conversation_with_messages(id).await?)
    }

    /// List all conversations for a session.
    pub async fn list_conversations(
        &self,
        session_id: &str,
    ) -> Result<Vec<Conversation>, PersistentSessionError> {
        Ok(self.db.list_conversations(session_id).await?)
    }

    /// Update a conversation's title.
    pub async fn update_conversation_title(
        &self,
        id: &str,
        title: &str,
    ) -> Result<Conversation, PersistentSessionError> {
        Ok(self.db.update_conversation_title(id, title).await?)
    }

    /// Archive or unarchive a conversation.
    pub async fn set_conversation_archived(
        &self,
        id: &str,
        is_archived: bool,
    ) -> Result<Conversation, PersistentSessionError> {
        Ok(self.db.set_conversation_archived(id, is_archived).await?)
    }

    /// Delete a conversation and all its messages.
    pub async fn delete_conversation(&self, id: &str) -> Result<(), PersistentSessionError> {
        self.db.delete_conversation(id).await?;
        tracing::info!(conversation_id = %id, "Deleted conversation");
        Ok(())
    }

    // ==================== Message Operations ====================

    /// Add a message to a conversation.
    pub async fn add_message(
        &self,
        conversation_id: &str,
        role: &str,
        content: &str,
    ) -> Result<Message, PersistentSessionError> {
        Ok(self.db.add_message(conversation_id, role, content).await?)
    }

    /// Get all messages for a conversation.
    pub async fn get_messages(
        &self,
        conversation_id: &str,
    ) -> Result<Vec<Message>, PersistentSessionError> {
        Ok(self.db.get_messages(conversation_id).await?)
    }

    /// Delete one message and its tool calls, and recount its conversation
    /// ([`DbConnection::delete_message`](crate::db::DbConnection::delete_message)).
    /// Check the caller owns it first ([`authorize_message`](Self::authorize_message)).
    pub async fn delete_message(&self, message_id: &str) -> Result<(), PersistentSessionError> {
        self.db.delete_message(message_id).await?;
        tracing::debug!(message_id = %message_id, "Deleted message");
        Ok(())
    }

    /// Clear all messages in a conversation.
    pub async fn clear_messages(
        &self,
        conversation_id: &str,
    ) -> Result<u32, PersistentSessionError> {
        Ok(self.db.clear_messages(conversation_id).await?)
    }

    // ==================== Settings Operations ====================

    /// Get or create settings for a live session. No row is created for a
    /// session that is not live.
    pub async fn get_settings(&self, session_id: &str) -> Result<Settings, PersistentSessionError> {
        self.get_session(session_id).await?;
        Ok(self.db.get_or_create_settings(session_id).await?)
    }

    /// Update settings for a live session.
    pub async fn update_settings(
        &self,
        settings: &Settings,
    ) -> Result<Settings, PersistentSessionError> {
        self.get_session(&settings.session_id).await?;
        Ok(self.db.update_settings(settings).await?)
    }

    /// Patch specific settings fields of a live session, creating its
    /// settings row first when it has none.
    pub async fn patch_settings(
        &self,
        session_id: &str,
        provider: Option<&str>,
        model: Option<&str>,
        temperature: Option<f64>,
        max_tokens: Option<i32>,
    ) -> Result<Settings, PersistentSessionError> {
        self.get_session(session_id).await?;
        self.db.get_or_create_settings(session_id).await?;
        Ok(self
            .db
            .patch_settings(session_id, provider, model, temperature, max_tokens)
            .await?)
    }

    // ==================== Database Stats ====================

    /// Get database statistics.
    pub async fn db_stats(&self) -> Result<crate::db::DbStats, PersistentSessionError> {
        Ok(self.db.stats().await?)
    }

    /// Run database health check.
    pub async fn db_health_check(&self) -> Result<bool, PersistentSessionError> {
        Ok(self.db.health_check().await?)
    }

    /// Get the database connection (for advanced operations).
    pub fn db(&self) -> &Arc<DbConnection> {
        &self.db
    }

    // ==================== Cleanup ====================

    /// Bring the store in line with the live registry:
    ///
    /// 1. write each live session's own `last_accessed` to its row (see
    ///    [`flush_last_accessed`](Self::flush_last_accessed): an existing row
    ///    is updated, a live session without a row gets one);
    /// 2. delete the rows of every session that is not live and whose row was
    ///    last accessed longer ago than the TTL (the whole-minute rule the
    ///    live table uses); a failed delete does not stop the others, and the
    ///    first failure ends the sweep once every delete was tried;
    /// 3. delete orphaned rows: the first successful sweep of this manager
    ///    scans every row (`DbConnection::delete_orphans`), the later ones
    ///    only the rows of recently deleted conversations
    ///    (`DbConnection::delete_recent_orphans`), so a periodic sweep does
    ///    not read every message of the store.
    ///
    /// Sweeps take turns: this waits for a sweep that is already running.
    pub async fn sweep(&self) -> Result<SweepStats, PersistentSessionError> {
        let _turn = self.sweep_lock.lock().await;
        self.sweep_in_turn().await
    }

    /// [`sweep`](Self::sweep), unless a sweep is running already (`None`):
    /// a second one would only repeat its scans.
    async fn sweep_unless_running(&self) -> Option<Result<SweepStats, PersistentSessionError>> {
        let _turn = self.sweep_lock.try_lock().ok()?;
        Some(self.sweep_in_turn().await)
    }

    /// The sweep the background tasks run: skipped while another sweep is
    /// running, which does what this one would (a sweep queued behind it
    /// would rotate the memory of recently deleted conversations a second
    /// time within moments). A failure is logged. Whether a sweep ran.
    async fn background_sweep(&self) -> bool {
        match self.sweep_unless_running().await {
            Some(Ok(_)) => true,
            Some(Err(e)) => {
                tracing::warn!(error = %e, "Conversation-store sweep failed");
                true
            }
            None => {
                tracing::debug!("A conversation-store sweep is already running; skipping this one");
                false
            }
        }
    }

    /// The body of [`sweep`](Self::sweep); the caller holds `sweep_lock`.
    async fn sweep_in_turn(&self) -> Result<SweepStats, PersistentSessionError> {
        let mut stats = SweepStats::default();
        let snapshot = self.sessions.live_last_accessed().await;
        self.flush_last_accessed(snapshot, &mut stats).await?;

        // A row is past the TTL once more whole minutes than the TTL have
        // elapsed (`is_past_ttl`), i.e. at least ttl + 1 minutes. A TTL too
        // large for a date never expires a row.
        let cutoff = i64::try_from(self.sessions.ttl_minutes())
            .ok()
            .and_then(|ttl| ttl.checked_add(1))
            .and_then(chrono::Duration::try_minutes)
            .and_then(|ttl| chrono::Utc::now().checked_sub_signed(ttl));
        if let Some(cutoff) = cutoff {
            let live = self.live_ids().await;
            let expired = self
                .db
                .session_ids_last_accessed_before(cutoff)
                .await?
                .into_iter()
                .filter(|id| !live.contains(id));
            self.delete_each_session(
                expired,
                &mut stats.expired_deleted,
                "Failed to delete the rows of an expired session",
            )
            .await
            .map_err(|(_, e)| e)?;
        }

        use std::sync::atomic::Ordering;
        stats.orphans_deleted = if self.full_orphan_scan_done.load(Ordering::SeqCst) {
            self.db.delete_recent_orphans().await?
        } else {
            let deleted = self.db.delete_orphans().await?;
            self.full_orphan_scan_done.store(true, Ordering::SeqCst);
            deleted
        };
        if stats.expired_deleted > 0 || stats.orphans_deleted > 0 || stats.departed_deleted > 0 {
            tracing::info!(
                refreshed = stats.refreshed,
                expired_deleted = stats.expired_deleted,
                departed_deleted = stats.departed_deleted,
                orphans_deleted = stats.orphans_deleted,
                "Swept the conversation store"
            );
        }
        Ok(stats)
    }

    /// Step 1 of a sweep: write each live session's `last_accessed` in
    /// `snapshot` to its row.
    ///
    /// Only an existing row is updated, so a session that left the registry
    /// after the snapshot was taken, and whose rows were deleted, gets no
    /// adoptable row back. A session still live without a row (its
    /// registration failed) gets one, so that the orphan step keeps its
    /// settings and dataset metadata; if it leaves the registry while that
    /// row is written, the row is deleted again, also when a later row's
    /// write fails ([`write_missing_rows`](Self::write_missing_rows)).
    async fn flush_last_accessed(
        &self,
        snapshot: Vec<(SessionId, chrono::DateTime<chrono::Utc>)>,
        stats: &mut SweepStats,
    ) -> Result<(), PersistentSessionError> {
        let mut missing = Vec::new();
        for (id, at) in snapshot {
            if self.db.refresh_session_last_accessed(&id, at).await? {
                stats.refreshed += 1;
            } else {
                missing.push((id, at));
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let live = self.live_ids().await;
        self.write_missing_rows(missing, &live, stats).await
    }

    /// The second half of [`flush_last_accessed`](Self::flush_last_accessed):
    /// write a row for each session in `missing` that is in `live` (the
    /// registry as it was read just before), then delete again the rows of
    /// those that have left the registry since
    /// ([`delete_rows_unless_live`](Self::delete_rows_unless_live)).
    ///
    /// A failed write stops the loop, but the rows written before it still
    /// get that check before the write's error is returned, so a failed row
    /// write cannot leave a departed session with an adoptable row; a failed
    /// delete is logged with its session's id, and returned when no write
    /// failed.
    async fn write_missing_rows(
        &self,
        missing: Vec<(SessionId, chrono::DateTime<chrono::Utc>)>,
        live: &std::collections::HashSet<SessionId>,
        stats: &mut SweepStats,
    ) -> Result<(), PersistentSessionError> {
        let mut created = Vec::new();
        let mut failed = None;
        for (id, at) in missing {
            if !live.contains(&id) {
                continue;
            }
            match self.db.set_session_last_accessed(&id, at).await {
                Ok(()) => created.push(id),
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        // A failed delete is logged with its session's id where it happens
        // (`delete_each_session`); the write's error, if any, is the one
        // returned.
        let checked = self.delete_departed_rows(created, stats).await;
        match failed {
            Some(e) => Err(e.into()),
            None => checked.map_err(|(_, e)| e.into()),
        }
    }

    /// Of the sessions in `created`, whose rows the sweep has just written,
    /// delete the rows of those that are no longer live: their removal's own
    /// delete may have run before the row was written. The others count as
    /// refreshed. A session still live now has any later removal's delete
    /// run after the write.
    ///
    /// A failed delete does not stop the others: each is logged with its
    /// session's id, the first error is returned once every departed
    /// session's delete was tried, and `departed_deleted` counts the deletes
    /// that succeeded.
    async fn delete_rows_unless_live(
        &self,
        created: Vec<SessionId>,
        stats: &mut SweepStats,
    ) -> Result<(), PersistentSessionError> {
        self.delete_departed_rows(created, stats)
            .await
            .map_err(|(_, e)| e.into())
    }

    /// [`delete_rows_unless_live`](Self::delete_rows_unless_live), with the
    /// first failed delete's session id next to its error.
    async fn delete_departed_rows(
        &self,
        created: Vec<SessionId>,
        stats: &mut SweepStats,
    ) -> Result<(), (SessionId, DbError)> {
        if created.is_empty() {
            return Ok(());
        }
        let live = self.live_ids().await;
        let (kept, departed): (Vec<_>, Vec<_>) =
            created.into_iter().partition(|id| live.contains(id));
        stats.refreshed += kept.len();
        self.delete_each_session(
            departed,
            &mut stats.departed_deleted,
            "Failed to delete a row the sweep wrote for a departed session",
        )
        .await
    }

    /// Delete the rows of each session in `ids`, adding the deletes that
    /// succeed to `deleted`. A failed delete does not stop the others: each
    /// failure is logged as `failed` with its session's id, the first too,
    /// since callers return its error without the id, and the first is
    /// returned, with its session's id, once every delete was tried.
    async fn delete_each_session(
        &self,
        ids: impl IntoIterator<Item = SessionId>,
        deleted: &mut usize,
        failed: &str,
    ) -> Result<(), (SessionId, DbError)> {
        let mut first_err = None;
        for id in ids {
            match self.db.delete_session(&id).await {
                Ok(()) => *deleted += 1,
                Err(e) => {
                    tracing::warn!(session_id = %id, error = %e, "{failed}");
                    if first_err.is_none() {
                        first_err = Some((id, e));
                    }
                }
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// The ids of the live sessions.
    async fn live_ids(&self) -> std::collections::HashSet<SessionId> {
        self.sessions
            .live_last_accessed()
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Start the two tasks that keep the store in line with the live
    /// registry. Both hold only a weak reference and stop once the manager
    /// is dropped.
    ///
    /// - A listener on [`SessionManager::subscribe_removals`] deletes the
    ///   rows of every session that leaves the registry (deleted, expired,
    ///   evicted). When it falls behind it runs a [`sweep`](Self::sweep).
    /// - A timer runs a sweep at start (the one that scans every row for
    ///   orphans) and then every 30 s per TTL minute, clamped to
    ///   60 s ..= 600 s.
    ///
    /// Neither waits for a sweep that is already running: that sweep does
    /// the work (including the first full orphan scan if no sweep has done
    /// it yet), and the timer's next tick comes a full period later.
    pub fn start_background_tasks(self: &Arc<Self>) {
        use tokio::sync::broadcast::error::RecvError;

        let mut removals = self.sessions.subscribe_removals();
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            loop {
                let event = removals.recv().await;
                let Some(pm) = weak.upgrade() else { break };
                match event {
                    Ok(id) => {
                        if let Err(e) = pm.db.delete_session(&id).await {
                            tracing::warn!(session_id = %id, error = %e, "Failed to delete the rows of a removed session");
                        }
                    }
                    Err(RecvError::Lagged(missed)) => {
                        tracing::warn!(
                            missed,
                            "Session removal listener fell behind; sweeping the store"
                        );
                        pm.background_sweep().await;
                    }
                    Err(RecvError::Closed) => break,
                }
            }
        });

        let weak = Arc::downgrade(self);
        let period = sweep_period(self.sessions.ttl_minutes());
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(period);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let Some(pm) = weak.upgrade() else { break };
                pm.background_sweep().await;
            }
        });
    }

    // ==================== Tool Call Operations ====================

    /// Get tool calls for a conversation.
    pub async fn get_tool_calls_for_conversation(
        &self,
        conversation_id: &str,
    ) -> Result<Vec<crate::db::ToolCall>, PersistentSessionError> {
        Ok(self
            .db
            .get_tool_calls_for_conversation(conversation_id)
            .await?)
    }

    /// Get tool calls for a specific message.
    pub async fn get_tool_calls_for_message(
        &self,
        message_id: &str,
    ) -> Result<Vec<crate::db::ToolCall>, PersistentSessionError> {
        Ok(self.db.get_tool_calls_for_message(message_id).await?)
    }

    // ==================== Dataset Meta Operations ====================

    /// Get all dataset metadata for a session.
    pub async fn get_datasets_for_session(
        &self,
        session_id: &str,
    ) -> Result<Vec<crate::db::DatasetMeta>, PersistentSessionError> {
        Ok(self.db.get_datasets_for_session(session_id).await?)
    }

    /// Save dataset metadata.
    pub async fn save_dataset_meta(
        &self,
        meta: &crate::db::DatasetMeta,
    ) -> Result<crate::db::DatasetMeta, PersistentSessionError> {
        Ok(self.db.save_dataset_meta(meta).await?)
    }

    /// The metadata step of a dataset reload: the live session (adopted if
    /// necessary) and the stored datasets it does not hold now, split into
    /// those with a source path and those without (skipped).
    ///
    /// Loading is a separate step, [`load_reload_source`] and then
    /// [`insert_reloaded_dataset`] for each source, which the HTTP route runs
    /// under the tool governor (admission, permits, deadline, the
    /// `load_file_bytes` check on each source file and the dataset quotas,
    /// a parquet file's before it is decoded), so a reload is bounded like a
    /// tool call.
    pub async fn reload_plan(
        &self,
        session_id: &str,
    ) -> Result<ReloadPlan, PersistentSessionError> {
        let session = self.get_session(session_id).await?;
        let metas = self.db.get_datasets_for_session(session_id).await?;
        // The datasets the session holds now need no reload, and reloading
        // one would replace what the session holds with the file.
        let held: std::collections::HashSet<String> =
            session.datasets.read().await.keys().cloned().collect();
        let mut plan = ReloadPlan {
            session,
            sources: Vec::new(),
            skipped: Vec::new(),
        };
        for meta in metas.into_iter().filter(|m| !held.contains(&m.name)) {
            let made_in_session = meta.made_in_session();
            match meta.source_path {
                Some(source_path) => plan.sources.push(ReloadSource {
                    name: meta.name,
                    source_path,
                    na_strings: meta.na_strings,
                    value_labels: meta.value_labels,
                }),
                // A dataset a tool generated or derived in the session: no
                // file holds it.
                None if made_in_session => plan.skipped.push(ReloadSkip {
                    name: meta.name,
                    reason: RELOAD_MADE_IN_SESSION.to_string(),
                }),
                // e.g. uploaded datasets without a file path
                None => plan.skipped.push(ReloadSkip {
                    name: meta.name,
                    reason: RELOAD_NO_SOURCE.to_string(),
                }),
            }
        }
        Ok(plan)
    }
}

/// What a dataset reload works through (see
/// [`PersistentSessionManager::reload_plan`]).
#[derive(Debug)]
pub struct ReloadPlan {
    /// The live session the datasets go into.
    pub session: Arc<Session>,
    /// The stored datasets with a source path, newest first.
    pub sources: Vec<ReloadSource>,
    /// The stored datasets without one.
    pub skipped: Vec<ReloadSkip>,
}

/// A stored dataset to reload.
#[derive(Debug, Clone)]
pub struct ReloadSource {
    /// Dataset name
    pub name: String,
    /// The stored source path (the caller's own input)
    pub source_path: String,
    /// The `na_strings` the dataset was loaded with; `None` reads the file with the
    /// loader's default markers.
    pub na_strings: Option<Vec<String>>,
    /// The `value_labels` a Stata file was loaded with (`"codes"`, `"text"`); `None`
    /// reads labelled columns as their codes.
    pub value_labels: Option<String>,
}

/// The load step of a dataset reload: validate `source.source_path` through
/// the path jail, check the file before any parsing as `load_dataset` does
/// (its size against the `load_file_bytes` budget, then a parquet file's
/// footer and decoded size), and load the file as `load_dataset` did, with
/// the `na_strings` and `value_labels` it was loaded with. It blocks, and runs the async part of the parquet check on
/// `handle`; run it on the blocking pool inside the session's path-jail
/// scope and under the server's request limits (`ToolGovernor::run_blocking`
/// does all three). The error is a fixed text, the budget refusal with the file's
/// size and the limit, the quota refusal `load_dataset` gives, or
/// `the file could not be loaded: <reason>` for a parquet file the check
/// will not read; none holds a server path. The details are logged at debug
/// level, the budget and quota refusals at info level.
///
/// The decoded-size check is `load_dataset`'s (`session::admit_dataset`):
/// this function installs `quotas` for `session` on this thread, as a tool
/// call installs its own, and the check refuses, before decoding it, a
/// parquet file whose dataset would take the session or the server past
/// them, so a file replaced at a stored path since it was loaded cannot
/// decode more than `load_dataset` would admit. What the check admits stays
/// reserved against the server's total until the caller drops the returned
/// guard: hold it until [`insert_reloaded_dataset`] has inserted the
/// dataset or refused it, and drop it on this thread and before the next
/// source is loaded: dropping a guard restores the admission installed
/// before it, so guards must drop in the reverse order they were taken
/// (`reload_sources` drops each before the next load). With no quotas
/// (`DatasetQuotas::default()`) there is no guard and only the footer is
/// checked. Other formats are charged only once decoded, by
/// [`insert_reloaded_dataset`].
pub(crate) fn load_reload_source(
    handle: &tokio::runtime::Handle,
    source: &ReloadSource,
    quotas: DatasetQuotas,
    session: &Arc<Session>,
    sessions: &Arc<SessionManager>,
) -> Result<(p2a_core::data::Dataset, Option<AdmissionGuard>), String> {
    let name = &source.name;
    let path = crate::path_jail::validate_data_path(&source.source_path).map_err(|e| {
        tracing::debug!(dataset = %name, error = %e, "Reload path rejected by the path jail");
        RELOAD_OUTSIDE_JAIL.to_string()
    })?;
    {
        use crate::tools::handlers::data::{FileSizeRefusal, check_file_size};
        match check_file_size(&path, RELOAD_LABEL) {
            Ok(_) => {}
            Err(FileSizeRefusal::Unreadable(e)) => {
                tracing::debug!(dataset = %name, error = %e, "Failed to read a reload source's size");
                return Err(RELOAD_LOAD_FAILED.to_string());
            }
            Err(FileSizeRefusal::OverLimit(v)) => {
                tracing::info!(
                    tool = RELOAD_LABEL,
                    dataset = %name,
                    override_key = v.override_key,
                    requested = %v.requested,
                    limit = %v.limit,
                    "request refused by a named budget"
                );
                return Err(format!(
                    "the file needs {} (load_file_bytes), which exceeds this server's limit of {}",
                    v.requested, v.limit
                ));
            }
        }
    }
    // The check before a parquet file is decoded reads the quotas from this
    // thread; on an early return the guard drops here, on this thread, and
    // releases what the check reserved.
    let admission = quotas.install(session, sessions);
    match handle.block_on(admit_parquet(&path, name)) {
        Ok(()) => {}
        Err(NotAdmitted::Quota(refusal)) => {
            // The refusal names the sizes and the limit, never a path.
            tracing::info!(
                tool = RELOAD_LABEL,
                dataset = %name,
                refusal = %refusal.message,
                "reload source refused by the dataset quotas before decoding"
            );
            return Err(refusal.message.into_owned());
        }
        Err(NotAdmitted::Unread(reason)) => {
            tracing::debug!(dataset = %name, %reason, "Reload source not read");
            return Err(format!("{RELOAD_LOAD_FAILED}: {reason}"));
        }
    }
    // The dataset's own missing-value markers and value labels, as
    // load_dataset read it. A stored option that no longer parses reads codes.
    let value_labels = source
        .value_labels
        .as_deref()
        .and_then(|v| v.parse::<p2a_core::data::ValueLabels>().ok())
        .unwrap_or_default();
    let loaded = crate::tools::handlers::data::load_dataset_file(
        &path,
        source.na_strings.as_deref(),
        value_labels,
    );
    let (dataset, _, _) = loaded.map_err(|e| {
        tracing::debug!(dataset = %name, error = %e, "Failed to reload dataset");
        RELOAD_LOAD_FAILED.to_string()
    })?;
    Ok((dataset, admission))
}

/// The in-memory dataset quotas a reload keeps (the governor's
/// `session_data_bytes` and `total_data_bytes`); `None` is unlimited.
#[derive(Debug, Clone, Copy, Default)]
pub struct DatasetQuotas {
    /// Dataset bytes one session may hold.
    pub per_session: Option<u64>,
    /// Dataset bytes all sessions together may hold.
    pub total: Option<u64>,
}

impl DatasetQuotas {
    /// Install these quotas on this thread for the check a reload makes
    /// before it decodes a file of `session`, as a tool call installs its
    /// own; `None` when there are none. [`load_reload_source`] installs
    /// them and hands the guard to its caller, who holds it until the
    /// file's dataset is inserted or refused ([`insert_reloaded_dataset`])
    /// and drops it on this thread: dropping it releases what the check
    /// reserved against the total.
    #[must_use = "dropping the guard uninstalls the quotas the pre-decode check reads"]
    fn install(
        &self,
        session: &Arc<Session>,
        sessions: &Arc<SessionManager>,
    ) -> Option<AdmissionGuard> {
        (self.per_session.is_some() || self.total.is_some()).then(|| {
            DatasetAdmission::install(
                self.per_session,
                self.total,
                Arc::clone(session),
                Arc::clone(sessions),
            )
        })
    }
}

/// Insert a reloaded `dataset` as `name` into `session` unless it would push
/// the session past `quotas.per_session` or all sessions past
/// `quotas.total` (their cached charges). The session is charged its
/// datasets with this one in place of any dataset of the same name, plus
/// its cleaning sessions and spatial weights, which both quotas count too
/// (`Session::other_state_bytes`). A refusal names the size the session
/// would reach and the limit in the words of a tool call's quota refusal
/// (`session::QuotaShortfall`); the figure includes the session's cleaning
/// sessions and spatial weights and, for the total, every other session's
/// charge. It holds no server path.
///
/// Call it while holding the session's governor permit: the quota rollback
/// of a tool call assumes one change of a session's datasets at a time.
pub async fn insert_reloaded_dataset(
    session: &Session,
    sessions: &SessionManager,
    name: String,
    dataset: p2a_core::data::Dataset,
    quotas: DatasetQuotas,
) -> Result<(), String> {
    // Read before taking the session's dataset lock: the total takes the
    // registry's lock, which is never awaited under a dataset lock.
    let others = match quotas.total {
        Some(_) => sessions
            .total_data_bytes()
            .await
            .saturating_sub(session.data_bytes()),
        None => 0,
    };
    // The session's cleaning sessions and spatial weights, read before the
    // dataset lock too, so that no two of the session's maps are locked at
    // once.
    let other_state = session.other_state_bytes().await;
    let mut datasets = session.datasets.write().await;
    // The session's charge with this dataset in place of any of its name.
    let after = crate::session::datasets_bytes_of(
        datasets
            .iter()
            .filter(|(held, _)| **held != name)
            .map(|(held, d)| (held.as_str(), d))
            .chain(std::iter::once((name.as_str(), &dataset))),
    )
    .saturating_add(other_state);
    if let Some(limit) = quotas.per_session
        && after > limit
    {
        return Err(format!(
            "this session's data (datasets, cleaning-session checkpoints and spatial \
             weights) would use {} (limit {} per session)",
            fmt_bytes(after),
            fmt_bytes(limit)
        ));
    }
    let total = others.saturating_add(after);
    if let Some(limit) = quotas.total
        && total > limit
    {
        return Err(format!(
            "the server's memory for session data would reach {} (limit {})",
            fmt_bytes(total),
            fmt_bytes(limit)
        ));
    }
    tracing::info!(dataset = %name, "Reloaded dataset from file");
    datasets.insert(name, dataset);
    drop(datasets);
    session.refresh_data_bytes().await;
    Ok(())
}

/// The answer for a conversation or message the caller does not own; the
/// same whether it exists or not.
const CONVERSATION_NOT_FOUND: &str = "Conversation not found";
const MESSAGE_NOT_FOUND: &str = "Message not found";

/// The name a reload goes by: the label of its governed call and of the span
/// it runs in, and the tool its budget checks and their log lines name. The
/// HTTP route passes this constant, so the names cannot drift apart.
pub const RELOAD_LABEL: &str = "reload_session_datasets";

/// Reload texts. They are fixed so that no server path reaches a caller.
const RELOAD_NO_SOURCE: &str = "no source path stored";
const RELOAD_MADE_IN_SESSION: &str =
    "made in the session by a tool, not loaded from a file; run that step again to rebuild it";
const RELOAD_OUTSIDE_JAIL: &str = "path is not inside this session's data directory";
const RELOAD_LOAD_FAILED: &str = "the file could not be loaded";

/// What one [`PersistentSessionManager::sweep`] did.
#[derive(Debug, Default, Clone, Copy)]
pub struct SweepStats {
    /// Live sessions whose row got their `last_accessed`.
    pub refreshed: usize,
    /// Sessions past the TTL, not live, whose rows were deleted.
    pub expired_deleted: usize,
    /// Sessions that left the registry while the sweep wrote their missing
    /// row; that row was deleted again.
    pub departed_deleted: usize,
    /// Orphaned rows deleted.
    pub orphans_deleted: usize,
}

/// How often the background sweep runs: 30 s per TTL minute, clamped to
/// 60 s ..= 600 s.
fn sweep_period(ttl_minutes: u64) -> std::time::Duration {
    std::time::Duration::from_secs(ttl_minutes.saturating_mul(30).clamp(60, 600))
}

/// Refuse a database path inside the path-jail root, where file tools can
/// write (and so corrupt the store).
///
/// A relative `db_path` is taken against the current directory. Its deepest
/// existing ancestor is canonicalised (resolving symlinks) and the rest is
/// appended with `..` and `.` resolved lexically, so a path that does not
/// exist yet is judged by where it would be created. `data_root` is
/// canonicalised when it exists. The error is an operator startup message
/// and names both paths.
pub fn check_db_path_outside_data_root(
    db_path: &std::path::Path,
    data_root: &std::path::Path,
) -> Result<(), String> {
    use std::path::{Component, PathBuf};

    let absolute = if db_path.is_absolute() {
        db_path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("cannot resolve P2A_DB_PATH against the current directory: {e}"))?
            .join(db_path)
    };
    // Split into the deepest existing ancestor and the components below it.
    let mut base = absolute.as_path();
    let mut rest = Vec::new();
    let mut resolved = loop {
        if let Ok(canonical) = base.canonicalize() {
            break canonical;
        }
        match (base.parent(), base.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(Component::Normal(name));
                base = parent;
            }
            // `..` or `.` as the last component of a missing path.
            (Some(parent), None) => {
                rest.push(base.components().next_back().unwrap_or(Component::CurDir));
                base = parent;
            }
            (None, _) => break PathBuf::from(base),
        }
    };
    for component in rest.into_iter().rev() {
        match component {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::CurDir => {}
            other => resolved.push(other.as_os_str()),
        }
    }
    let root = data_root
        .canonicalize()
        .unwrap_or_else(|_| data_root.to_path_buf());
    if resolved.starts_with(&root) {
        return Err(format!(
            "P2A_DB_PATH ({}) is inside the data root ({}); file tools can write there. Put \
             the database outside P2A_DATA_ROOT, e.g. /var/lib/p2a/db",
            db_path.display(),
            root.display()
        ));
    }
    Ok(())
}

/// Result of reloading session datasets.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ReloadResult {
    /// Names of successfully reloaded datasets
    pub succeeded: Vec<String>,
    /// Datasets that failed to reload
    pub failed: Vec<ReloadFailure>,
    /// Datasets that were skipped
    pub skipped: Vec<ReloadSkip>,
}

/// A dataset that failed to reload.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReloadFailure {
    /// Dataset name
    pub name: String,
    /// Original source path
    pub source_path: String,
    /// Error message
    pub error: String,
}

/// A dataset that was skipped during reload.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReloadSkip {
    /// Dataset name
    pub name: String,
    /// Reason for skipping
    pub reason: String,
}

/// Errors from persistent session management.
#[derive(Debug, thiserror::Error)]
pub enum PersistentSessionError {
    #[error("Session error: {0}")]
    Session(#[from] SessionError),

    #[cfg(feature = "db")]
    #[error("Database error: {0}")]
    Database(#[from] DbError),
}

#[cfg(test)]
#[cfg(feature = "db")]
mod tests {
    use super::*;
    use crate::config::SessionConfig;
    use crate::db::tests::Logs;

    fn registry(ttl_minutes: u64) -> Arc<SessionManager> {
        Arc::new(SessionManager::new(SessionConfig {
            ttl_minutes,
            max_sessions: 100,
            evict_idle_minutes: None,
        }))
    }

    async fn manager() -> PersistentSessionManager {
        PersistentSessionManager::new(None, registry(60), PersistenceLimits::default())
            .await
            .expect("Failed to create manager")
    }

    /// Two managers over one store with separate live registries: the second
    /// one sees the store as a restarted server would.
    async fn restarted_pair() -> (
        DbConnection,
        PersistentSessionManager,
        PersistentSessionManager,
        Arc<SessionManager>,
    ) {
        let db = DbConnection::connect_memory().await.unwrap();
        let pm1 = PersistentSessionManager::from_connection(
            db.clone(),
            registry(60),
            PersistenceLimits::default(),
        );
        let sm2 = registry(60);
        let pm2 = PersistentSessionManager::from_connection(
            db.clone(),
            sm2.clone(),
            PersistenceLimits::default(),
        );
        (db, pm1, pm2, sm2)
    }

    #[tokio::test]
    async fn adopts_db_session_within_ttl_after_restart() {
        let (_db, pm1, pm2, sm2) = restarted_pair().await;
        let sid = pm1.create_session(Some("u1".into())).await.unwrap();
        pm1.create_conversation(&sid, "kept").await.unwrap();

        let adopted = pm2.get_session(&sid).await.unwrap();
        assert!(Arc::ptr_eq(&adopted, &sm2.get_session(&sid).await.unwrap()));
        assert_eq!(adopted.user_id.as_deref(), Some("u1"));
        assert_eq!(pm2.list_conversations(&sid).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn stale_db_session_is_expired_not_deleted() {
        let (db, pm1, pm2, _sm2) = restarted_pair().await;
        let sid = pm1.create_session(None).await.unwrap();
        let conv = pm1.create_conversation(&sid, "kept").await.unwrap();
        db.set_session_last_accessed(&sid, chrono::Utc::now() - chrono::Duration::hours(2))
            .await
            .unwrap();

        assert!(matches!(
            pm2.get_session(&sid).await,
            Err(PersistentSessionError::Session(SessionError::Expired))
        ));
        assert!(db.get_session(&sid).await.unwrap().is_some());
        assert!(db.get_conversation(&conv.id_string()).await.is_ok());
    }

    #[tokio::test]
    async fn read_path_never_deletes() {
        let pm = manager().await;
        let sid = pm.create_session(None).await.unwrap();
        let conv = pm.create_conversation(&sid, "kept").await.unwrap();
        pm.add_message(&conv.id_string(), "user", "hello")
            .await
            .unwrap();
        let live = pm.sessions().get_session(&sid).await.unwrap();
        *live.last_accessed.write().await = chrono::Utc::now() - chrono::Duration::minutes(65);

        assert!(matches!(
            pm.get_session(&sid).await,
            Err(PersistentSessionError::Session(SessionError::Expired))
        ));
        assert!(pm.db().get_session(&sid).await.unwrap().is_some());
        assert_eq!(
            pm.db().get_messages(&conv.id_string()).await.unwrap().len(),
            1
        );
    }

    #[tokio::test]
    async fn non_session_ids_are_not_looked_up_or_adopted() {
        let pm = manager().await;
        for id in ["random-xyz-1", "", "../x"] {
            assert!(matches!(
                pm.get_session(id).await,
                Err(PersistentSessionError::Session(SessionError::NotFound))
            ));
        }
        assert_eq!(pm.sessions().session_count().await, 0);
    }

    #[tokio::test]
    async fn delete_session_ends_the_live_session_and_its_rows() {
        let pm = manager().await;
        let sid = pm.create_session(None).await.unwrap();
        let conv = pm.create_conversation(&sid, "gone").await.unwrap();
        pm.delete_session(&sid).await.unwrap();
        assert!(matches!(
            pm.sessions().get_session(&sid).await,
            Err(SessionError::NotFound)
        ));
        assert!(pm.db().get_session(&sid).await.unwrap().is_none());
        assert!(pm.db().get_conversation(&conv.id_string()).await.is_err());
        assert!(matches!(
            pm.delete_session(&sid).await,
            Err(PersistentSessionError::Session(SessionError::NotFound))
        ));
    }

    #[tokio::test]
    async fn authorize_hides_foreign_and_missing_objects() {
        let pm = manager().await;
        let s1 = pm.create_session(None).await.unwrap();
        let s2 = pm.create_session(None).await.unwrap();
        let conv = pm.create_conversation(&s1, "mine").await.unwrap();
        let msg = pm
            .add_message(&conv.id_string(), "user", "private")
            .await
            .unwrap();
        let (c, m) = (conv.id_string(), msg.id_string());

        assert!(pm.authorize_conversation(&s1, &c).await.is_ok());
        assert!(pm.authorize_message(&s1, &m).await.is_ok());
        let text = |r: Result<(), PersistentSessionError>| match r {
            Err(PersistentSessionError::Database(DbError::NotFound(t))) => t,
            other => panic!("expected NotFound, got {other:?}"),
        };
        let foreign = text(pm.authorize_conversation(&s2, &c).await.map(|_| ()));
        let missing = text(
            pm.authorize_conversation(&s2, "no-such-id")
                .await
                .map(|_| ()),
        );
        assert_eq!(foreign, missing);
        assert!(!foreign.contains(&c));
        let foreign = text(pm.authorize_message(&s2, &m).await.map(|_| ()));
        let missing = text(pm.authorize_message(&s2, "no-such-id").await.map(|_| ()));
        assert_eq!(foreign, missing);
        // A caller that is not live is a session error, not an object error.
        assert!(matches!(
            pm.authorize_conversation("random-xyz-1", &c).await,
            Err(PersistentSessionError::Session(SessionError::NotFound))
        ));
    }

    #[tokio::test]
    async fn settings_rows_only_for_live_sessions() {
        let pm = manager().await;
        assert!(matches!(
            pm.get_settings("random-xyz-1").await,
            Err(PersistentSessionError::Session(SessionError::NotFound))
        ));
        assert!(
            pm.patch_settings("random-xyz-1", None, Some("m"), None, None)
                .await
                .is_err()
        );
        let row: Option<Settings> = pm
            .db()
            .db()
            .select(("settings", "random-xyz-1"))
            .await
            .unwrap();
        assert!(row.is_none());
        // A live session can patch before it ever read its settings.
        let sid = pm.create_session(None).await.unwrap();
        let patched = pm
            .patch_settings(&sid, None, Some("m"), None, None)
            .await
            .unwrap();
        assert_eq!(patched.model, "m");
    }

    /// Poll `f` until it returns true, up to 250 x 20 ms. No timing assertion.
    async fn wait_until<F, Fut>(f: F) -> bool
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        for _ in 0..250 {
            if f().await {
                return true;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        false
    }

    /// A stored session row (with one conversation) that is not live.
    async fn stored_only(
        db: &DbConnection,
        last_accessed_ago: chrono::Duration,
    ) -> (String, String) {
        let sid = uuid::Uuid::new_v4().to_string();
        db.set_session_last_accessed(&sid, chrono::Utc::now() - last_accessed_ago)
            .await
            .unwrap();
        let conv = db.create_conversation(&sid, "stored").await.unwrap();
        (sid, conv.id_string())
    }

    #[tokio::test]
    async fn sweep_deletes_stale_non_live_rows() {
        let pm = manager().await;
        let (stale, stale_conv) = stored_only(pm.db(), chrono::Duration::hours(2)).await;
        let (recent, recent_conv) = stored_only(pm.db(), chrono::Duration::minutes(5)).await;

        let stats = pm.sweep().await.unwrap();
        assert_eq!(stats.expired_deleted, 1);
        assert!(pm.db().get_session(&stale).await.unwrap().is_none());
        assert!(pm.db().get_conversation(&stale_conv).await.is_err());
        // Within the TTL: kept, still adoptable after a restart.
        assert!(pm.db().get_session(&recent).await.unwrap().is_some());
        assert!(pm.db().get_conversation(&recent_conv).await.is_ok());
    }

    #[tokio::test]
    async fn sweep_keeps_and_refreshes_live_sessions() {
        let pm = manager().await;
        let sid = pm.create_session(None).await.unwrap();
        let conv = pm.create_conversation(&sid, "live").await.unwrap();
        pm.db()
            .set_session_last_accessed(&sid, chrono::Utc::now() - chrono::Duration::hours(2))
            .await
            .unwrap();

        let stats = pm.sweep().await.unwrap();
        assert_eq!((stats.refreshed, stats.expired_deleted), (1, 0));
        let row = pm.db().get_session(&sid).await.unwrap().expect("row kept");
        // The sweep writes the live value verbatim; read it without touching
        // the session, so the two agree to the store's precision.
        let (_, live) = pm
            .sessions()
            .live_last_accessed()
            .await
            .into_iter()
            .find(|(id, _)| *id == sid)
            .expect("still live");
        let drift = live.signed_duration_since(row.last_accessed_chrono());
        assert!(drift.num_milliseconds().abs() < 1, "{drift}");
        assert!(pm.db().get_conversation(&conv.id_string()).await.is_ok());
    }

    #[tokio::test]
    async fn sweep_removes_orphans() {
        let pm = manager().await;
        let db = pm.db();
        // A message whose conversation does not exist.
        let ghost = Message::user("ghost".into(), "orphan".into());
        let ghost_id = ghost.id_string();
        let _: Option<Message> = db
            .db()
            .create(ghost.id.clone())
            .content(ghost)
            .await
            .unwrap();
        // A tool call whose conversation does not exist.
        let ghost_call = crate::db::ToolCall::new(
            "ghost-message".into(),
            "ghost".into(),
            "regression_ols".into(),
            "{}".into(),
        );
        let ghost_call_id = ghost_call.id_string();
        let _: Option<crate::db::ToolCall> = db
            .db()
            .create(ghost_call.id.clone())
            .content(ghost_call)
            .await
            .unwrap();
        // Settings, dataset metadata and a conversation of a session without
        // a row.
        db.get_or_create_settings("no-row-session").await.unwrap();
        let meta = crate::db::DatasetMeta::new(
            "no-row-session".into(),
            "d".into(),
            "csv".into(),
            1,
            1,
            vec!["x".into()],
        );
        db.save_dataset_meta(&meta).await.unwrap();
        let orphan_conv = db.create_conversation("no-row-session", "t").await.unwrap();
        db.add_message(&orphan_conv.id_string(), "user", "x")
            .await
            .unwrap();
        // A live session's rows stay.
        let sid = pm.create_session(None).await.unwrap();
        let conv = pm.create_conversation(&sid, "kept").await.unwrap();
        pm.add_message(&conv.id_string(), "user", "kept")
            .await
            .unwrap();
        pm.get_settings(&sid).await.unwrap();

        let stats = pm.sweep().await.unwrap();
        // The ghost message and tool call, the settings, the dataset
        // metadata and the conversation (counted once with its message).
        assert_eq!(stats.orphans_deleted, 5, "{stats:?}");
        assert!(matches!(
            db.get_message(&ghost_id).await,
            Err(DbError::NotFound(_))
        ));
        assert!(matches!(
            db.get_tool_call(&ghost_call_id).await,
            Err(DbError::NotFound(_))
        ));
        assert!(
            db.get_datasets_for_session("no-row-session")
                .await
                .unwrap()
                .is_empty()
        );
        let row: Option<Settings> = db
            .db()
            .select(("settings", "no-row-session"))
            .await
            .unwrap();
        assert!(row.is_none());
        assert!(db.get_conversation(&orphan_conv.id_string()).await.is_err());
        assert!(
            db.get_messages(&orphan_conv.id_string())
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(db.get_messages(&conv.id_string()).await.unwrap().len(), 1);
        let row: Option<Settings> = db.db().select(("settings", sid.as_str())).await.unwrap();
        assert!(row.is_some());
        // A second sweep finds nothing left to do.
        assert_eq!(pm.sweep().await.unwrap().orphans_deleted, 0);
    }

    /// The first sweep scans every row for orphans; later ones only follow
    /// the conversations deleted since, so a periodic sweep does not read
    /// the whole store.
    #[tokio::test]
    async fn later_sweeps_follow_recent_deletes_only() {
        let pm = manager().await;
        let db = pm.db();
        let raw = |conversation: &str| {
            let m = Message::user(conversation.into(), "orphan".into());
            let db = db.clone();
            async move {
                let _: Option<Message> = db.db().create(m.id.clone()).content(m).await.unwrap();
            }
        };
        raw("from-before").await;
        assert_eq!(pm.sweep().await.unwrap().orphans_deleted, 1); // full
        raw("from-before-2").await;
        let sid = pm.create_session(None).await.unwrap();
        let conv = pm.create_conversation(&sid, "gone").await.unwrap();
        pm.delete_conversation(&conv.id_string()).await.unwrap();
        raw(&conv.id_string()).await; // a write that raced the delete
        assert_eq!(pm.sweep().await.unwrap().orphans_deleted, 1); // recent
        assert_eq!(db.get_messages("from-before-2").await.unwrap().len(), 1);
        assert!(db.get_messages(&conv.id_string()).await.unwrap().is_empty());
    }

    /// A session that leaves the registry after a sweep took its snapshot,
    /// and whose rows were deleted, gets no row back from the flush, so it
    /// cannot be adopted again.
    #[tokio::test]
    async fn sweep_flush_does_not_bring_back_a_deleted_session() {
        let pm = manager().await;
        let sid = pm.create_session(None).await.unwrap();
        let snapshot = pm.sessions().live_last_accessed().await;
        pm.delete_session(&sid).await.unwrap();

        let mut stats = SweepStats::default();
        pm.flush_last_accessed(snapshot, &mut stats).await.unwrap();
        assert!(pm.db().get_session(&sid).await.unwrap().is_none());
        assert!(matches!(
            pm.get_session(&sid).await,
            Err(PersistentSessionError::Session(SessionError::NotFound))
        ));
        assert_eq!(stats.refreshed, 0);
    }

    /// A live session without a row (its registration failed) gets one from
    /// the sweep, before the orphan step could delete its settings.
    #[tokio::test]
    async fn sweep_gives_a_live_session_without_a_row_one() {
        let pm = manager().await;
        let sid = pm.sessions().create_session(None).await.unwrap();
        pm.db().get_or_create_settings(&sid).await.unwrap();

        let stats = pm.sweep().await.unwrap();
        assert_eq!(stats.refreshed, 1, "{stats:?}");
        assert!(pm.db().get_session(&sid).await.unwrap().is_some());
        let row: Option<Settings> = pm
            .db()
            .db()
            .select(("settings", sid.as_str()))
            .await
            .unwrap();
        assert!(row.is_some());
    }

    /// Two sweeps never run at once: of two started together, one scans
    /// every row for orphans and the other, after it, finds nothing left.
    #[tokio::test]
    async fn concurrent_sweeps_take_turns() {
        let pm = manager().await;
        for i in 0..3 {
            let m = Message::user(format!("ghost-{i}"), "orphan".into());
            let _: Option<Message> = pm.db().db().create(m.id.clone()).content(m).await.unwrap();
        }
        let (a, b) = tokio::join!(pm.sweep(), pm.sweep());
        let (a, b) = (a.unwrap(), b.unwrap());
        assert_eq!(a.orphans_deleted + b.orphans_deleted, 3, "{a:?} / {b:?}");
        // The listener's catch-up sweep is skipped while one is running.
        let running = pm.sweep_lock.lock().await;
        assert!(pm.sweep_unless_running().await.is_none());
        drop(running);
        assert!(pm.sweep_unless_running().await.is_some_and(|r| r.is_ok()));
    }

    /// The background tasks' sweep (the timer's and the lagging listener's)
    /// does not queue behind a running sweep, which would rotate the memory
    /// of recently deleted conversations twice in a row: it skips at once.
    #[tokio::test]
    async fn background_sweeps_skip_while_one_runs() {
        let pm = manager().await;
        let ghost = Message::user("ghost".into(), "orphan".into());
        let ghost_id = ghost.id_string();
        let _: Option<Message> = pm
            .db()
            .db()
            .create(ghost.id.clone())
            .content(ghost)
            .await
            .unwrap();
        let running = pm.sweep_lock.lock().await;
        // Polled once: a sweep that waited for the lock held here would be
        // pending, and the test fails instead of hanging.
        let mut sweep = std::pin::pin!(pm.background_sweep());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(matches!(
            sweep.as_mut().poll(&mut cx),
            std::task::Poll::Ready(false)
        ));
        drop(running);
        assert!(pm.db().get_message(&ghost_id).await.is_ok()); // not swept
        assert!(pm.background_sweep().await);
        assert!(matches!(
            pm.db().get_message(&ghost_id).await,
            Err(DbError::NotFound(_))
        ));
    }

    /// A row the sweep wrote for a session that has left the registry since
    /// is deleted again; the row of a session that is still live is kept.
    #[tokio::test]
    async fn rows_written_for_departed_sessions_are_deleted() {
        let pm = manager().await;
        let live = pm.sessions().create_session(None).await.unwrap();
        let departed = uuid::Uuid::new_v4().to_string();
        for id in [&live, &departed] {
            pm.db()
                .set_session_last_accessed(id, chrono::Utc::now())
                .await
                .unwrap();
        }
        let mut stats = SweepStats::default();
        pm.delete_rows_unless_live(vec![live.clone(), departed.clone()], &mut stats)
            .await
            .unwrap();
        assert_eq!((stats.refreshed, stats.departed_deleted), (1, 1));
        assert!(pm.db().get_session(&live).await.unwrap().is_some());
        assert!(pm.db().get_session(&departed).await.unwrap().is_none());
    }

    /// A failed delete of one departed session's row does not stop the
    /// others: the later departed session keeps no adoptable row, and the
    /// error is reported.
    #[tokio::test]
    async fn a_failed_departed_delete_still_deletes_the_others() {
        let pm = manager().await;
        let (refused, departed) = (
            uuid::Uuid::new_v4().to_string(),
            uuid::Uuid::new_v4().to_string(),
        );
        for id in [&refused, &departed] {
            pm.db()
                .set_session_last_accessed(id, chrono::Utc::now())
                .await
                .unwrap();
        }
        // `refused`'s delete fails at its dataset metadata.
        let meta = crate::db::DatasetMeta::new(
            refused.clone(),
            "d".into(),
            "csv".into(),
            3,
            1,
            vec!["x".into()],
        );
        pm.db().save_dataset_meta(&meta).await.unwrap();
        pm.db()
            .db()
            .query(
                "DEFINE EVENT refuse_meta ON TABLE dataset_meta WHEN $event = 'DELETE' \
                 THEN { THROW 'refused' }",
            )
            .await
            .unwrap()
            .check()
            .unwrap();

        let mut stats = SweepStats::default();
        let checked = pm
            .delete_rows_unless_live(vec![refused.clone(), departed.clone()], &mut stats)
            .await;
        assert!(checked.is_err());
        assert_eq!((stats.refreshed, stats.departed_deleted), (0, 1));
        assert!(pm.db().get_session(&refused).await.unwrap().is_some());
        assert!(pm.db().get_session(&departed).await.unwrap().is_none());
    }

    /// When the sweep fails to write a missing row, the rows it wrote before
    /// still get the departure check: a session that left the registry after
    /// the live check keeps no adoptable row, and the write's error is
    /// reported.
    #[tokio::test]
    async fn a_failed_row_write_still_deletes_a_departed_sessions_row() {
        let pm = manager().await;
        // Both were live when the registry was read; `departed` has left it
        // since, and the row of `refused` (still live) cannot be written.
        let departed = uuid::Uuid::new_v4().to_string();
        let refused = pm.sessions().create_session(None).await.unwrap();
        pm.db()
            .db()
            .query(format!(
                "DEFINE EVENT refuse_row ON TABLE sessions \
                 WHEN $event = 'CREATE' AND $after.id = type::record('sessions', '{refused}') \
                 THEN {{ THROW 'refused' }}"
            ))
            .await
            .unwrap()
            .check()
            .unwrap();
        let live: std::collections::HashSet<SessionId> = [departed.clone(), refused.clone()].into();
        let now = chrono::Utc::now();
        let mut stats = SweepStats::default();
        let written = pm
            .write_missing_rows(
                vec![(departed.clone(), now), (refused.clone(), now)],
                &live,
                &mut stats,
            )
            .await;
        assert!(written.is_err());
        assert_eq!((stats.refreshed, stats.departed_deleted), (0, 1));
        assert!(pm.db().get_session(&departed).await.unwrap().is_none());
        assert!(pm.db().get_session(&refused).await.unwrap().is_none());
    }

    /// Make every delete of `session`'s dataset metadata fail inside the
    /// store, so that deleting the session's rows fails there.
    async fn refuse_rows_delete(db: &DbConnection, session: &str) {
        let meta = crate::db::DatasetMeta::new(
            session.to_string(),
            "d".into(),
            "csv".into(),
            3,
            1,
            vec!["x".into()],
        );
        db.save_dataset_meta(&meta).await.unwrap();
        db.db()
            .query(format!(
                "DEFINE EVENT refuse_meta_{tag} ON TABLE dataset_meta \
                 WHEN $event = 'DELETE' AND $before.session_id = '{session}' \
                 THEN {{ THROW 'refused' }}",
                tag = session.replace('-', "_")
            ))
            .await
            .unwrap()
            .check()
            .unwrap();
    }

    /// When a row write fails and the departure check's delete fails too,
    /// the logged delete failure names the session whose rows stay.
    #[tokio::test]
    async fn a_failed_departed_delete_after_a_failed_write_names_the_session() {
        let pm = manager().await;
        let departed = uuid::Uuid::new_v4().to_string();
        let refused = pm.sessions().create_session(None).await.unwrap();
        refuse_rows_delete(pm.db(), &departed).await;
        pm.db()
            .db()
            .query(format!(
                "DEFINE EVENT refuse_row ON TABLE sessions \
                 WHEN $event = 'CREATE' AND $after.id = type::record('sessions', '{refused}') \
                 THEN {{ THROW 'refused' }}"
            ))
            .await
            .unwrap()
            .check()
            .unwrap();
        let live: std::collections::HashSet<SessionId> = [departed.clone(), refused.clone()].into();
        let now = chrono::Utc::now();
        let mut stats = SweepStats::default();
        let logs = Logs::default();
        let written = {
            let _guard = tracing::subscriber::set_default(logs.subscriber());
            pm.write_missing_rows(
                vec![(departed.clone(), now), (refused.clone(), now)],
                &live,
                &mut stats,
            )
            .await
        };
        assert!(written.is_err());
        assert!(pm.db().get_session(&departed).await.unwrap().is_some());
        let text = logs.text();
        let line = text
            .lines()
            .find(|line| line.contains("departed session"))
            .unwrap_or_else(|| panic!("no warning: {text}"));
        assert!(line.contains(&format!("session_id={departed}")), "{line}");
    }

    /// A failed delete of one expired session's rows does not stop the
    /// sweep from deleting the other expired sessions' rows; the error is
    /// reported, and the failure is logged with the id of the session whose
    /// rows stay.
    #[tokio::test]
    async fn a_failed_expired_delete_still_deletes_the_others() {
        let pm = manager().await;
        let stale = chrono::Duration::hours(2);
        let (first, _) = stored_only(pm.db(), stale).await;
        let (second, second_conv) = stored_only(pm.db(), stale).await;
        // Whichever the store lists first fails, so the other comes after
        // the failure. This relies on the sweep's own listing coming back
        // in the same order as this one: the query has no ORDER BY, and the
        // store (kv-mem) lists rows in record-key order. If the orders ever
        // differed the test would still pass, but no longer prove that one
        // failure does not stop the deletes after it.
        let listed = pm
            .db()
            .session_ids_last_accessed_before(chrono::Utc::now())
            .await
            .unwrap();
        let (refused, other, other_conv) = if listed.first() == Some(&first) {
            (first, second, second_conv)
        } else {
            let first_conv = pm.db().list_conversations(&first).await.unwrap()[0].id_string();
            (second, first, first_conv)
        };
        refuse_rows_delete(pm.db(), &refused).await;

        let logs = Logs::default();
        let swept = {
            let _guard = tracing::subscriber::set_default(logs.subscriber());
            pm.sweep().await
        };
        assert!(swept.is_err());
        let text = logs.text();
        assert!(
            text.lines().any(|line| line.contains("expired session")
                && line.contains(&format!("session_id={refused}"))),
            "{text}"
        );
        assert!(pm.db().get_session(&refused).await.unwrap().is_some());
        assert!(pm.db().get_session(&other).await.unwrap().is_none());
        assert!(pm.db().get_conversation(&other_conv).await.is_err());
    }

    #[tokio::test]
    async fn removal_notification_deletes_rows() {
        let pm = Arc::new(manager().await);
        pm.start_background_tasks();
        let sid = pm.create_session(None).await.unwrap();
        let conv = pm.create_conversation(&sid, "gone").await.unwrap();
        pm.get_settings(&sid).await.unwrap();

        pm.sessions().delete_session(&sid).await.unwrap();
        let (db, c) = (pm.db().clone(), conv.id_string());
        assert!(
            wait_until(|| {
                let (db, sid, c) = (db.clone(), sid.clone(), c.clone());
                async move {
                    db.get_session(&sid).await.unwrap().is_none()
                        && db.get_conversation(&c).await.is_err()
                }
            })
            .await,
            "the removed session's rows were not deleted"
        );
    }

    #[test]
    fn db_path_inside_the_data_root_is_refused() {
        let root_dir = tempfile::tempdir().unwrap();
        let r = root_dir.path().canonicalize().unwrap();
        for inside in [r.join("db"), r.clone(), r.join("a/../db"), r.join("./x/db")] {
            let err = check_db_path_outside_data_root(&inside, &r).unwrap_err();
            assert!(
                err.contains("P2A_DB_PATH") && err.contains("data root"),
                "{err}"
            );
        }
        let other = tempfile::tempdir().unwrap();
        for outside in [other.path().join("db"), r.join("../p2a-outside-db")] {
            assert!(
                check_db_path_outside_data_root(&outside, &r).is_ok(),
                "{}",
                outside.display()
            );
        }
        // A symlink outside the root that points into it does not hide the
        // path the store would really be created at.
        #[cfg(unix)]
        {
            let link = other.path().join("link-into-root");
            std::os::unix::fs::symlink(&r, &link).unwrap();
            assert!(check_db_path_outside_data_root(&link.join("db"), &r).is_err());
        }
    }

    /// A reload leaves out the datasets the session holds now: they are
    /// neither loaded again nor reported as skipped.
    #[tokio::test]
    async fn the_reload_plan_leaves_out_the_datasets_the_session_holds() {
        use polars::prelude::*;
        let pm = manager().await;
        let id = pm.sessions().create_session(None).await.unwrap();
        let session = pm.sessions().get_session(&id).await.unwrap();
        let meta = |name: &str, source: Option<&str>| {
            let mut m = crate::db::DatasetMeta::new(
                id.clone(),
                name.into(),
                "csv".into(),
                2,
                1,
                vec!["x".into()],
            );
            m.source_path = source.map(String::from);
            m
        };
        for m in [
            meta("held_upload", None),
            meta("held_file", Some("held.csv")),
            meta("gone_upload", None),
            meta("gone_file", Some("gone.csv")),
        ] {
            pm.db().save_dataset_meta(&m).await.unwrap();
        }
        for name in ["held_upload", "held_file"] {
            let d = p2a_core::data::Dataset::new(df! {"x" => [1.0, 2.0]}.unwrap());
            session.datasets.write().await.insert(name.to_string(), d);
        }

        let plan = pm.reload_plan(&id).await.unwrap();
        let sources: Vec<_> = plan.sources.iter().map(|s| s.name.as_str()).collect();
        let skipped: Vec<_> = plan.skipped.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(sources, ["gone_file"]);
        assert_eq!(skipped, ["gone_upload"]);
    }

    /// A reloaded dataset goes in only within the per-session and the total
    /// dataset quotas; one replacing a dataset of the same name counts only
    /// the difference.
    #[tokio::test]
    async fn reloaded_datasets_respect_both_quotas() {
        fn ds(n: usize, offset: f64) -> p2a_core::data::Dataset {
            use polars::prelude::*;
            p2a_core::data::Dataset::new(
                df! {"x" => (0..n).map(|i| i as f64 * 1.5 + offset).collect::<Vec<_>>()}.unwrap(),
            )
        }
        async fn put(
            s: &Session,
            sm: &SessionManager,
            name: &str,
            offset: f64,
            quotas: DatasetQuotas,
        ) -> Result<(), String> {
            insert_reloaded_dataset(s, sm, name.to_string(), ds(1000, offset), quotas).await
        }

        // What one of these datasets is charged; the names x, y and z have
        // the same length, so each is charged the same.
        let one = crate::session::datasets_bytes_of([("x", &ds(1000, 0.25))]);
        let sm = registry(60);
        let a = sm
            .get_session(&sm.create_session(None).await.unwrap())
            .await
            .unwrap();
        let b = sm
            .get_session(&sm.create_session(None).await.unwrap())
            .await
            .unwrap();
        let q = DatasetQuotas {
            per_session: Some(2 * one),
            total: Some(3 * one),
        };

        assert_eq!(put(&a, &sm, "x", 0.1, q).await, Ok(()));
        assert_eq!(put(&a, &sm, "y", 0.2, q).await, Ok(()));
        // The refusals name the size the datasets would reach and the limit.
        let refused = put(&a, &sm, "z", 0.3, q).await.unwrap_err();
        let (three, two) = (fmt_bytes(3 * one), fmt_bytes(2 * one));
        assert!(three.ends_with(" KiB"), "{three}");
        assert!(
            refused.contains(&format!(
                "this session's data (datasets, cleaning-session checkpoints and spatial \
                 weights) would use {three} (limit {two} per session)"
            )),
            "{refused}"
        );
        assert_eq!(put(&a, &sm, "x", 0.4, q).await, Ok(())); // replaces x
        assert_eq!(a.data_bytes(), 2 * one);
        assert_eq!(put(&b, &sm, "x", 0.5, q).await, Ok(()));
        let refused = put(&b, &sm, "y", 0.6, q).await.unwrap_err();
        let four = fmt_bytes(4 * one);
        assert!(
            refused.contains(&format!(
                "the server's memory for session data would reach {four} (limit {three})"
            )),
            "{refused}"
        );
        assert_eq!(sm.total_data_bytes().await, 3 * one);
        assert!(!a.datasets.read().await.contains_key("z"));
        assert!(!b.datasets.read().await.contains_key("y"));
        // Without quotas nothing is refused.
        let open = DatasetQuotas::default();
        let big = insert_reloaded_dataset(&b, &sm, "big".into(), ds(10_000, 0.7), open).await;
        assert_eq!(big, Ok(()));
    }

    /// A reloaded dataset is checked next to the session's spatial weights
    /// and cleaning sessions, which both quotas count: a reload that would
    /// fit next to the datasets alone is refused.
    #[tokio::test]
    async fn reloaded_datasets_count_the_sessions_weights_and_cleaning() {
        use crate::session::test_fixtures::{cleaning_fixture, spatial_coords};
        use p2a_core::data::CleaningSession;
        fn ds() -> p2a_core::data::Dataset {
            use polars::prelude::*;
            p2a_core::data::Dataset::new(
                df! {"x" => (0..1000).map(|i| i as f64 * 1.5 + 0.1).collect::<Vec<_>>()}.unwrap(),
            )
        }
        let one = crate::session::datasets_bytes_of([("x", &ds())]);
        let sm = registry(60);
        let s = sm
            .get_session(&sm.create_session(None).await.unwrap())
            .await
            .unwrap();
        // k = 4 weights over 40 points under "w4": 24 x 160 + 72 x 40 + 2.
        let w4 = p2a_core::SpatialWeights::from_neighbors(
            &p2a_core::Neighbors::from_knn(&spatial_coords(), 4),
            p2a_core::WeightStyle::RowStd,
        );
        s.spatial_weights.write().await.insert("w4".into(), w4);
        assert_eq!(s.refresh_data_bytes().await, 6_722);
        let per_session = DatasetQuotas {
            per_session: Some(one + 1_000),
            total: None,
        };
        let total = DatasetQuotas {
            per_session: None,
            total: Some(one + 1_000),
        };

        // Pre-fix both went in: the check summed the datasets only.
        let refused = insert_reloaded_dataset(&s, &sm, "x".into(), ds(), per_session)
            .await
            .unwrap_err();
        let reached = fmt_bytes(one + 6_722);
        assert!(
            refused.contains(&format!(
                "this session's data (datasets, cleaning-session checkpoints and spatial \
                 weights) would use {reached} (limit "
            )),
            "{refused}"
        );
        let refused = insert_reloaded_dataset(&s, &sm, "x".into(), ds(), total)
            .await
            .unwrap_err();
        assert!(
            refused.contains(&format!(
                "the server's memory for session data would reach {reached} (limit "
            )),
            "{refused}"
        );
        assert!(s.datasets.read().await.is_empty());

        // A cleaning session counts as the weights do.
        s.spatial_weights.write().await.clear();
        s.cleaning_sessions.write().await.insert(
            "c1".into(),
            Arc::new(CleaningSession::new(cleaning_fixture(), "cl")),
        );
        s.refresh_data_bytes().await;
        assert!(s.data_bytes() > 1_000, "{}", s.data_bytes());
        for quotas in [per_session, total] {
            let refused = insert_reloaded_dataset(&s, &sm, "x".into(), ds(), quotas).await;
            assert!(refused.is_err(), "{quotas:?}");
        }

        // With neither, the dataset fits both quotas.
        s.cleaning_sessions.write().await.clear();
        s.refresh_data_bytes().await;
        let both = DatasetQuotas {
            per_session: Some(one + 1_000),
            total: Some(one + 1_000),
        };
        assert_eq!(
            insert_reloaded_dataset(&s, &sm, "x".into(), ds(), both).await,
            Ok(())
        );
        assert_eq!(s.data_bytes(), one);
    }

    #[test]
    fn sweep_period_follows_the_ttl() {
        assert_eq!(sweep_period(1).as_secs(), 60);
        assert_eq!(sweep_period(10).as_secs(), 300);
        assert_eq!(sweep_period(60).as_secs(), 600);
        assert_eq!(sweep_period(u64::MAX).as_secs(), 600);
    }

    #[tokio::test]
    async fn test_create_session() {
        let manager = manager().await;

        let session_id = manager
            .create_session(None)
            .await
            .expect("Failed to create session");

        assert!(!session_id.is_empty());

        // Verify we can get the session
        let session = manager
            .get_session(&session_id)
            .await
            .expect("Failed to get session");
        assert_eq!(session.id, session_id);
    }

    #[tokio::test]
    async fn test_conversation_workflow() {
        let manager = manager().await;

        // Create session
        let session_id = manager
            .create_session(Some("test-user".to_string()))
            .await
            .expect("Failed to create session");

        // Create conversation
        let conv = manager
            .create_conversation(&session_id, "Test Chat")
            .await
            .expect("Failed to create conversation");

        assert_eq!(conv.title, "Test Chat");
        assert_eq!(conv.session_id, session_id);

        // Add messages
        let conv_id = conv.id_string();
        let _msg1 = manager
            .add_message(&conv_id, "user", "Hello!")
            .await
            .expect("Failed to add user message");

        let _msg2 = manager
            .add_message(&conv_id, "assistant", "Hi there!")
            .await
            .expect("Failed to add assistant message");

        // Get messages
        let messages = manager
            .get_messages(&conv_id)
            .await
            .expect("Failed to get messages");

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "Hello!");
        assert_eq!(messages[1].content, "Hi there!");

        // Get conversation with messages
        let full = manager
            .get_conversation_with_messages(&conv_id)
            .await
            .expect("Failed to get conversation with messages");

        assert_eq!(full.conversation.id_string(), conv_id);
        assert_eq!(full.messages.len(), 2);

        // Delete conversation
        manager
            .delete_conversation(&conv_id)
            .await
            .expect("Failed to delete conversation");

        // Verify deleted
        let result = manager.get_conversation(&conv_id).await;
        assert!(result.is_err());
    }
}
