use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;
use turso_core::storage::database::DatabaseFile;
use turso_core::{
    io::FileSyncType, Buffer, Completion, CompletionError, Database, DatabaseOpts, File, OpenFlags,
    OpenOptions, SqliteDialect, IO,
};

/// A `File` with a persistent (not one-shot) fixed write capacity: every
/// write whose end offset exceeds `capacity` fails, forever, like a
/// genuinely full fixed-size buffer. Unlike a one-shot fault, this means a
/// checkpoint backfill batch spanning both in-capacity and past-capacity
/// pages has *some* writes that keep succeeding and some that keep failing
/// — the torn-batch scenario this test targets.
struct FixedCapacityFile {
    inner: Arc<dyn File>,
    capacity: u64,
}

impl File for FixedCapacityFile {
    fn lock_file(&self, exclusive: bool) -> turso_core::Result<()> {
        self.inner.lock_file(exclusive)
    }
    fn unlock_file(&self) -> turso_core::Result<()> {
        self.inner.unlock_file()
    }
    fn pread(&self, pos: u64, c: Completion) -> turso_core::Result<Completion> {
        self.inner.pread(pos, c)
    }
    fn pwrite(
        &self,
        pos: u64,
        buffer: Arc<Buffer>,
        c: Completion,
    ) -> turso_core::Result<Completion> {
        if pos + buffer.len() as u64 > self.capacity {
            c.error(CompletionError::IOError(
                std::io::ErrorKind::Other,
                "fixed_capacity: write exceeds capacity",
            ));
            return Ok(c);
        }
        self.inner.pwrite(pos, buffer, c)
    }
    fn sync(&self, c: Completion, sync_type: FileSyncType) -> turso_core::Result<Completion> {
        self.inner.sync(c, sync_type)
    }
    fn truncate(&self, len: u64, c: Completion) -> turso_core::Result<Completion> {
        self.inner.truncate(len, c)
    }
    fn size(&self) -> turso_core::Result<u64> {
        self.inner.size()
    }
    // Deliberately NOT overriding `pwritev` — a checkpoint batch spanning
    // in-capacity and past-capacity pages goes through the default impl's
    // per-buffer decomposition, which is what exposes the ordering bug this
    // test targets (see below).
}

/// A checkpoint backfill batch that is only *partially* writable (some pages
/// fit the remaining capacity, some don't) must fail cleanly without
/// corrupting subsequent reads on the same connection.
///
/// This is a distinct bug from the plain hang/panic covered by
/// `pwritev_default_error_propagation.rs`: `WalFile`'s checkpoint state
/// machine (`CheckpointState::Processing` in `core/storage/wal.rs`) called
/// `ongoing_chkpt.process_inflight_writes()` — which discards a write batch
/// from `inflight_writes` as soon as it's done, success or not — *before*
/// `ongoing_chkpt.first_write_error()` checked that same list for an error.
/// A batch that became done-with-error on exactly this tick was discarded
/// before its error was ever observed, so the checkpoint proceeded to
/// `DetermineResult` and published backfill progress for frames that were
/// never actually written. A later read for one of those "backfilled" pages
/// then skipped the WAL (since the pager believed everything was safely in
/// the main file) and went straight to the main file, which never had that
/// page — a short read masquerading as if the page didn't exist, not a
/// clean error.
#[test]
fn torn_checkpoint_batch_does_not_corrupt_later_reads() {
    let io: Arc<dyn IO> = Arc::new(turso_core::MemoryIO::new());
    let path = "torn-batch.db";
    let inner_file = io.open_file(path, OpenFlags::Create, false).unwrap();

    // Room for only the header + schema page: nowhere near enough for the
    // growth the insert loop below forces. Persistent (not one-shot) —
    // every write past this always fails.
    let storage = Arc::new(DatabaseFile::new(Arc::new(FixedCapacityFile {
        inner: inner_file,
        capacity: 2 * 4096,
    })));

    let options = OpenOptions::new(Arc::new(SqliteDialect))
        .storage(storage)
        .db_opts(DatabaseOpts::new());
    let db = Database::open(io, path, options).unwrap();
    let conn = db.connect().unwrap();

    conn.execute("PRAGMA page_size = 4096").unwrap();
    conn.execute("CREATE TABLE t(id INTEGER, name TEXT)")
        .unwrap();

    // Enough autocommit inserts to cross the auto-checkpoint threshold and
    // force a multi-page batch that spans both in-capacity and
    // past-capacity pages.
    let mut saw_failure = false;
    for i in 0..2000 {
        let rc = conn.execute(format!("INSERT INTO t VALUES ({i}, '{}')", "x".repeat(80)));
        if rc.is_err() {
            saw_failure = true;
            break;
        }
    }
    assert!(
        saw_failure,
        "expected the fixed-capacity backfill to fail at some point"
    );

    // An explicit follow-up checkpoint retries from scratch (CheckpointState::
    // Start), re-reading all WAL frames. This is where the race actually
    // manifested in the original repro: the auto-checkpoint above fails
    // cleanly on its own, but this retry is what can hit the
    // discard-before-check ordering bug and wrongly publish backfill
    // progress for frames it never actually wrote -- reporting `Ok` with
    // `wal_total_backfilled` covering pages that were, in fact, never
    // written to the main file.
    let explicit_checkpoint_result = conn.checkpoint(turso_core::CheckpointMode::Passive {
        upper_bound_inclusive: None,
    });
    assert!(
        explicit_checkpoint_result.is_err(),
        "checkpoint reported success ({explicit_checkpoint_result:?}) despite a write \
         failure -- this is the torn-batch bug: backfill progress was published for \
         frames that were never actually written to the main file"
    );

    // First-ever write after the failure, on the *same* connection. An
    // INSERT seeks to the rightmost b-tree page to find the insertion
    // point (`seek_to_last`/`move_to_rightmost`) -- this is what actually
    // walks into whatever page the torn checkpoint left behind, unlike a
    // `SELECT count(*)`, which may resolve via a covering index or a
    // different traversal that never touches the affected page.
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let outcome = conn.execute("INSERT INTO t VALUES (999999, 'after-failure')");
        let _ = tx.send(outcome.map_err(|e| e.to_string()));
    });

    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(())) => {
            // A clean, successful write is fine.
        }
        Ok(Err(msg)) => {
            // A clean error (e.g. another CheckpointFailed, or Busy) is
            // fine -- what's NOT fine is a short-read/Corrupt error, which
            // indicates the pager believed a page was safely backfilled
            // when it never was.
            assert!(
                !msg.to_lowercase().contains("short read")
                    && !msg.to_lowercase().contains("corrupt"),
                "read failed with a corruption-shaped error, not a clean \
                 checkpoint/busy error -- this is the torn-batch bug: {msg}"
            );
        }
        Err(_) => panic!("read hung instead of returning a result"),
    }
}
