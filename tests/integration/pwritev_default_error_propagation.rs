use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;
use turso_core::storage::database::DatabaseFile;
use turso_core::{
    io::FileSyncType, Buffer, Completion, CompletionError, Connection, Database, DatabaseOpts,
    File, LimboError, OpenFlags, OpenOptions, SqliteDialect, IO,
};

/// A `File` that only overrides `pwrite` (not `pwritev`), like a minimal
/// custom `DatabaseStorage` backend would. Fails the *first* write whose
/// start offset is at or past `fail_at`, then stops faulting (one-shot, like
/// a transient remote-storage hiccup) so the test can also verify the
/// connection recovers instead of being stuck erroring forever. Everything
/// else delegates to `inner`. This exercises `File::pwritev`'s *default*
/// implementation, which decomposes a multi-page batch into per-buffer
/// `pwrite` calls.
struct FaultAfterOffset {
    inner: Arc<dyn File>,
    fail_at: u64,
    already_faulted: AtomicBool,
}

impl File for FaultAfterOffset {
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
        if pos >= self.fail_at
            && self
                .already_faulted
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            c.error(CompletionError::IOError(
                std::io::ErrorKind::Other,
                "fault_after_offset: write past fail_at",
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
    // Deliberately NOT overriding `pwritev` — this is the point of the test.
}

/// A multi-page contiguous write batch (checkpoint backfill, or any
/// `write_pages`-driven flush) that hits a persistent write failure partway
/// through must surface as an error, not hang. Reproduces the bug in
/// `File::pwritev`'s default implementation: its per-buffer completion
/// callback only handled `Ok`, silently dropping `Err` — so a failing child
/// write never decremented `outstanding` or resolved the parent completion,
/// and any caller driving IO to completion (checkpoint, in practice) spun
/// forever in `io.step()`.
#[test]
fn multi_page_write_batch_with_partial_failure_returns_error_not_hang() {
    let io: Arc<dyn IO> = Arc::new(turso_core::MemoryIO::new());
    let path = "fault-after-offset.db";
    let inner_file = io.open_file(path, OpenFlags::Create, false).unwrap();

    // Fail any write at/after 64KiB — comfortably inside where a several-page
    // contiguous batch write will land, but past the header/first pages so
    // the initial CREATE TABLE succeeds.
    let storage = Arc::new(DatabaseFile::new(Arc::new(FaultAfterOffset {
        inner: inner_file,
        fail_at: 64 * 1024,
        already_faulted: AtomicBool::new(false),
    })));

    let options = OpenOptions::new(Arc::new(SqliteDialect))
        .storage(storage)
        .db_opts(DatabaseOpts::new());
    let db = Database::open(io, path, options).unwrap();
    let conn = db.connect().unwrap();

    conn.execute("PRAGMA page_size = 4096").unwrap();
    conn.execute("CREATE TABLE t(id INTEGER, name TEXT)")
        .unwrap();

    // 3000 separate autocommit INSERTs — not one transaction. Each grows the
    // WAL; once it crosses the auto-checkpoint threshold (1000 frames), the
    // triggered checkpoint backfills a multi-page contiguous batch to the
    // main file, which is what lands on `fail_at` and produces the
    // multi-buffer `pwritev` call this test targets.
    let sql = (0..3000)
        .map(|i| format!("INSERT INTO t VALUES ({i}, '{}')", "x".repeat(80)))
        .collect::<Vec<_>>()
        .join(";");

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = conn.execute(sql);
        let _ = tx.send((result, conn));
    });

    let (result, conn) = match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(pair) => pair,
        Err(_) => panic!(
            "hung instead of returning an error: File::pwritev's default \
             implementation dropped a child write's Err, never resolving \
             the parent completion (or the checkpoint's error path failed \
             to clean up, leaving the writer thread deadlocked)"
        ),
    };

    match &result {
        Err(LimboError::CheckpointFailed(_)) => {}
        other => panic!("expected LimboError::CheckpointFailed, got {other:?}"),
    }

    // The failure only means the backfill-to-main-file step didn't complete —
    // the transaction's frames were already durably committed to the WAL, so
    // the connection must remain fully usable afterwards. This is the
    // assertion that catches a checkpoint-failure cleanup regression: without
    // it, `is_checkpointing()` and `commit_info.state` can be left stuck,
    // silently corrupting every subsequent operation on this connection
    // rather than erroring cleanly.
    assert_connection_still_usable(&conn);
}

fn assert_connection_still_usable(conn: &Arc<Connection>) {
    conn.execute("INSERT INTO t VALUES (999999, 'after-failure')")
        .expect("connection must accept writes after a checkpoint failure");
    let mut stmt = conn.prepare("SELECT count(*) FROM t").unwrap();
    let mut saw_row = false;
    stmt.run_with_row_callback(|row| {
        let count = row.get_values().next().unwrap().to_string();
        assert_ne!(count, "0", "expected a positive row count, got {count}");
        saw_row = true;
        Ok(())
    })
    .expect("connection must accept reads after a checkpoint failure");
    assert!(saw_row, "SELECT count(*) returned no rows");
}
