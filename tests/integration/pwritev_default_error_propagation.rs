use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;
use turso_core::storage::database::DatabaseFile;
use turso_core::{
    io::FileSyncType, Buffer, Completion, CompletionError, Database, DatabaseOpts, File, OpenFlags,
    OpenOptions, SqliteDialect, IO,
};

/// A `File` that only overrides `pwrite` (not `pwritev`), like a minimal
/// custom `DatabaseStorage` backend would. Fails any write whose start
/// offset is at or past `fail_at`; everything else delegates to `inner`.
/// This exercises `File::pwritev`'s *default* trait implementation, which
/// decomposes a multi-page batch into per-buffer `pwrite` calls.
struct FaultAfterOffset {
    inner: Arc<dyn File>,
    fail_at: u64,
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
        if pos >= self.fail_at {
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
    })));

    let options = OpenOptions::new(Arc::new(SqliteDialect))
        .storage(storage)
        .db_opts(DatabaseOpts::new());
    let db = Database::open(io, path, options).unwrap();
    let conn = db.connect().unwrap();

    conn.execute("PRAGMA page_size = 4096").unwrap();
    conn.execute("CREATE TABLE t(id INTEGER, name TEXT)")
        .unwrap();

    // Enough contiguous new pages in one transaction to produce a multi-page
    // write batch that straddles `fail_at`.
    let sql = (0..3000)
        .map(|i| format!("INSERT INTO t VALUES ({i}, '{}')", "x".repeat(80)))
        .collect::<Vec<_>>()
        .join(";");

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = conn.execute(sql);
        let _ = tx.send(result);
    });

    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(result) => {
            assert!(
                result.is_err(),
                "insert spanning a faulted page range should return an error"
            );
        }
        Err(_) => {
            panic!(
                "hung instead of returning an error: File::pwritev's default \
                 implementation dropped a child write's Err, never resolving \
                 the parent completion"
            );
        }
    }
}
