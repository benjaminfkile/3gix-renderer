//! The native upload queue's store (`client-compute.md` sections 2.5 and
//! 6): a directory beside the local cache directory, kept apart from the
//! cache and never evicted by it, so the queue survives restarts.
//!
//! Layout: per entry, `{seq}.section` (the bytes) and `{seq}.meta` (the
//! metadata as text, [`EntryMeta::encode`]), `{seq}` as 16 hex digits so
//! names sort oldest first. Both are written to a `.tmp` name and renamed
//! into place, the bytes first, so an entry with a meta file is whole. On
//! open, a meta without its bytes, bytes without a meta, and leftover
//! temporary files are deleted.

use crate::upload::{EntryMeta, QueueStore};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// The queue directory of `space_id` for the cache directory `cache_dir`:
/// `{cache_dir}-uploads/{space_id}`, beside the cache.
pub fn queue_dir(cache_dir: &Path, space_id: &str) -> PathBuf {
    let mut name = cache_dir
        .file_name()
        .map_or_else(|| "cache".into(), |n| n.to_os_string());
    name.push("-uploads");
    cache_dir.with_file_name(name).join(space_id)
}

/// A [`QueueStore`] in a directory.
#[derive(Debug)]
pub struct DiskQueueStore {
    dir: PathBuf,
}

impl DiskQueueStore {
    /// The store in `dir`, created when missing.
    pub fn open(dir: impl Into<PathBuf>) -> io::Result<DiskQueueStore> {
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        Ok(DiskQueueStore { dir })
    }

    /// The directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, seq: u64, ext: &str) -> PathBuf {
        self.dir.join(format!("{seq:016x}.{ext}"))
    }

    fn write(&self, seq: u64, ext: &str, bytes: &[u8]) -> io::Result<()> {
        let tmp = self.path(seq, &format!("{ext}.tmp"));
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, self.path(seq, ext))
    }
}

impl QueueStore for DiskQueueStore {
    fn load(&self) -> Vec<EntryMeta> {
        let Ok(dir) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut metas = Vec::new();
        let mut sections = Vec::new();
        for e in dir.flatten() {
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tmp") {
                let _ = fs::remove_file(&path);
            } else if let Some(stem) = name.strip_suffix(".meta") {
                metas.push((stem.to_string(), path));
            } else if let Some(stem) = name.strip_suffix(".section") {
                sections.push((stem.to_string(), path));
            }
        }
        let mut out = Vec::new();
        for (stem, path) in metas {
            let meta = fs::read_to_string(&path)
                .ok()
                .and_then(|t| EntryMeta::decode(&t))
                .filter(|m| format!("{:016x}", m.seq) == stem);
            let len = fs::metadata(self.dir.join(format!("{stem}.section"))).map(|m| m.len());
            match meta {
                Some(m) if len.as_ref().is_ok_and(|l| *l == m.size) => out.push(m),
                _ => {
                    let _ = fs::remove_file(&path);
                    let _ = fs::remove_file(self.dir.join(format!("{stem}.section")));
                }
            }
        }
        for (stem, path) in sections {
            if !self.dir.join(format!("{stem}.meta")).exists() {
                let _ = fs::remove_file(path);
            }
        }
        out.sort_by_key(|m| m.seq);
        out
    }

    fn put(&self, meta: &EntryMeta, bytes: &[u8]) -> io::Result<()> {
        self.write(meta.seq, "section", bytes)?;
        self.write(meta.seq, "meta", meta.encode().as_bytes())
    }

    fn update(&self, meta: &EntryMeta) {
        if let Err(e) = self.write(meta.seq, "meta", meta.encode().as_bytes()) {
            tracing::warn!("could not update an upload queue entry: {e}");
        }
    }

    fn bytes(&self, seq: u64) -> Option<Vec<u8>> {
        fs::read(self.path(seq, "section")).ok()
    }

    fn remove(&self, seq: u64) {
        let _ = fs::remove_file(self.path(seq, "meta"));
        let _ = fs::remove_file(self.path(seq, "section"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::upload::{UploadOutcome, UploadQueue};
    use crate::WorkerStats;
    use gx_core::module_io::ModuleRequest;
    use std::sync::Arc;

    fn job(i: u8) -> crate::ComputeJob {
        crate::ComputeJob {
            address: [i; 32],
            layer: "l".into(),
            share: true,
            module: [0; 32],
            manifest: None,
            request: ModuleRequest {
                origin_utc_ms: 0,
                span_seconds: 0,
                span_index: 0,
                key: "1-0-0-0-0".parse().unwrap(),
            },
            slots: Vec::new(),
            frames: Vec::new(),
            frames_per_slot: Vec::new(),
            inputs_sha256: None,
        }
    }

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gx-upload-queue-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn the_queue_survives_a_restart() {
        let dir = temp("restart");
        {
            let q = UploadQueue::open(
                Box::new(DiskQueueStore::open(&dir).unwrap()),
                1000,
                WorkerStats::new(),
            );
            for i in 0..3 {
                q.push(&job(i), &[i; 5], "b", 0);
            }
            let first = q.take_due(0, 1);
            q.finish(first[0].seq, UploadOutcome::Retry, 0);
        }
        fs::write(dir.join("00000000000000ff.section.tmp"), b"x").unwrap();
        fs::write(dir.join("00000000000000fe.section"), b"x").unwrap();
        let stats = WorkerStats::new();
        let q = UploadQueue::open(
            Box::new(DiskQueueStore::open(&dir).unwrap()),
            1000,
            Arc::clone(&stats),
        );
        assert_eq!((q.len(), q.total_bytes()), (3, 15));
        assert_eq!(stats.snapshot().uploads_queued, 3);
        let due = q.take_due(10_000, 64);
        assert_eq!(due[0].tries, 1);
        assert_eq!(q.bytes(due[2].seq).unwrap(), vec![2; 5]);
        q.push(&job(9), &[9], "b", 0);
        assert_eq!(
            q.take_due(0, 64)[0].seq,
            3,
            "numbers continue after a restart"
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 8);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_queue_sits_beside_the_cache() {
        let d = queue_dir(Path::new("/c/gx-renderer"), "s");
        assert_eq!(d, Path::new("/c/gx-renderer-uploads/s"));
    }
}
