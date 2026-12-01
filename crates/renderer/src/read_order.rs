//! The read order of a section decided from the build, shared by the
//! browser fetcher and its tests (`client-compute.md` sections 2.4, 2.7,
//! and 6): the local cache by address, else `{storageUrl}sections/{address}`
//! (or a correction's object, checked against its hash), the library
//! validator against the key before anything is drawn or cached, then the
//! cache. Memory comes before all of this: the fetcher asks the shared
//! input resolver first.
//!
//! The cache and the network are a [`ReadStore`], so the order is tested
//! with a fake one natively; the browser's is the Cache API and `fetch`
//! ([`crate::web`]).

use crate::directions::{Arrived, Origin, StreamResult};
use crate::plan::Storage;
use gx_core::key::ChunkKey;
use gx_core::sha256::{sha256, to_hex};
use std::sync::Arc;

/// Where a read looks: the local cache of sections by address, and
/// storage by URL. Runs on one thread (the page's event loop), so its
/// futures need not be `Send`.
#[allow(async_fn_in_trait)]
pub trait ReadStore {
    /// The cached section at `address` (lowercase hex), or `None`.
    async fn cache_get(&self, address: &str) -> Option<Vec<u8>>;
    /// Caches the section at `address`.
    async fn cache_put(&self, address: &str, bytes: &[u8]);
    /// Deletes the cached section at `address`.
    async fn cache_remove(&self, address: &str);
    /// Reads `url` from storage: `Some` bytes for `200`, `None` for `404`,
    /// and an error for anything else (an error status, a network
    /// failure).
    async fn fetch(&self, url: &str) -> Result<Option<Vec<u8>>, String>;
}

/// Validates a section against `key` before it is drawn or cached: a cell
/// is decoded (the one validation it gets, `rendering.md` 3.5), any other
/// key passes the library validator and is kept as bytes.
pub fn validate(key: ChunkKey, bytes: Vec<u8>) -> Result<Arrived, String> {
    let bytes: Arc<[u8]> = Arc::from(bytes);
    match key {
        ChunkKey::Cell(cell) => gx_core::matter::decode(&cell, &bytes)
            .map(|s| Arrived {
                bytes: bytes.clone(),
                decoded: Some(Arc::new(s)),
            })
            .map_err(|e| e.to_string()),
        _ => gx_worker::job::check_section(&key, &bytes)
            .map(|_| Arrived::raw(bytes.clone()))
            .map_err(|e| e.message),
    }
}

/// Reads the section `key` at `address` (module docs). A cached copy that
/// a correction replaces (another hash) or that fails the validator is
/// deleted and read again. A `404` is [`StreamResult::NotFound`], and so
/// is a section from storage the validator refuses: both are computed. A
/// correction's object that does not hash to its `sha256`, an error
/// status, or a network failure is [`StreamResult::Failed`], which the
/// coordinator computes at once too.
pub async fn read_section<S: ReadStore>(
    store: &S,
    storage: &Storage,
    key: ChunkKey,
    address: [u8; 32],
    correction: Option<&(String, [u8; 32])>,
) -> StreamResult {
    let name = to_hex(&address);
    if let Some(bytes) = store.cache_get(&name).await {
        let stale = correction.is_some_and(|(_, h)| sha256(&bytes) != *h);
        if stale {
            store.cache_remove(&name).await;
        } else {
            match validate(key, bytes) {
                Ok(a) => return StreamResult::Bytes(a, Origin::Cache),
                Err(_) => store.cache_remove(&name).await,
            }
        }
    }
    let url = match correction {
        Some((object, _)) => storage.object(object),
        None => storage.section(&name),
    };
    let bytes = match store.fetch(&url).await {
        Ok(Some(b)) => b,
        Ok(None) => return StreamResult::NotFound,
        Err(e) => return StreamResult::Failed(e),
    };
    if let Some((object, h)) = correction {
        if sha256(&bytes) != *h {
            return StreamResult::Failed(format!("{object} does not hash to {}", to_hex(h)));
        }
    }
    match validate(key, bytes) {
        Ok(a) => {
            store.cache_put(&name, &a.bytes).await;
            StreamResult::Bytes(a, Origin::Edge)
        }
        Err(_) => StreamResult::NotFound,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::directions::{Action, Coordinator};
    use crate::plan::{ClientConfig, Plan};
    use gx_core::key::CellKey;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    /// A cache and a storage in memory, logging every fetch.
    #[derive(Default)]
    struct Fake {
        cache: RefCell<BTreeMap<String, Vec<u8>>>,
        storage: BTreeMap<String, Result<Vec<u8>, String>>,
        fetched: RefCell<Vec<String>>,
    }

    impl ReadStore for Fake {
        async fn cache_get(&self, address: &str) -> Option<Vec<u8>> {
            self.cache.borrow().get(address).cloned()
        }
        async fn cache_put(&self, address: &str, bytes: &[u8]) {
            self.cache
                .borrow_mut()
                .insert(address.to_string(), bytes.to_vec());
        }
        async fn cache_remove(&self, address: &str) {
            self.cache.borrow_mut().remove(address);
        }
        async fn fetch(&self, url: &str) -> Result<Option<Vec<u8>>, String> {
            self.fetched.borrow_mut().push(url.to_string());
            self.storage.get(url).cloned().transpose()
        }
    }

    fn storage() -> Storage {
        Storage::new(&ClientConfig {
            storage_url: "http://s.invalid/space".into(),
            source_storage_url: "http://s.invalid/src".into(),
        })
    }

    /// A valid empty section for `key`; `other` takes another made-up
    /// root extent, so other bytes.
    fn section(key: &CellKey, other: bool) -> Vec<u8> {
        let extent = if other { 2000.0 } else { 1000.0 };
        let g = key.geometry(gx_core::units::Meters::new(extent));
        let s = gx_core::matter::Section::empty(*key, g.origin, g.edge).expect("valid");
        gx_core::matter::encode(&s, gx_core::matter::Compression::None)
    }

    fn run<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    fn cell() -> CellKey {
        CellKey::new(3, 2, 1, 0, 0).unwrap()
    }

    #[test]
    fn a_full_cache_reads_nothing() {
        let key = cell();
        let fake = Fake::default();
        let address = [7u8; 32];
        fake.cache
            .borrow_mut()
            .insert(to_hex(&address), section(&key, false));
        let r = run(read_section(
            &fake,
            &storage(),
            ChunkKey::Cell(key),
            address,
            None,
        ));
        assert!(matches!(r, StreamResult::Bytes(_, Origin::Cache)), "{r:?}");
        assert!(fake.fetched.borrow().is_empty());
    }

    #[test]
    fn a_miss_reads_storage_validates_and_caches() {
        let key = cell();
        let address = [7u8; 32];
        let mut fake = Fake::default();
        let url = storage().section(&to_hex(&address));
        fake.storage.insert(url.clone(), Ok(section(&key, false)));
        let r = run(read_section(
            &fake,
            &storage(),
            ChunkKey::Cell(key),
            address,
            None,
        ));
        assert!(matches!(r, StreamResult::Bytes(_, Origin::Edge)), "{r:?}");
        assert_eq!(*fake.fetched.borrow(), vec![url]);
        assert!(fake.cache.borrow().contains_key(&to_hex(&address)));
        // Bytes the validator refuses are computed and never cached.
        let other = [8u8; 32];
        fake.storage
            .insert(storage().section(&to_hex(&other)), Ok(vec![1, 2, 3]));
        let r = run(read_section(
            &fake,
            &storage(),
            ChunkKey::Cell(key),
            other,
            None,
        ));
        assert!(matches!(r, StreamResult::NotFound), "{r:?}");
        assert!(!fake.cache.borrow().contains_key(&to_hex(&other)));
    }

    /// A plan with one shared layer attached to every frame.
    fn plan() -> Plan {
        let build = serde_json::from_str(
            r#"{"buildId":"b","layers":[
                {"layer":"a","module":"0000000000000000000000000000000000000000000000000000000000000001",
                 "sourceManifest":null,"attachment":"all",
                 "exclusive":false,"maxDepth":{"*":20},"spanSeconds":0,"usesOrigin":false}]}"#,
        )
        .unwrap();
        Plan::new(build, 0)
    }

    #[test]
    fn a_404_computes() {
        let key = ChunkKey::Cell(cell());
        let mut c = Coordinator::new();
        c.set_plan(plan());
        c.request(key, 0.0);
        let read = c.poll(0.0);
        let [Action::Read {
            address,
            ref correction,
            ..
        }] = read[..]
        else {
            panic!("{read:?}");
        };
        let fake = Fake::default();
        let r = run(read_section(
            &fake,
            &storage(),
            key,
            address,
            correction.as_ref(),
        ));
        assert!(matches!(r, StreamResult::NotFound), "{r:?}");
        assert_eq!(fake.fetched.borrow().len(), 1);
        let out = c.read_done(&key, 0, address, r, 0.0);
        assert!(
            matches!(&out[..], [Action::Compute { job, .. }] if job.address == address),
            "{out:?}"
        );
    }

    #[test]
    fn a_correction_is_applied() {
        let cell = cell();
        let key = ChunkKey::Cell(cell);
        let mut p = plan();
        let address = p.job(&p.build.layers[0].clone(), key).unwrap().address;
        let old = section(&cell, false);
        let later = section(&cell, true);
        assert_ne!(old, later);
        let a = to_hex(&address);
        let h = to_hex(&sha256(&later));
        let object = format!("sections/{a}.{h}");
        p.corrections = crate::plan::Corrections::parse(
            format!(r#"{{"sections":[{{"address":"{a}","sha256":"{h}","object":"{object}"}}]}}"#)
                .as_bytes(),
        )
        .unwrap();
        let mut c = Coordinator::new();
        c.set_plan(p);
        c.request(key, 0.0);
        let read = c.poll(0.0);
        let [Action::Read { ref correction, .. }] = read[..] else {
            panic!("{read:?}");
        };
        assert_eq!(correction.as_ref().map(|c| c.0.as_str()), Some(&*object));
        assert_eq!(c.stats().corrections_applied, 1);
        // The cached first version is deleted; the later one is read from
        // its object, checked, and cached.
        let mut fake = Fake::default();
        fake.cache.borrow_mut().insert(a.clone(), old);
        fake.storage
            .insert(storage().object(&object), Ok(later.clone()));
        let r = run(read_section(
            &fake,
            &storage(),
            key,
            address,
            correction.as_ref(),
        ));
        assert!(matches!(r, StreamResult::Bytes(_, Origin::Edge)), "{r:?}");
        assert_eq!(*fake.fetched.borrow(), vec![storage().object(&object)]);
        assert_eq!(fake.cache.borrow().get(&a), Some(&later));
    }
}
