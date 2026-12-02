//! The browser's upload lane (`client-compute.md` sections 2.5 and 2.8):
//! a dedicated Web Worker (`web/upload-worker.js`) that keeps the upload
//! queue in IndexedDB, hashes each section with `crypto.subtle.digest`,
//! asks for links in batches of up to 64, and sends at most four uploads
//! at once, so the hashing and sending never run on the page's thread.
//!
//! The page side here starts the Web Worker next to the module worker,
//! tells it the hub URL, API key, space, active build, and compute budget
//! (and each change of build and budget), and hands over each computed
//! section of a shared layer with one `postMessage` whose transfer list
//! holds the section's buffer. The page keeps no upload state of its own:
//! the Web Worker posts its counters once a second and
//! [`UploadWorker::counters`] reads the latest.

use gx_core::sha256::to_hex;
use gx_worker::{ComputeJob, WorkerSnapshot};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};

/// The script the upload Web Worker runs, relative to the page, unless
/// [`set_upload_worker_script`] named another.
pub const UPLOAD_WORKER_SCRIPT: &str = "./upload-worker.js";

thread_local! {
    static SCRIPT: RefCell<String> = RefCell::new(UPLOAD_WORKER_SCRIPT.to_string());
}

/// Sets the URL of the upload Web Worker's script for workers started
/// from now on. The JS package (`docs/api.md` section 9) calls it with the
/// URL of its own copy before `Renderer.create`.
#[wasm_bindgen::prelude::wasm_bindgen(js_name = setUploadWorkerScript)]
pub fn set_upload_worker_script(url: &str) {
    SCRIPT.with(|s| *s.borrow_mut() = url.to_string());
}

/// The upload counters the Web Worker last posted, named as the native
/// ones ([`gx_worker::WorkerSnapshot`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UploadCounters {
    /// Sections in the queue now, waiting or being sent.
    pub uploads_queued: u64,
    /// Bytes in the queue now.
    pub uploads_queued_bytes: u64,
    /// Sections put into the queue.
    pub uploads_offered: u64,
    /// Sections storage took.
    pub uploads_sent: u64,
    /// Sections the links route answered `stored`.
    pub uploads_already_stored: u64,
    /// Sections the links route refused (`400`, `403`, `409`).
    pub uploads_refused: u64,
    /// Sections dropped from a full queue.
    pub uploads_dropped_full: u64,
    /// Sections dropped because their build is no longer active.
    pub uploads_dropped_build: u64,
    /// Failed tries kept for a later try.
    pub uploads_retried: u64,
    /// Requests to the links route.
    pub link_requests: u64,
    /// Holds of the whole upload lane: links requests answered `429`.
    pub upload_link_holds: u64,
    /// Uploads the links route refused with `409` (section 10.4).
    pub inputs_conflicts: u64,
}

impl UploadCounters {
    /// `snapshot` with its upload counters replaced by these, and these
    /// inputs conflicts added to its own (the page's check reports).
    pub fn apply(&self, mut snapshot: WorkerSnapshot) -> WorkerSnapshot {
        snapshot.uploads_queued = self.uploads_queued;
        snapshot.uploads_queued_bytes = self.uploads_queued_bytes;
        snapshot.uploads_offered = self.uploads_offered;
        snapshot.uploads_sent = self.uploads_sent;
        snapshot.uploads_already_stored = self.uploads_already_stored;
        snapshot.uploads_refused = self.uploads_refused;
        snapshot.uploads_dropped_full = self.uploads_dropped_full;
        snapshot.uploads_dropped_build = self.uploads_dropped_build;
        snapshot.uploads_retried = self.uploads_retried;
        snapshot.link_requests = self.link_requests;
        snapshot.upload_link_holds = self.upload_link_holds;
        snapshot.inputs_conflicts += self.inputs_conflicts;
        snapshot
    }

    fn read(stats: &JsValue) -> UploadCounters {
        let n = |name: &str| get(stats, name).as_f64().unwrap_or(0.0) as u64;
        UploadCounters {
            uploads_queued: n("uploadsQueued"),
            uploads_queued_bytes: n("uploadsQueuedBytes"),
            uploads_offered: n("uploadsOffered"),
            uploads_sent: n("uploadsSent"),
            uploads_already_stored: n("uploadsAlreadyStored"),
            uploads_refused: n("uploadsRefused"),
            uploads_dropped_full: n("uploadsDroppedFull"),
            uploads_dropped_build: n("uploadsDroppedBuild"),
            uploads_retried: n("uploadsRetried"),
            link_requests: n("linkRequests"),
            upload_link_holds: n("uploadLinkHolds"),
            inputs_conflicts: n("inputsConflicts"),
        }
    }
}

fn get(obj: &JsValue, name: &str) -> JsValue {
    js_sys::Reflect::get(obj, &JsValue::from_str(name)).unwrap_or(JsValue::UNDEFINED)
}

fn message(op: &str, fields: &[(&str, JsValue)]) -> js_sys::Object {
    let msg = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&msg, &"op".into(), &op.into());
    for (name, value) in fields {
        let _ = js_sys::Reflect::set(&msg, &JsValue::from_str(name), value);
    }
    msg
}

struct Inner {
    worker: Option<web_sys::Worker>,
    counters: Rc<Cell<UploadCounters>>,
    _on_message: Option<Closure<dyn FnMut(web_sys::MessageEvent)>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Some(w) = self.worker.take() {
            w.set_onmessage(None);
            w.terminate();
        }
    }
}

/// The upload Web Worker of one renderer. Cloning shares it; the last
/// clone dropped stops it.
#[derive(Clone)]
pub struct UploadWorker {
    inner: Rc<Inner>,
}

impl UploadWorker {
    /// Starts the upload Web Worker and tells it where to send: `hub`
    /// (the hub's base URL), `api_key`, `space`, the active `build_id`,
    /// and the compute `budget`. A page that cannot start it logs why and
    /// uploads nothing.
    pub fn start(hub: &str, api_key: &str, space: &str, build_id: &str, budget: usize) -> Self {
        let counters = Rc::new(Cell::new(UploadCounters::default()));
        let options = web_sys::WorkerOptions::new();
        options.set_type(web_sys::WorkerType::Module);
        let script = SCRIPT.with(|s| s.borrow().clone());
        let worker = match web_sys::Worker::new_with_options(&script, &options) {
            Ok(w) => w,
            Err(e) => {
                web_sys::console::warn_1(
                    &format!("gx-renderer: starting the upload worker: {e:?}").into(),
                );
                return UploadWorker {
                    inner: Rc::new(Inner {
                        worker: None,
                        counters,
                        _on_message: None,
                    }),
                };
            }
        };
        let into = counters.clone();
        let on_message =
            Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |e: web_sys::MessageEvent| {
                let data = e.data();
                if get(&data, "op").as_string().as_deref() == Some("stats") {
                    into.set(UploadCounters::read(&get(&data, "stats")));
                }
            });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        let me = UploadWorker {
            inner: Rc::new(Inner {
                worker: Some(worker),
                counters,
                _on_message: Some(on_message),
            }),
        };
        me.post(
            &message(
                "config",
                &[
                    ("hub", hub.into()),
                    ("apiKey", api_key.into()),
                    ("space", space.into()),
                    ("buildId", build_id.into()),
                    ("budget", JsValue::from(budget as u32)),
                ],
            ),
            None,
        );
        me
    }

    fn post(&self, msg: &js_sys::Object, transfer: Option<&js_sys::Array>) {
        let Some(w) = &self.inner.worker else {
            return;
        };
        let posted = match transfer {
            Some(t) => w.post_message_with_transfer(msg, t),
            None => w.post_message(msg),
        };
        if let Err(e) = posted {
            web_sys::console::warn_1(
                &format!("gx-renderer: posting to the upload worker: {e:?}").into(),
            );
        }
    }

    /// Tells the Web Worker the active build changed: queued sections of
    /// other builds are dropped before they are sent.
    pub fn set_build(&self, build_id: &str) {
        self.post(&message("build", &[("buildId", build_id.into())]), None);
    }

    /// Tells the Web Worker the compute budget: at 0 nothing is sent.
    pub fn set_budget(&self, budget: usize) {
        self.post(
            &message("budget", &[("budget", JsValue::from(budget as u32))]),
            None,
        );
    }

    /// Hands over a computed section of `job` for `build_id`: its
    /// metadata and one buffer with the bytes, in the transfer list of a
    /// single `postMessage`. The buffer is the one copy out of the wasm
    /// memory that any hand-over needs; the page neither keeps nor hashes
    /// it. An unshared job is ignored.
    pub fn offer(&self, job: &ComputeJob, bytes: &[u8], build_id: &str) {
        if !job.share || self.inner.worker.is_none() {
            return;
        }
        let buffer = js_sys::Uint8Array::from(bytes).buffer();
        let inputs = job
            .inputs_sha256
            .map_or(JsValue::NULL, |h| to_hex(&h).into());
        let msg = message(
            "section",
            &[
                ("address", to_hex(&job.address).into()),
                ("layer", job.layer.as_str().into()),
                ("key", job.key().to_string().into()),
                ("spanIndex", JsValue::from(job.request.span_index as f64)),
                ("inputsSha256", inputs),
                ("buildId", build_id.into()),
                ("bytes", buffer.clone().into()),
            ],
        );
        self.post(&msg, Some(&js_sys::Array::of1(&buffer)));
    }

    /// The counters the Web Worker last posted (once a second).
    pub fn counters(&self) -> UploadCounters {
        self.inner.counters.get()
    }
}
