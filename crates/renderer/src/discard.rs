//! Dropping large values off the frame thread.
//!
//! Letting go of a built tile frees a dozen buffers of tens to hundreds
//! of kilobytes, and a pass that lets go of thousands at once (the camera
//! stops after a long flight, the memory budget is reached) spent whole
//! seconds of the frame thread in the allocator on some systems
//! (measured 2026-12-05 on Windows: a pause of 3.7 s while 1.3 GB was
//! returned). [`later`] hands a value to a background thread at lowered
//! priority (`gx_worker::lower_this_thread`), which drops it there. In
//! the browser, with one thread, it is dropped at once.

/// Drops `value` later, on a background thread (module docs). If another
/// reference to what it holds lives on, that reference's drop frees it.
#[cfg(not(target_arch = "wasm32"))]
pub fn later<T: Send + 'static>(value: T) {
    use std::sync::mpsc::{channel, Sender};
    use std::sync::{Mutex, OnceLock};
    type Item = Box<dyn Send>;
    static QUEUE: OnceLock<Option<Mutex<Sender<Item>>>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (tx, rx) = channel::<Item>();
        std::thread::Builder::new()
            .name("discard".to_string())
            .spawn(move || {
                gx_worker::lower_this_thread();
                for item in rx {
                    drop(item);
                }
            })
            .ok()
            .map(|_| Mutex::new(tx))
    });
    let item: Item = Box::new(value);
    // Without the thread, or with its queue gone, the value is dropped
    // here as it would have been.
    if let Some(tx) = queue {
        if let Ok(tx) = tx.lock() {
            let _ = tx.send(item);
        }
    }
}

/// Drops `value` (module docs: the browser has one thread).
#[cfg(target_arch = "wasm32")]
pub fn later<T: 'static>(value: T) {
    drop(value);
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn a_value_handed_over_is_dropped() {
        let dropped = Arc::new(AtomicBool::new(false));
        super::later(Flag(Arc::clone(&dropped)));
        for _ in 0..2000 {
            if dropped.load(Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("the value was not dropped");
    }
}
