//! Background threads yield to the frame thread: a thread that computes,
//! extracts, or builds calls [`lower_this_thread`] once as it starts, so
//! the system runs it only on cores the frame thread (and the selection,
//! and network threads, which stay at the default) are not
//! asking for. Drawing never waits behind background work, however many
//! background threads are busy (`rendering.md` section 4). The async
//! runtime's blocking threads (decoding, tile builds, cache reads) lower
//! themselves the same way as each piece of work starts.
//!
//! The system calls are declared here, with no added dependency:
//! - Windows: `SetThreadPriority` to below normal.
//! - macOS: the utility quality of service class.
//! - Other Unix: a niceness of 10 for the calling thread.

/// Lowers the calling thread below the default priority (module docs),
/// once: later calls on the same thread only return the first answer, so
/// work handed to a reused thread may call it every time. Returns whether the system took the change; a refusal is harmless, the
/// thread just stays at the default.
pub fn lower_this_thread() -> bool {
    thread_local! {
        static LOWERED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }
    LOWERED.with(|l| match l.get() {
        Some(took) => took,
        None => {
            let took = imp::lower();
            l.set(Some(took));
            took
        }
    })
}

#[cfg(windows)]
mod imp {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }

    /// `THREAD_PRIORITY_BELOW_NORMAL`.
    const BELOW_NORMAL: i32 = -1;

    pub fn lower() -> bool {
        // SAFETY: both calls take and return plain values; the pseudo
        // handle of the calling thread is always valid.
        unsafe { SetThreadPriority(GetCurrentThread(), BELOW_NORMAL) != 0 }
    }
}

#[cfg(target_vendor = "apple")]
mod imp {
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }

    /// `QOS_CLASS_UTILITY`: below the default class, still on every core.
    const UTILITY: u32 = 0x11;

    pub fn lower() -> bool {
        // SAFETY: the call takes plain values and changes only the calling
        // thread.
        unsafe { pthread_set_qos_class_self_np(UTILITY, 0) == 0 }
    }
}

#[cfg(all(unix, not(target_vendor = "apple")))]
mod imp {
    extern "C" {
        fn setpriority(which: i32, who: u32, priority: i32) -> i32;
    }

    /// `PRIO_PROCESS`; with `who` 0 Linux applies it to the calling thread.
    const PRIO_PROCESS: i32 = 0;

    pub fn lower() -> bool {
        // SAFETY: the call takes plain values.
        unsafe { setpriority(PRIO_PROCESS, 0, 10) == 0 }
    }
}

#[cfg(not(any(windows, unix)))]
mod imp {
    pub fn lower() -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_thread_lowers_itself() {
        let lowered = std::thread::spawn(super::lower_this_thread)
            .join()
            .expect("the thread ran");
        assert!(lowered);
    }
}
