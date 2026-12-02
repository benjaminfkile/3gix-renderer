//! When to ask the hub for check tasks, and which tasks this client holds
//! (`client-compute.md` section 2.6, "Tasks" and "On the client", and
//! section 2.8, checks), without any I/O.
//!
//! Both drivers (the native [`crate::stream::Fetcher`] and the browser
//! fetcher, `crate::web`) own one [`CheckTasks`]:
//!
//! - [`CheckTasks::ask`] says whether to send
//!   `POST .../check-tasks` now and with what `max`: only while no
//!   compute for the view waits (the drivers count a key of the view
//!   in flight as waiting: its read can still miss), computing is on, no request is in
//!   flight, fewer than [`MAX_CHECK_TASKS`] tasks are held, and at least
//!   [`ASK_INTERVAL_SECONDS`] have passed since the last request
//!   ([`EMPTY_WAIT_SECONDS`] after an empty answer). `max` is
//!   [`MAX_CHECK_TASKS`] minus the tasks held; the driver sends it with
//!   the [`MAX_NEAR_KEYS`] highest-priority wanted keys
//!   ([`crate::directions::Coordinator::near_keys`]), and asks nothing
//!   before the view wants a cell or a tile.
//! - [`CheckTasks::answered`] takes the answer and returns the tasks to
//!   run: at most `max`, none already held. Each runs once in the check
//!   lane and is reported once; [`CheckTasks::finished`] then lets the
//!   client hold another.

use crate::protocol::CheckTask;
pub use crate::protocol::{MAX_CHECK_TASKS, MAX_NEAR_KEYS};
use std::collections::BTreeSet;

/// Least time between two check-tasks requests, seconds.
pub const ASK_INTERVAL_SECONDS: f64 = 10.0;

/// Wait after an empty answer before asking again, seconds.
pub const EMPTY_WAIT_SECONDS: f64 = 60.0;

/// The check tasks held and when to ask for more. See the module docs.
#[derive(Debug, Default)]
pub struct CheckTasks {
    /// Tasks received and not yet finished.
    held: BTreeSet<CheckTask>,
    /// `true` while a request is in flight.
    asking: bool,
    /// The `max` of the request in flight.
    asked_max: usize,
    /// No request before this time, seconds.
    next_ask_at: f64,
}

impl CheckTasks {
    /// Nothing held; the first request may go at once.
    pub fn new() -> CheckTasks {
        CheckTasks {
            next_ask_at: f64::NEG_INFINITY,
            ..CheckTasks::default()
        }
    }

    /// The `max` of a request to send now, or `None` when none may go:
    /// `computes_waiting` (a compute for the view waits), `!computing` (a
    /// compute budget of 0), a request in flight, [`MAX_CHECK_TASKS`]
    /// held, or before the next allowed time. A returned request is in
    /// flight until [`CheckTasks::answered`].
    pub fn ask(&mut self, now: f64, computes_waiting: bool, computing: bool) -> Option<usize> {
        if computes_waiting || !computing || self.asking || now < self.next_ask_at {
            return None;
        }
        let max = MAX_CHECK_TASKS.saturating_sub(self.held.len());
        if max == 0 {
            return None;
        }
        self.asking = true;
        self.asked_max = max;
        self.next_ask_at = now + ASK_INTERVAL_SECONDS;
        Some(max)
    }

    /// Takes the answer to the request in flight at `now`: the new tasks
    /// to run, in the order sent, at most the request's `max` and none
    /// already held. An empty answer waits [`EMPTY_WAIT_SECONDS`]; a
    /// failure, like any answer, [`ASK_INTERVAL_SECONDS`] from the ask.
    pub fn answered(&mut self, now: f64, answer: Result<Vec<CheckTask>, String>) -> Vec<CheckTask> {
        self.asking = false;
        let tasks = match answer {
            Ok(t) => t,
            Err(e) => {
                tracing::debug!("check tasks: {e}");
                return Vec::new();
            }
        };
        if tasks.is_empty() {
            self.next_ask_at = self.next_ask_at.max(now + EMPTY_WAIT_SECONDS);
            return Vec::new();
        }
        let room = self
            .asked_max
            .min(MAX_CHECK_TASKS.saturating_sub(self.held.len()));
        let mut out = Vec::new();
        for t in tasks {
            if out.len() >= room {
                break;
            }
            if self.held.insert(t.clone()) {
                out.push(t);
            }
        }
        out
    }

    /// Ends `task`, run and reported or given up: it is no longer held.
    pub fn finished(&mut self, task: &CheckTask) {
        self.held.remove(task);
    }

    /// Tasks held now.
    pub fn held(&self) -> usize {
        self.held.len()
    }

    /// `true` while a request is in flight.
    pub fn asking(&self) -> bool {
        self.asking
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(i: u32) -> CheckTask {
        CheckTask {
            layer: "l".into(),
            key: format!("1-3-{i}-0-0").parse().unwrap(),
            span_index: 0,
        }
    }

    #[test]
    fn asks_only_while_idle_and_computing() {
        let mut c = CheckTasks::new();
        assert_eq!(c.ask(0.0, true, true), None);
        assert_eq!(c.ask(0.0, false, false), None);
        assert_eq!(c.ask(0.0, false, true), Some(MAX_CHECK_TASKS));
        // One request in flight at a time.
        assert_eq!(c.ask(100.0, false, true), None);
        assert!(c.asking());
    }

    #[test]
    fn at_most_four_held_and_once_every_ten_seconds() {
        let mut c = CheckTasks::new();
        assert_eq!(c.ask(0.0, false, true), Some(4));
        // More than asked for: only `max` are taken, duplicates once.
        let got = c.answered(
            0.5,
            Ok(vec![task(1), task(1), task(2), task(3), task(4), task(5)]),
        );
        assert_eq!(got, vec![task(1), task(2), task(3), task(4)]);
        assert_eq!(c.held(), 4);
        // Full: nothing is asked, whatever the time.
        assert_eq!(c.ask(20.0, false, true), None);
        c.finished(&task(2));
        // Not before 10 s after the last ask.
        assert_eq!(c.ask(9.9, false, true), None);
        assert_eq!(c.ask(10.0, false, true), Some(1));
        // A task already held is not taken again.
        let got = c.answered(10.5, Ok(vec![task(1), task(6)]));
        assert_eq!(got, vec![task(6)]);
        assert_eq!(c.held(), 4);
    }

    #[test]
    fn an_empty_answer_waits_sixty_seconds() {
        let mut c = CheckTasks::new();
        assert!(c.ask(0.0, false, true).is_some());
        assert!(c.answered(1.0, Ok(Vec::new())).is_empty());
        assert_eq!(c.ask(10.0, false, true), None);
        assert_eq!(c.ask(60.9, false, true), None);
        assert_eq!(c.ask(61.0, false, true), Some(4));
        // A failure waits the usual interval.
        assert!(c.answered(61.5, Err("down".into())).is_empty());
        assert_eq!(c.ask(70.9, false, true), None);
        assert_eq!(c.ask(71.0, false, true), Some(4));
    }
}
