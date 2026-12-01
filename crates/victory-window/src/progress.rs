//! A small window that says what a long first-boot task is doing.
//!
//! A title's first pre-compile runs for minutes before anything is drawn,
//! and launched from a menu there is no terminal: nothing says whether it is
//! working or hung. This is the window that answers that.
//!
//! It is deliberately not a UI toolkit. What it shows is the line the task
//! reports, in the window's title, because a glyph of text needs a font, a
//! texture and a shader — a second graphics path for a progress indicator.
//! A title is read by every compositor this backend targets (Wayland, X11,
//! Win32) and costs one library call to change. The detailed log still goes
//! where it already went; this is the "it is alive, and here is how far"
//! half, which is the half a person at a desktop is missing.
//!
//! Nothing here mentions Vulkan, so it builds and tests with no driver, and
//! the window is never required: [`show`] answers `Err` when there is no
//! display or no event loop, and the caller falls back to whatever it does
//! without one.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::Arc;

use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// How often the window looks for a new line and checks its own deadline.
///
/// The work reports at most once a second, so this is only how soon a
/// change becomes visible.
const POLL: std::time::Duration = std::time::Duration::from_millis(100);

/// How long a finished task's last line stays up before the window closes
/// itself: a progress window that outlives its task is worse than none.
pub const CLOSE_AFTER: std::time::Duration = std::time::Duration::from_secs(3);

/// What the window says before the task reports anything.
pub const STARTING: &str = "Starting";

/// The window title for `line`.
///
/// A free function so the shape is testable without a display: the same
/// `line` the terminal bar prints, with the application's name in front so a
/// taskbar entry is readable.
pub fn title_for(application: &str, line: &str) -> String {
    format!("{application} — {line}")
}

/// The handle a task reports through.
///
/// Cloning is cheap and every clone reports to the same window, which is
/// what a walk with worker threads needs: each worker takes one.
#[derive(Clone)]
pub struct Reporter {
    sender: Sender<String>,
    /// Set once the task is over, so a late report neither reopens nor
    /// resurrects anything.
    done: Arc<AtomicBool>,
}

impl Reporter {
    /// Says what the task is doing now.
    ///
    /// Cheap and non-blocking, and safe to call from any thread: a report
    /// made after the window closed is dropped, not a panic in a worker.
    pub fn report(&self, line: impl Into<String>) {
        if self.done.load(Ordering::Relaxed) {
            return;
        }
        // A closed receiver means the window is gone; the task carries on.
        let _ = self.sender.send(line.into());
    }

    /// Says the task is over, and what it ended with.
    ///
    /// Dropping the last reporter would also disconnect the channel, so the
    /// window closes on its own either way; this exists so the last line is
    /// the task's own words rather than whatever happened to be last.
    pub fn finish(&self, line: impl Into<String>) {
        if self.done.swap(true, Ordering::Relaxed) {
            return;
        }
        let _ = self.sender.send(line.into());
    }

    /// Whether the task has finished.
    pub fn finished(&self) -> bool {
        self.done.load(Ordering::Relaxed)
    }
}

/// Runs `work` on its own thread with a window showing what it reports, and
/// returns once the window has closed.
///
/// The caller's thread owns the event loop — the only shape winit allows on
/// macOS, and the one that keeps the window responsive while a walk runs.
/// The window closes when someone closes it, or `CLOSE_AFTER` after `work`
/// returned.
///
/// `Err` means there was no window to show: no display, no event loop. The
/// caller decides what to do instead, and `work` is not started.
pub fn show<F>(application: &str, work: F) -> Result<(), String>
where
    F: FnOnce(Reporter) + Send + 'static,
{
    if crate::headless() {
        return Err("VICTORY_HEADLESS is set: skipping progress window".to_owned());
    }
    let event_loop = EventLoop::new().map_err(|e| format!("no event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::WaitUntil(std::time::Instant::now() + POLL));
    let (sender, receiver) = channel();
    let mut screen = Screen {
        application: application.to_owned(),
        receiver,
        window: None,
        line: STARTING.to_owned(),
        finished: None,
    };
    let reporter = Reporter {
        sender,
        done: Arc::new(AtomicBool::new(false)),
    };

    // The work starts before the first event, so a short task does not flash
    // a window it never needed.
    let worker = {
        let reporter = reporter.clone();
        std::thread::Builder::new()
            .name("victory-progress-work".to_owned())
            .spawn(move || {
                work(reporter.clone());
                reporter.finish("Finished");
            })
            .map_err(|e| format!("could not start the work: {e}"))?
    };

    let result = event_loop
        .run_app(&mut screen)
        .map_err(|e| format!("the event loop failed: {e}"));
    // Whatever the work is doing, nobody is watching now.
    reporter.finish("Window closed");
    // Deliberately not joined: a pre-compile is crash-safe (it writes through
    // a manifest), so the process ending during one is a supported ending,
    // and joining would make closing the window wait for minutes.
    drop(worker);
    result
}

/// The window, the line it is showing, and when the task ended.
struct Screen {
    application: String,
    receiver: Receiver<String>,
    window: Option<Window>,
    line: String,
    /// When the task's channel disconnected, if it has.
    finished: Option<std::time::Instant>,
}

impl Screen {
    /// Reads whatever the task reported since the last poll.
    fn pump(&mut self) -> bool {
        let mut changed = false;
        loop {
            match self.receiver.try_recv() {
                Ok(line) => {
                    self.line = line;
                    changed = true;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    // Every reporter is gone: show the last line for
                    // `CLOSE_AFTER`, then close.
                    self.finished.get_or_insert_with(std::time::Instant::now);
                    break;
                }
            }
        }
        changed
    }

    /// Whether the window should close itself now.
    fn should_close(&self) -> bool {
        self.finished
            .is_some_and(|at| at.elapsed() >= CLOSE_AFTER)
    }

    /// Puts the current line in the title.
    fn retitle(&self) {
        if let Some(window) = self.window.as_ref() {
            window.set_title(&title_for(&self.application, &self.line));
        }
    }
}

impl ApplicationHandler for Screen {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title(title_for(&self.application, &self.line))
            // Small on purpose: it is a progress indicator, not an app.
            .with_inner_size(winit::dpi::LogicalSize::new(460, 140))
            .with_resizable(true);
        match event_loop.create_window(attributes) {
            Ok(window) => self.window = Some(window),
            Err(e) => {
                // No surface to show: the caller's fallback is better than a
                // loop with no window.
                tracing::warn!(error = %e, "no progress window");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => self.retitle(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.pump() {
            self.retitle();
        }
        if self.should_close() {
            event_loop.exit();
            return;
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(std::time::Instant::now() + POLL));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_carries_the_application_and_the_line() {
        assert_eq!(
            title_for("victory", "Translating shaders 42% (1,234/2,938)"),
            "victory — Translating shaders 42% (1,234/2,938)"
        );
        // An empty line still names the application, so a taskbar is never
        // a blank title.
        assert_eq!(title_for("victory", ""), "victory — ");
    }

    #[test]
    fn the_starting_line_is_not_empty() {
        assert!(!STARTING.is_empty());
    }

    /// A report after the task finished is dropped rather than reopening
    /// anything: a worker that outlives the walk must not resurrect it.
    #[test]
    fn a_finished_reporter_drops_late_reports() {
        let (sender, receiver) = channel();
        let reporter = Reporter {
            sender,
            done: Arc::new(AtomicBool::new(false)),
        };
        reporter.report("first");
        reporter.finish("done");
        reporter.report("late");
        let seen: Vec<String> = receiver.try_iter().collect();
        assert_eq!(seen, vec!["first".to_owned(), "done".to_owned()]);
    }

    /// A reporter cloned for a worker shares the flag, so finishing once
    /// finishes for every clone.
    #[test]
    fn finishing_one_clone_finishes_them_all() {
        let (sender, _receiver) = channel();
        let reporter = Reporter {
            sender,
            done: Arc::new(AtomicBool::new(false)),
        };
        let worker = reporter.clone();
        assert!(!worker.finished());
        reporter.finish("done");
        assert!(worker.finished(), "the flag is shared, not copied");
    }

    /// The close deadline is measured from the disconnect, not from the
    /// start: a task that failed in a second still shows its line.
    #[test]
    fn the_close_deadline_starts_when_the_task_ends() {
        let (sender, receiver) = channel();
        let mut screen = Screen {
            application: "victory".to_owned(),
            receiver,
            window: None,
            line: STARTING.to_owned(),
            finished: None,
        };
        assert!(!screen.should_close(), "a running task never closes itself");
        // A live sender means the task is still working: no disconnect, so
        // the window stays up however long it takes.
        assert!(!screen.pump());
        assert!(screen.finished.is_none(), "a running task is not finished");
        // The work returned: the last reporter dropped, so the channel
        // disconnects and the deadline starts now.
        drop(sender);
        assert!(!screen.pump());
        assert!(screen.finished.is_some());
        assert!(!screen.should_close(), "it just ended");
    }
}
