//! Keeps the weights where the GPU can read them while a model is in use.
//!
//! A second or two after the GPU's last work, macOS takes the buffers it used out of its reach,
//! and under memory pressure may write them to swap. The next pass waits for them to come back:
//! with Qwen4-35B-A3B on a 24 GB Mac 0.15 s after 5 s without work, 0.5 to 2.4 s after 20.

use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long the weights stay after the last use. Other programs can have the memory then.
const KEEP: Duration = Duration::from_secs(180);
/// How often they are asked for: one request holds for about as long as no request does.
const EVERY: Duration = Duration::from_millis(500);

struct Set(Retained<ProtocolObject<dyn MTLResidencySet>>);

// SAFETY: Metal's residency sets may be used from any thread; one thread at a time has this one.
unsafe impl Send for Set {}

pub(super) struct Resident {
    start: Instant,
    /// Milliseconds from `start` to the last use.
    used: Arc<AtomicU64>,
    /// Dropped to end the thread.
    running: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Resident {
    /// None where the system has no residency sets (before macOS 15).
    pub(super) fn new<'a>(
        device: &ProtocolObject<dyn MTLDevice>,
        buffers: impl Iterator<Item = &'a ProtocolObject<dyn MTLBuffer>>,
    ) -> Option<Self> {
        AnyClass::get(c"MTLResidencySetDescriptor")?;
        let desc = MTLResidencySetDescriptor::init(MTLResidencySetDescriptor::alloc());
        let set = Set(device.newResidencySetWithDescriptor_error(&desc).ok()?);
        buffers.for_each(|b| set.0.addAllocation(ProtocolObject::from_ref(b)));
        set.0.commit();
        let (start, used) = (Instant::now(), Arc::new(AtomicU64::new(0)));
        let (running, ended) = channel::<()>();
        let last = used.clone();
        let thread = std::thread::spawn(move || {
            let set = set;
            let mut held = false;
            loop {
                let used = Duration::from_millis(last.load(Ordering::Relaxed));
                let idle = start.elapsed().saturating_sub(used);
                if idle < KEEP {
                    set.0.requestResidency();
                    held = true;
                } else if std::mem::take(&mut held) {
                    set.0.endResidency();
                }
                if ended.recv_timeout(EVERY) != Err(RecvTimeoutError::Timeout) {
                    break;
                }
            }
            if held {
                set.0.endResidency();
            }
        });
        Some(Self {
            start,
            used,
            running: Some(running),
            thread: Some(thread),
        })
    }

    pub(super) fn used(&self) {
        let now = self.start.elapsed().as_millis() as u64;
        self.used.store(now, Ordering::Relaxed);
    }
}

impl Drop for Resident {
    fn drop(&mut self) {
        self.running = None;
        // The buffers must not be asked for once their memory is gone.
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
