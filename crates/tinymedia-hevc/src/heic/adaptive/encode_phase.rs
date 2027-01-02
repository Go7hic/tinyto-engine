use super::*;

pub(super) struct EncodePhase {
    pub(super) name: &'static str,
    pub(super) poc: u8,
    pub(super) wall: std::time::Instant,
    pub(super) cpu: Option<u64>,
}

impl EncodePhase {
    pub(super) fn begin(name: &'static str, poc: u8) -> Option<Self> {
        static TRACE: OnceLock<bool> = OnceLock::new();
        TRACE.get_or_init(|| crate::preset::tuning_var("R281_PHASE_TRACE").as_deref() == Ok("1"))
            .then(|| Self { name, poc, wall: std::time::Instant::now(), cpu: thread_cpu_ns() })
    }
}

impl Drop for EncodePhase {
    fn drop(&mut self) {
        let cpu = self.cpu.zip(thread_cpu_ns()).map_or(0, |(before, after)| after.saturating_sub(before));
        eprintln!("R281_PHASE\t{}\t{}\t{}\t{cpu}", self.name, self.poc, self.wall.elapsed().as_nanos());
    }
}

#[cfg(target_os = "macos")]
pub(super) fn thread_cpu_ns() -> Option<u64> {
    #[repr(C)]
    struct Timespec { seconds: std::ffi::c_long, nanoseconds: std::ffi::c_long }
    unsafe extern "C" { fn clock_gettime(clock: std::ffi::c_int, value: *mut Timespec) -> std::ffi::c_int; }
    pub(super) const CLOCK_THREAD_CPUTIME_ID: std::ffi::c_int = 16;
    let mut time = Timespec { seconds: 0, nanoseconds: 0 };
    // The pointer belongs to a live native timespec for the duration of the call.
    let code = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut time) };
    (code == 0).then(|| time.seconds as u64 * 1_000_000_000 + time.nanoseconds as u64)
}

#[cfg(not(target_os = "macos"))]
pub(super) fn thread_cpu_ns() -> Option<u64> { None }
