#[cfg(windows)]
pub fn thread_cpu_ns() -> Result<u128, String> {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetThreadTimes(
            handle: *mut c_void,
            created: *mut FileTime,
            exited: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = (
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
    );
    // SAFETY: The four pointers refer to live, writable FILETIME values.
    let ok = unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    if ok == 0 {
        return Err("GetThreadTimes failed".into());
    }
    let ticks = ((kernel.high as u64) << 32 | kernel.low as u64)
        + ((user.high as u64) << 32 | user.low as u64);
    Ok(u128::from(ticks) * 100)
}

#[cfg(unix)]
pub fn thread_cpu_ns() -> Result<u128, String> {
    use std::ffi::c_int;
    #[repr(C)]
    #[derive(Default)]
    struct Timespec {
        seconds: i64,
        nanos: i64,
    }
    extern "C" {
        fn clock_gettime(clock: c_int, result: *mut Timespec) -> c_int;
    }
    let mut result = Timespec::default();
    // CLOCK_THREAD_CPUTIME_ID is 3 on supported Linux targets.
    #[cfg(target_os = "linux")]
    const THREAD_CLOCK: c_int = 3;
    #[cfg(not(target_os = "linux"))]
    const THREAD_CLOCK: c_int = 16;
    // SAFETY: result is a live, writable timespec.
    if unsafe { clock_gettime(THREAD_CLOCK, &mut result) } != 0 {
        return Err("clock_gettime failed".into());
    }
    Ok(result.seconds as u128 * 1_000_000_000 + result.nanos as u128)
}
