use super::candidate::{AccessContext, CandidatePolicy, PageMeta, PolicyState};
use std::ffi::{c_char, c_void, CString};
use std::path::Path;

#[cfg(windows)]
mod platform {
    use super::{c_char, c_void, Path};
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(handle: *mut c_void) -> i32;
    }

    pub unsafe fn open(path: &Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        LoadLibraryW(wide.as_ptr())
    }
    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> *mut c_void {
        GetProcAddress(handle, name)
    }
    pub unsafe fn close(handle: *mut c_void) {
        FreeLibrary(handle);
    }
}

#[cfg(unix)]
mod platform {
    use super::{c_char, c_void, Path};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }
    pub unsafe fn open(path: &Path) -> *mut c_void {
        let name = CString::new(path.as_os_str().as_bytes()).expect("path without NUL");
        dlopen(name.as_ptr(), 2)
    }
    pub unsafe fn symbol(handle: *mut c_void, name: *const c_char) -> *mut c_void {
        dlsym(handle, name)
    }
    pub unsafe fn close(handle: *mut c_void) {
        dlclose(handle);
    }
}

struct Library(*mut c_void);

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { platform::close(self.0) };
    }
}

type Admit = unsafe extern "C" fn(&mut PolicyState, AccessContext) -> u8;
type OnHit = unsafe extern "C" fn(&mut PolicyState, &mut PageMeta, u8, AccessContext);
type OnInsert = unsafe extern "C" fn(&mut PolicyState, &mut PageMeta, u8, AccessContext);
type SmallStep = unsafe extern "C" fn(&mut PolicyState, &mut PageMeta) -> u8;
type MainStep = unsafe extern "C" fn(&mut PolicyState, &mut PageMeta) -> u8;

pub struct DynamicPolicy {
    _library: Library,
    admit: Admit,
    on_hit: OnHit,
    on_insert: OnInsert,
    small_step: SmallStep,
    main_step: MainStep,
}

impl DynamicPolicy {
    pub fn load(path: &Path) -> Result<Self, String> {
        let path = path
            .canonicalize()
            .map_err(|e| format!("policy path: {e}"))?;
        let library = Library(unsafe { platform::open(&path) });
        if library.0.is_null() {
            return Err("failed to load policy library".into());
        }
        unsafe fn resolve(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
            let name = CString::new(name).expect("static symbol without NUL");
            let value = platform::symbol(handle, name.as_ptr());
            if value.is_null() {
                Err(format!("missing policy symbol: {}", name.to_string_lossy()))
            } else {
                Ok(value)
            }
        }
        let admit =
            unsafe { std::mem::transmute::<*mut c_void, Admit>(resolve(library.0, "admit")?) };
        let on_hit =
            unsafe { std::mem::transmute::<*mut c_void, OnHit>(resolve(library.0, "on_hit")?) };
        let on_insert = unsafe {
            std::mem::transmute::<*mut c_void, OnInsert>(resolve(library.0, "on_insert")?)
        };
        let small_step = unsafe {
            std::mem::transmute::<*mut c_void, SmallStep>(resolve(library.0, "small_step")?)
        };
        let main_step = unsafe {
            std::mem::transmute::<*mut c_void, MainStep>(resolve(library.0, "main_step")?)
        };
        Ok(Self {
            _library: library,
            admit,
            on_hit,
            on_insert,
            small_step,
            main_step,
        })
    }
}

impl CandidatePolicy for DynamicPolicy {
    fn admit(&mut self, state: &mut PolicyState, context: AccessContext) -> u8 {
        unsafe { (self.admit)(state, context) }
    }
    fn on_hit(
        &mut self,
        state: &mut PolicyState,
        meta: &mut PageMeta,
        tier: u8,
        context: AccessContext,
    ) {
        unsafe { (self.on_hit)(state, meta, tier, context) }
    }
    fn on_insert(
        &mut self,
        state: &mut PolicyState,
        meta: &mut PageMeta,
        tier: u8,
        context: AccessContext,
    ) {
        unsafe { (self.on_insert)(state, meta, tier, context) }
    }
    fn small_step(&mut self, state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
        unsafe { (self.small_step)(state, meta) }
    }
    fn main_step(&mut self, state: &mut PolicyState, meta: &mut PageMeta) -> u8 {
        unsafe { (self.main_step)(state, meta) }
    }
}
