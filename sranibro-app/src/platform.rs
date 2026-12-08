#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TobiiMode {
    Custom,
    BrokenEye,
    Unknown,
}
pub fn is_elevated() -> bool {
    false
}
pub fn ensure_starvr_ready() {}
pub fn ensure_starvr_direct_ready() {}
fn unavailable() {
    eprintln!(
        "Runtime management is excluded from the public source build; see SOURCE_BOUNDARY.md."
    );
}
pub fn cmd_starvr_direct() {
    unavailable();
}
pub fn cmd_starvr_service() {
    unavailable();
}

const SERVICE_ACE: &str = "(A;;LCRPWPLO;;;IU)";

pub fn is_tobii_runtime(name: &str, display: &str) -> bool {
    let key: String = format!("{name}{display}")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    key.contains("platformruntime")
}

pub fn add_ace(dacl_sddl: &str) -> String {
    if !dacl_sddl.starts_with("D:")
        || dacl_sddl.contains(SERVICE_ACE)
        || dacl_sddl.contains("NO_ACCESS_CONTROL")
    {
        return dacl_sddl.to_string();
    }
    format!("{dacl_sddl}{SERVICE_ACE}")
}

pub fn remove_ace(dacl_sddl: &str) -> String {
    dacl_sddl.replace(SERVICE_ACE, "")
}

#[cfg(not(windows))]
pub fn detect_mode() -> TobiiMode {
    TobiiMode::Unknown
}
#[cfg(not(windows))]
pub fn ensure_capture_ready() -> std::io::Result<()> {
    Ok(())
}
#[cfg(not(windows))]
pub fn return_to_pimax() {}
#[cfg(not(windows))]
pub fn handoff_status() -> &'static str {
    ""
}
#[cfg(not(windows))]
pub fn cmd_custom() {
    unavailable();
}
#[cfg(not(windows))]
pub fn cmd_restore() {
    unavailable();
}

#[cfg(windows)]
pub use win::*;

#[cfg(windows)]
mod win {
    use super::{add_ace, is_tobii_runtime, remove_ace, TobiiMode};
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, LocalFree, ERROR_ACCESS_DENIED, ERROR_CANCELLED,
        ERROR_DEPENDENT_SERVICES_RUNNING, ERROR_MORE_DATA, ERROR_SERVICE_ALREADY_RUNNING,
        ERROR_SERVICE_CANNOT_ACCEPT_CTRL, ERROR_SERVICE_NOT_ACTIVE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Security::Authorization::{
        ConvertSecurityDescriptorToStringSecurityDescriptorW,
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR};
    use windows_sys::Win32::Storage::FileSystem::{READ_CONTROL, WRITE_DAC};
    use windows_sys::Win32::System::Services::*;

    const DECLINED: &str = "Administrator permission was declined. SRanibro needs it once to take the eye tracker from Pimax's Tobii service. Reload tracking to try again.";
    const WAITING: &str = "Waiting for administrator approval…";
    const TAKING: &str = "Taking the eye tracker from Pimax's Tobii service…";
    const USER_ACCESS: u32 = SERVICE_STOP | SERVICE_START | SERVICE_QUERY_STATUS;
    const SETUP_ACCESS: u32 =
        READ_CONTROL | WRITE_DAC | SERVICE_QUERY_CONFIG | SERVICE_CHANGE_CONFIG | SERVICE_START | SERVICE_QUERY_STATUS;

    static STATUS: Mutex<&'static str> = Mutex::new("");
    static STOPPED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    pub fn handoff_status() -> &'static str {
        *STATUS.lock().unwrap()
    }

    fn set_status(s: &'static str) {
        *STATUS.lock().unwrap() = s;
    }

    struct StatusReset;
    impl Drop for StatusReset {
        fn drop(&mut self) {
            set_status("");
        }
    }

    struct Sc(SC_HANDLE);
    impl Drop for Sc {
        fn drop(&mut self) {
            unsafe { CloseServiceHandle(self.0) };
        }
    }

    fn wide(s: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
        s.as_ref().encode_wide().chain(Some(0)).collect()
    }

    unsafe fn from_wide(p: *const u16) -> String {
        let mut len = 0;
        while *p.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
    }

    fn manager() -> io::Result<Sc> {
        let h = unsafe {
            OpenSCManagerW(
                null(),
                null(),
                SC_MANAGER_CONNECT | SC_MANAGER_ENUMERATE_SERVICE,
            )
        };
        if h.is_null() {
            Err(io::Error::last_os_error())
        } else {
            Ok(Sc(h))
        }
    }

    fn open(scm: &Sc, name: &str, access: u32) -> io::Result<Sc> {
        let h = unsafe { OpenServiceW(scm.0, wide(name).as_ptr(), access) };
        if h.is_null() {
            Err(io::Error::last_os_error())
        } else {
            Ok(Sc(h))
        }
    }

    fn tobii_services(scm: &Sc) -> io::Result<Vec<(String, u32)>> {
        let mut buf: Vec<u64> = vec![0; 8 * 1024];
        loop {
            let (mut needed, mut count, mut resume) = (0u32, 0u32, 0u32);
            let ok = unsafe {
                EnumServicesStatusExW(
                    scm.0,
                    SC_ENUM_PROCESS_INFO,
                    SERVICE_WIN32,
                    SERVICE_STATE_ALL,
                    buf.as_mut_ptr().cast(),
                    (buf.len() * 8) as u32,
                    &mut needed,
                    &mut count,
                    &mut resume,
                    null(),
                )
            };
            if ok == 0 {
                if unsafe { GetLastError() } == ERROR_MORE_DATA {
                    buf.resize(buf.len() + needed as usize / 8 + 1, 0);
                    continue;
                }
                return Err(io::Error::last_os_error());
            }
            let entries = unsafe {
                std::slice::from_raw_parts(
                    buf.as_ptr() as *const ENUM_SERVICE_STATUS_PROCESSW,
                    count as usize,
                )
            };
            return Ok(entries
                .iter()
                .filter_map(|e| {
                    let (name, display) =
                        unsafe { (from_wide(e.lpServiceName), from_wide(e.lpDisplayName)) };
                    is_tobii_runtime(&name, &display)
                        .then_some((name, e.ServiceStatusProcess.dwCurrentState))
                })
                .collect());
        }
    }

    fn elevate_setup() -> io::Result<()> {
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, WaitForSingleObject, INFINITE,
        };
        use windows_sys::Win32::UI::Shell::{
            ShellExecuteExW, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_HIDE;
        set_status(WAITING);
        let exe = wide(std::env::current_exe()?);
        let (verb, args) = (wide("runas"), wide("service-setup"));
        let mut info: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
        info.cbSize = std::mem::size_of::<SHELLEXECUTEINFOW>() as u32;
        info.fMask = SEE_MASK_NOCLOSEPROCESS;
        info.lpVerb = verb.as_ptr();
        info.lpFile = exe.as_ptr();
        info.lpParameters = args.as_ptr();
        info.nShow = SW_HIDE;
        if unsafe { ShellExecuteExW(&mut info) } == 0 {
            return Err(match unsafe { GetLastError() } {
                ERROR_CANCELLED => io::Error::new(io::ErrorKind::PermissionDenied, DECLINED),
                code => io::Error::from_raw_os_error(code as i32),
            });
        }
        if info.hProcess.is_null() {
            return Err(io::Error::other("service-setup did not start"));
        }
        let mut code = 1u32;
        unsafe {
            WaitForSingleObject(info.hProcess, INFINITE);
            GetExitCodeProcess(info.hProcess, &mut code);
            CloseHandle(info.hProcess);
        }
        set_status(TAKING);
        if code == 0 {
            Ok(())
        } else {
            Err(io::Error::other(format!(
                "service-setup failed with exit code {code}"
            )))
        }
    }

    fn stop(svc: &Sc, name: &str) -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut st: SERVICE_STATUS = unsafe { std::mem::zeroed() };
        loop {
            if unsafe { ControlService(svc.0, SERVICE_CONTROL_STOP, &mut st) } == 0 {
                match unsafe { GetLastError() } {
                    ERROR_SERVICE_NOT_ACTIVE => return Ok(()),
                    ERROR_SERVICE_CANNOT_ACCEPT_CTRL => {}
                    ERROR_DEPENDENT_SERVICES_RUNNING => {
                        return Err(io::Error::other(format!(
                            "The Tobii service '{name}' cannot be stopped because other services depend on it. Stop those services, then reload tracking."
                        )))
                    }
                    code => return Err(io::Error::from_raw_os_error(code as i32)),
                }
            }
            if unsafe { QueryServiceStatus(svc.0, &mut st) } != 0
                && st.dwCurrentState == SERVICE_STOPPED
            {
                return Ok(());
            }
            if Instant::now() > deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("The Tobii service '{name}' did not stop within 10 seconds. Reload tracking to try again."),
                ));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    fn kill_broken_eye() {
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        use windows_sys::Win32::System::Threading::{
            OpenProcess, TerminateProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE,
            PROCESS_TERMINATE,
        };
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return;
            }
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut ok = Process32FirstW(snapshot, &mut entry);
            while ok != 0 {
                if from_wide(entry.szExeFile.as_ptr()).eq_ignore_ascii_case("Broken Eye.exe") {
                    let process = OpenProcess(
                        PROCESS_TERMINATE | PROCESS_SYNCHRONIZE,
                        0,
                        entry.th32ProcessID,
                    );
                    if !process.is_null() && TerminateProcess(process, 0) != 0 {
                        WaitForSingleObject(process, 2000);
                    } else {
                        eprintln!(
                            "[tobii] could not close Broken Eye ({}); close it manually",
                            io::Error::last_os_error()
                        );
                    }
                    if !process.is_null() {
                        CloseHandle(process);
                    }
                }
                ok = Process32NextW(snapshot, &mut entry);
            }
            CloseHandle(snapshot);
        }
    }

    pub fn ensure_capture_ready() -> io::Result<()> {
        let _reset = StatusReset;
        let scm = manager()?;
        let mut elevated = false;
        for (name, state) in tobii_services(&scm)? {
            if state == SERVICE_STOPPED {
                continue;
            }
            set_status(TAKING);
            let svc = match open(&scm, &name, USER_ACCESS) {
                Err(e) if e.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) && !elevated => {
                    elevated = true;
                    elevate_setup()?;
                    open(&scm, &name, USER_ACCESS)?
                }
                other => other?,
            };
            STOPPED.lock().unwrap().push(name.clone());
            stop(&svc, &name)?;
            eprintln!("[tobii] stopped {name}");
        }
        kill_broken_eye();
        Ok(())
    }

    fn start(svc: &Sc) -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut st: SERVICE_STATUS = unsafe { std::mem::zeroed() };
        loop {
            if unsafe { StartServiceW(svc.0, 0, null()) } != 0 {
                return Ok(());
            }
            let e = io::Error::last_os_error();
            let code = e.raw_os_error();
            if code != Some(ERROR_SERVICE_ALREADY_RUNNING as i32)
                && code != Some(ERROR_SERVICE_CANNOT_ACCEPT_CTRL as i32)
            {
                return Err(e);
            }
            // why: a stop that outlived stop()'s deadline refuses StartServiceW; wait for it, then start again.
            let stopping = unsafe { QueryServiceStatus(svc.0, &mut st) } != 0
                && st.dwCurrentState == SERVICE_STOP_PENDING;
            if !stopping {
                return if code == Some(ERROR_SERVICE_ALREADY_RUNNING as i32) { Ok(()) } else { Err(e) };
            }
            if Instant::now() > deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the service was still stopping after 10 seconds",
                ));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    fn start_services(names: Vec<String>) {
        if names.is_empty() {
            return;
        }
        let scm = match manager() {
            Ok(scm) => scm,
            Err(e) => {
                eprintln!("[tobii] could not return the eye tracker to Pimax: {e}");
                return;
            }
        };
        for name in names {
            match open(&scm, &name, USER_ACCESS).and_then(|svc| start(&svc)) {
                Ok(()) => eprintln!("[tobii] returned {name} to Pimax"),
                Err(e) => eprintln!("[tobii] could not start {name}: {e}"),
            }
        }
    }

    pub fn return_to_pimax() {
        start_services(std::mem::take(&mut *STOPPED.lock().unwrap()));
    }

    fn edit_dacl(svc: &Sc, edit: fn(&str) -> String) -> io::Result<()> {
        unsafe {
            let mut needed = 0u32;
            QueryServiceObjectSecurity(
                svc.0,
                DACL_SECURITY_INFORMATION,
                null_mut(),
                0,
                &mut needed,
            );
            let mut buf: Vec<u64> = vec![0; needed as usize / 8 + 1];
            if QueryServiceObjectSecurity(
                svc.0,
                DACL_SECURITY_INFORMATION,
                buf.as_mut_ptr().cast(),
                (buf.len() * 8) as u32,
                &mut needed,
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            let mut text: *mut u16 = null_mut();
            if ConvertSecurityDescriptorToStringSecurityDescriptorW(
                buf.as_mut_ptr().cast(),
                SDDL_REVISION_1,
                DACL_SECURITY_INFORMATION,
                &mut text,
                null_mut(),
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            let old = from_wide(text);
            LocalFree(text.cast());
            let new = edit(&old);
            if new == old {
                return Ok(());
            }
            let mut sd: PSECURITY_DESCRIPTOR = null_mut();
            if ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide(&new).as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                null_mut(),
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            let ok = SetServiceObjectSecurity(svc.0, DACL_SECURITY_INFORMATION, sd);
            LocalFree(sd);
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }
    }

    fn enable_if_disabled(svc: &Sc) -> io::Result<()> {
        unsafe {
            let mut needed = 0u32;
            QueryServiceConfigW(svc.0, null_mut(), 0, &mut needed);
            let mut buf: Vec<u64> = vec![0; needed as usize / 8 + 1];
            let config = buf.as_mut_ptr() as *mut QUERY_SERVICE_CONFIGW;
            if QueryServiceConfigW(svc.0, config, (buf.len() * 8) as u32, &mut needed) == 0 {
                return Err(io::Error::last_os_error());
            }
            if (*config).dwStartType != SERVICE_DISABLED {
                return Ok(());
            }
            let ok = ChangeServiceConfigW(
                svc.0,
                SERVICE_NO_CHANGE,
                SERVICE_AUTO_START,
                SERVICE_NO_CHANGE,
                null(),
                null(),
                null_mut(),
                null(),
                null(),
                null(),
                null(),
            );
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }
    }

    pub fn service_setup() -> io::Result<()> {
        let scm = manager()?;
        let services = tobii_services(&scm)?;
        if services.is_empty() {
            println!("No Tobii Platform Runtime service found; nothing to set up.");
        }
        for (name, _) in services {
            let svc = open(&scm, &name, SETUP_ACCESS)?;
            enable_if_disabled(&svc)?;
            edit_dacl(&svc, add_ace)?;
            println!("Interactive users may now start and stop {name}.");
        }
        Ok(())
    }

    pub fn service_undo() -> io::Result<()> {
        let scm = manager()?;
        for (name, _) in tobii_services(&scm)? {
            let svc = open(&scm, &name, SETUP_ACCESS)?;
            edit_dacl(&svc, remove_ace)?;
            if let Err(e) = start(&svc) {
                eprintln!("[tobii] could not start {name}: {e}");
            }
            println!("Removed the SRanibro grant from {name}.");
        }
        Ok(())
    }

    pub fn detect_mode() -> TobiiMode {
        match manager().and_then(|scm| tobii_services(&scm)) {
            Ok(s) if s.is_empty() => TobiiMode::Unknown,
            Ok(s) if s.iter().all(|&(_, state)| state == SERVICE_STOPPED) => TobiiMode::Custom,
            Ok(_) => TobiiMode::BrokenEye,
            Err(_) => TobiiMode::Unknown,
        }
    }

    pub fn cmd_custom() {
        match ensure_capture_ready() {
            Ok(()) => {
                // why: `custom` leaves the runtime stopped on purpose; main()'s give-back guard must not undo it.
                STOPPED.lock().unwrap().clear();
                println!("Tobii runtime stopped; SRanibro can open the eye tracker.");
            }
            Err(e) => eprintln!("[tobii] {e}"),
        }
    }

    pub fn cmd_restore() {
        match manager().and_then(|scm| tobii_services(&scm)) {
            Ok(services) => start_services(services.into_iter().map(|(name, _)| name).collect()),
            Err(e) => eprintln!("[tobii] {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL: &str = "D:(A;;CCLCSWRPWPDTLOCRRC;;;SY)(A;;CCDCLCSWRPWPDTLOCRSDRCWDWO;;;BA)(A;;CCLCSWLOCRRC;;;IU)(A;;CCLCSWLOCRRC;;;SU)";

    #[test]
    fn matches_only_platform_runtimes() {
        assert!(is_tobii_runtime("Tobii VR4PIMAXP3B Platform Runtime", ""));
        assert!(is_tobii_runtime(
            "TobiiXR5EYECHIP",
            "Tobii XR5EYECHIP Platform Runtime"
        ));
        assert!(!is_tobii_runtime("Tobii Service", "Tobii Service"));
        assert!(!is_tobii_runtime("wuauserv", "Windows Update"));
    }

    #[test]
    fn ace_round_trips_and_is_idempotent() {
        let added = add_ace(REAL);
        assert_ne!(added, REAL);
        assert_eq!(add_ace(&added), added);
        assert_eq!(remove_ace(&added), REAL);
        assert_eq!(remove_ace(REAL), REAL);
    }

    #[test]
    fn ace_grants_no_config_or_ownership() {
        let rights = SERVICE_ACE.split(';').nth(2).unwrap();
        for bad in ["DC", "WD", "WO"] {
            assert!(!rights.as_bytes().chunks(2).any(|r| r == bad.as_bytes()));
        }
        assert_eq!(add_ace("D:NO_ACCESS_CONTROL"), "D:NO_ACCESS_CONTROL");
    }
}
