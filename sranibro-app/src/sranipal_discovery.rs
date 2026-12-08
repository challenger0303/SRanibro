use std::collections::{HashSet, VecDeque};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::process::Command;

/// Keeps the windowed release from flashing a console per lookup.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(test)]
use crate::config::MODEL_REL;

const RUNTIME_EXE: &str = "sr_runtime.exe";
const USER_SEARCH_MAX_DEPTH: usize = 4;
const USER_SEARCH_MAX_DIRS: usize = 4_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub root: PathBuf,
    pub source: &'static str,
}

pub fn resolve(candidate: &Path) -> Option<PathBuf> {
    let start = if candidate.is_file() {
        candidate.parent()?
    } else {
        candidate
    };
    start
        .ancestors()
        .take(6)
        .find(|root| crate::config::model_path_in(root).is_file())
        .map(Path::to_path_buf)
}

pub fn discover() -> Option<Found> {
    for (path, source) in direct_candidates() {
        if let Some(root) = resolve(&path).and_then(usable) {
            return Some(Found { root, source });
        }
    }

    for path in uninstall_registry_candidates() {
        if let Some(root) = resolve(&path).and_then(usable) {
            return Some(Found {
                root,
                source: "installed-program registry",
            });
        }
    }

    for root in user_search_roots() {
        if let Some(found) =
            bounded_find(&root, USER_SEARCH_MAX_DEPTH, USER_SEARCH_MAX_DIRS).and_then(usable)
        {
            return Some(Found {
                root: found,
                source: "limited user-folder search",
            });
        }
    }
    None
}

/// Keeps only a model whose weights match what EyeNet expects, so a different SRanipal
/// version is skipped here instead of failing when tracking starts.
/// shortcut: a rejected copy just stays missing with no message, add one if users hit it.
fn usable(root: PathBuf) -> Option<PathBuf> {
    let map =
        crate::ml::tvm_params::parse_map(crate::config::model_path_in(&root).to_str()?).ok()?;
    crate::ml::eye_net::EyeNet::new(map).ok().map(|_| root)
}

/// Steam install folders; VIVE Console (app 1635730) goes into one of their libraries.
pub(crate) fn steam_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    #[cfg(target_os = "linux")]
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        for relative in [
            ".steam/steam",
            ".local/share/Steam",
            ".var/app/com.valvesoftware.Steam/.local/share/Steam",
            "snap/steam/common/.local/share/Steam",
        ] {
            roots.push(home.join(relative));
        }
    }
    #[cfg(windows)]
    {
        if let Ok(output) = Command::new(system_executable("reg.exe"))
            .args(["query", r"HKCU\Software\Valve\Steam", "/v", "SteamPath"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                if let Some((_, value)) = line.split_once("REG_SZ") {
                    roots.push(PathBuf::from(value.trim()));
                }
            }
        }
        for env_name in ["ProgramFiles(x86)", "ProgramFiles"] {
            if let Some(base) = std::env::var_os(env_name) {
                roots.push(PathBuf::from(base).join("Steam"));
            }
        }
    }
    roots
}

/// Library folders listed in Steam's `libraryfolders.vdf` (other drives included).
fn library_paths(vdf: &str) -> Vec<PathBuf> {
    vdf.lines()
        .filter(|line| line.trim().starts_with("\"path\""))
        .filter_map(|line| line.rsplit('"').nth(1))
        .map(|path| PathBuf::from(path.replace(r"\\", r"\")))
        .collect()
}

fn steam_candidates(roots: &[PathBuf]) -> Vec<PathBuf> {
    let sranipal: PathBuf = ["steamapps", "common", "VIVEDriver", "App", "SRanipal"]
        .iter()
        .collect();
    roots
        .iter()
        .flat_map(|root| {
            let vdf = std::fs::read_to_string(root.join("steamapps").join("libraryfolders.vdf"))
                .unwrap_or_default();
            std::iter::once(root.clone()).chain(library_paths(&vdf))
        })
        .map(|library| library.join(&sranipal))
        .collect()
}

#[cfg(windows)]
pub(crate) fn system_executable(name: &str) -> PathBuf {
    ["SystemRoot", "WINDIR"]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(PathBuf::from)
        .find(|path| path.is_absolute())
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
        .join("System32")
        .join(name)
}

fn direct_candidates() -> Vec<(PathBuf, &'static str)> {
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |path: PathBuf, source: &'static str| {
        let key = if cfg!(windows) {
            path.to_string_lossy().to_ascii_lowercase()
        } else {
            path.to_string_lossy().into_owned()
        };
        if !key.is_empty() && seen.insert(key) {
            candidates.push((path, source));
        }
    };

    for name in ["SRANIPAL_DIR", "SRANIPAL_ROOT"] {
        if let Some(value) = std::env::var_os(name) {
            push(PathBuf::from(value), "environment variable");
        }
    }
    #[cfg(target_os = "linux")]
    {
        push(
            crate::config::base_dir().join("SRanipal"),
            "local model folder",
        );
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                push(dir.join("SRanipal"), "beside application");
                if let Some(root) = dir.parent() {
                    push(root.join("SRanipal"), "portable model folder");
                }
            }
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            push(
                home.join(".wine/drive_c/Program Files/VIVE/SRAnipal"),
                "Wine prefix",
            );
            push(
                home.join(".wine/drive_c/Program Files/VIVE/SRanipal"),
                "Wine prefix",
            );
        }
    }
    for path in running_runtime_paths() {
        push(path, "running sr_runtime.exe");
    }
    #[cfg(windows)]
    if let Ok(output) = Command::new(system_executable("where.exe"))
        .arg(RUNTIME_EXE)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    {
        if output.status.success() {
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                push(PathBuf::from(line.trim()), "PATH");
            }
        }
    }
    for path in steam_candidates(&steam_roots()) {
        push(path, "Steam (VIVE Console)");
    }
    const RELATIVE_CANDIDATES: &[&str] = &[
        "SRanipal",
        r"VIVE\SRanipal",
        r"HTC\SRanipal",
        r"VIVE\SR_Runtime",
        r"VIVE\ViveSR",
        r"VIVE\VIVE Eye and Facial Tracking SDK\SRanipal",
        r"Steam\steamapps\common\SRanipal",
        r"Steam\steamapps\common\VIVE SRanipal",
    ];
    for env_name in [
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramData",
        "LOCALAPPDATA",
    ] {
        if let Some(base) = std::env::var_os(env_name) {
            let base = PathBuf::from(base);
            for relative in RELATIVE_CANDIDATES {
                push(base.join(relative), "common install location");
            }
        }
    }

    for root in user_search_roots() {
        for name in ["SRanipal", "SR_Runtime", "VIVE SRanipal"] {
            push(root.join(name), "user-folder install");
        }
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten().take(512) {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if entry.file_type().is_ok_and(|kind| kind.is_dir())
                    && (name.contains("sranipal") || name.contains("sr_runtime"))
                {
                    push(entry.path(), "user-folder install");
                }
            }
        }
    }

    candidates
}

fn user_search_roots() -> Vec<PathBuf> {
    let home_var = if cfg!(target_os = "linux") {
        "HOME"
    } else {
        "USERPROFILE"
    };
    let Some(profile) = std::env::var_os(home_var).map(PathBuf::from) else {
        return Vec::new();
    };
    [profile.join("Downloads"), profile.join("Desktop")]
        .into_iter()
        .filter(|path| path.is_dir())
        .collect()
}

fn bounded_find(root: &Path, max_depth: usize, max_dirs: usize) -> Option<PathBuf> {
    if let Some(found) = resolve(root) {
        return Some(found);
    }
    let mut queue = VecDeque::from([(root.to_path_buf(), 0usize)]);
    let mut visited = 0usize;
    while let Some((dir, depth)) = queue.pop_front() {
        if visited >= max_dirs {
            break;
        }
        visited += 1;
        if dir.join(RUNTIME_EXE).is_file() || crate::config::model_path_in(&dir).is_file() {
            if let Some(found) = resolve(&dir) {
                return Some(found);
            }
        }
        if depth >= max_depth {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                queue.push_back((entry.path(), depth + 1));
            }
        }
    }
    None
}

fn uninstall_registry_candidates() -> Vec<PathBuf> {
    #[cfg(not(windows))]
    {
        Vec::new()
    }
    #[cfg(windows)]
    {
        const KEYS: &[&str] = &[
            r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
            r"HKLM\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
            r"HKCU\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
        ];
        let mut paths = Vec::new();
        for key in KEYS {
            let Ok(output) = Command::new(system_executable("reg.exe"))
                .args(["query", key, "/s"])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            else {
                continue;
            };
            let text = String::from_utf8_lossy(&output.stdout);
            let mut block = Vec::new();
            for line in text.lines().chain(std::iter::once("")) {
                if line.trim().is_empty() {
                    append_registry_block(&block, &mut paths);
                    block.clear();
                } else {
                    block.push(line.to_owned());
                }
            }
        }
        paths
    }
}

#[cfg(windows)]
fn append_registry_block(lines: &[String], out: &mut Vec<PathBuf>) {
    let relevant = lines.iter().any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.contains("sranipal") || lower.contains("sr_runtime")
    });
    if !relevant {
        return;
    }
    for line in lines {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if !(lower.starts_with("installlocation")
            || lower.starts_with("displayicon")
            || lower.starts_with("uninstallstring"))
        {
            continue;
        }
        let Some((_, value)) = trimmed.split_once("REG_SZ") else {
            continue;
        };
        let value = value.trim().trim_matches('"');
        if !value.is_empty() {
            out.push(PathBuf::from(value));
        }
    }
}

#[cfg(windows)]
fn running_runtime_paths() -> Vec<PathBuf> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    let mut paths = Vec::new();
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return paths;
        }
        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        let mut ok = Process32FirstW(snapshot, &mut entry);
        while ok != 0 {
            let end = entry
                .szExeFile
                .iter()
                .position(|&ch| ch == 0)
                .unwrap_or(entry.szExeFile.len());
            let name = String::from_utf16_lossy(&entry.szExeFile[..end]);
            if name.eq_ignore_ascii_case(RUNTIME_EXE) {
                let process =
                    OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, entry.th32ProcessID);
                if !process.is_null() {
                    let mut buffer = vec![0u16; 32_768];
                    let mut len = buffer.len() as u32;
                    if QueryFullProcessImageNameW(process, 0, buffer.as_mut_ptr(), &mut len) != 0 {
                        paths.push(PathBuf::from(String::from_utf16_lossy(
                            &buffer[..len as usize],
                        )));
                    }
                    CloseHandle(process);
                }
            }
            ok = Process32NextW(snapshot, &mut entry);
        }
        CloseHandle(snapshot);
    }
    paths
}

#[cfg(not(windows))]
fn running_runtime_paths() -> Vec<PathBuf> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

    fn fixture() -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "sranibro_sranipal_discovery_{}_{}",
            std::process::id(),
            FIXTURE_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("model").join("EyePrediction")).unwrap();
        std::fs::write(root.join(RUNTIME_EXE), b"runtime").unwrap();
        std::fs::write(root.join(MODEL_REL), b"model").unwrap();
        root
    }

    #[test]
    fn resolves_root_from_runtime_and_nested_model() {
        let root = fixture();
        assert_eq!(resolve(&root.join(RUNTIME_EXE)), Some(root.clone()));
        assert_eq!(resolve(&root.join(MODEL_REL)), Some(root.clone()));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn bounded_search_finds_a_nested_install() {
        let outer =
            std::env::temp_dir().join(format!("sranibro_sranipal_outer_{}", std::process::id()));
        let root = outer.join("vendor").join("SRanipal");
        let _ = std::fs::remove_dir_all(&outer);
        std::fs::create_dir_all(root.join("model").join("EyePrediction")).unwrap();
        std::fs::write(root.join(RUNTIME_EXE), b"runtime").unwrap();
        std::fs::write(root.join(MODEL_REL), b"model").unwrap();
        assert_eq!(bounded_find(&outer, 3, 32), Some(root));
        let _ = std::fs::remove_dir_all(outer);
    }

    #[test]
    fn placeholder_model_is_not_usable() {
        let root = fixture();
        assert_eq!(resolve(&root), Some(root.clone()));
        assert_eq!(usable(root.clone()), None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn reads_steam_library_paths() {
        let windows = "\"libraryfolders\"\n{\n\t\"0\"\n\t{\n\t\t\"path\"\t\t\"C:\\\\Program Files (x86)\\\\Steam\"\n\t\t\"label\"\t\t\"\"\n\t}\n\t\"1\"\n\t{\n\t\t\"path\"\t\t\"D:\\\\SteamLibrary\"\n\t}\n}\n";
        assert_eq!(
            library_paths(windows),
            [
                PathBuf::from(r"C:\Program Files (x86)\Steam"),
                PathBuf::from(r"D:\SteamLibrary")
            ]
        );
        let linux = "\"libraryfolders\"\n{\n\t\"0\"\n\t{\n\t\t\"path\"\t\t\"/home/u/.local/share/Steam\"\n\t}\n}\n";
        assert_eq!(
            library_paths(linux),
            [PathBuf::from("/home/u/.local/share/Steam")]
        );
    }

    #[test]
    fn finds_vive_console_in_a_second_steam_library() {
        let base =
            std::env::temp_dir().join(format!("sranibro_sranipal_steam_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let steam = base.join("Steam");
        let library = base.join("Library");
        let root = library.join("steamapps/common/VIVEDriver/App/SRanipal");
        std::fs::create_dir_all(root.join(MODEL_REL).parent().unwrap()).unwrap();
        std::fs::write(root.join(MODEL_REL), b"model").unwrap();
        std::fs::create_dir_all(steam.join("steamapps")).unwrap();
        std::fs::write(
            steam.join("steamapps/libraryfolders.vdf"),
            format!(
                "\"libraryfolders\"\n{{\n\t\"1\"\n\t{{\n\t\t\"path\"\t\t\"{}\"\n\t}}\n}}\n",
                library.display()
            ),
        )
        .unwrap();
        let found = steam_candidates(&[steam])
            .iter()
            .find_map(|path| resolve(path));
        assert_eq!(found, Some(root));
        let _ = std::fs::remove_dir_all(base);
    }
}
