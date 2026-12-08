//! One-click installs for the Settings → Setup card: the bundled VRCFT module and the
//! eyebrow training environment (uv + Python + CPU PyTorch in the data folder).

use crate::brow_train::{JobLog, PlannedCmd, Stage};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const VRCFT_MODULE_GUID: &str = "4d4b786f-e496-4df9-9421-dae811edff06";
pub const VRCFT_MODULE_ZIP: &str = "SRanibro-VRCFT-module.zip";
/// In `vr_eyebrow` while Install runs: a venv that has python but not yet torch must read as missing.
pub const TRAINING_INSTALL_MARKER: &str = ".sranibro-installing";
pub const TRAINING_ENV_SIZE: &str = if cfg!(windows) {
    "about 180 MB download, 650 MB installed"
} else {
    "about 280 MB download, 1 GB installed"
};

// Always the newest uv; its checksum comes from the same release.
// shortcut: checksum guards corruption, not a compromised release; pin again if that matters.
#[cfg(all(windows, target_arch = "x86_64"))]
const UV_ASSET: Option<&str> = Some("uv-x86_64-pc-windows-msvc.zip");
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const UV_ASSET: Option<&str> = Some("uv-x86_64-unknown-linux-gnu.tar.gz");
#[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "linux", target_arch = "x86_64"))))]
const UV_ASSET: Option<&str> = None;

// shortcut: tracks upstream main unpinned; if TinyBrowNet's layers change, bake fails at
// load_state_dict (visible in the training log). Pin a commit if that starts happening.
const VR_EYEBROW_ZIP: &str = "https://github.com/challenger0303/vr_eyebrow/archive/refs/heads/main.zip";
// Not upstream requirements.txt: it pins CUDA torch, which the CPU index does not carry.
const TRAINING_PACKAGES: [&str; 7] =
    ["torch", "torchvision", "numpy", "pandas", "tqdm", "pillow", "opencv-python-headless"];

pub fn vrcft_module_dir() -> Option<PathBuf> {
    std::env::var_os("APPDATA").map(|appdata| {
        PathBuf::from(appdata)
            .join("VRCFaceTracking")
            .join("CustomLibs")
            .join(VRCFT_MODULE_GUID)
    })
}

pub fn bundled_vrcft_zip() -> Option<PathBuf> {
    crate::config::exe_dir().map(|d| d.join(VRCFT_MODULE_ZIP)).filter(|p| p.is_file())
}

/// Extracts the module ZIP's files straight into `dest`, replacing what is there.
pub fn install_vrcft_module(zip_path: &Path, dest: &Path) -> Result<usize, String> {
    let file = std::fs::File::open(zip_path).map_err(|e| format!("{}: {e}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", zip_path.display()))?;
    std::fs::create_dir_all(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    let mut written = 0;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        // Flattened: VRCFT loads from the GUID folder itself, and a bare file name cannot escape it.
        let Some(name) = entry.enclosed_name().and_then(|p| p.file_name().map(PathBuf::from)) else {
            continue;
        };
        if entry.is_dir() {
            continue;
        }
        let target = dest.join(name);
        let mut out = std::fs::File::create(&target).map_err(|e| {
            format!("{}: {e} (close VRCFaceTracking and try again)", target.display())
        })?;
        std::io::copy(&mut entry, &mut out).map_err(|e| format!("{}: {e}", target.display()))?;
        written += 1;
    }
    if written == 0 {
        return Err(format!("{} contains no files", zip_path.display()));
    }
    Ok(written)
}

/// Extracts a GitHub source ZIP into `dest` without its top `<repo>-<branch>/` folder.
/// Files are overwritten in place, so `.venv` and the install marker survive.
pub fn extract_source_zip(zip_path: &Path, dest: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path).map_err(|e| format!("{}: {e}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", zip_path.display()))?;
    // Rejects entries that would land outside `dest` (`../`, absolute paths, escaping symlinks).
    archive
        .extract_unwrapped_root_dir(dest, zip::read::root_dir_common_filter)
        .map_err(|e| format!("{}: {e}", zip_path.display()))
}

/// Removes the symlinks and junctions directly in `dir`, never their targets.
fn remove_links_in(dir: &Path) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        if entry.file_type().is_ok_and(|t| t.is_symlink()) {
            let link = entry.path();
            // Unix unlinks with remove_file; a Windows directory link needs remove_dir.
            std::fs::remove_file(&link)
                .or_else(|_| std::fs::remove_dir(&link))
                .map_err(|e| format!("{}: {e}", link.display()))?;
        }
    }
    Ok(())
}

fn verify_sha256(path: &Path, expected: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let actual = format!("{:x}", Sha256::digest(&bytes));
    if actual != expected {
        let _ = std::fs::remove_file(path);
        return Err(format!(
            "{} failed its checksum (got {actual}); download it again",
            path.display()
        ));
    }
    Ok(())
}

// System32 copies on Windows, so a curl.exe/tar.exe beside SRanibro or on PATH is never picked.
fn system_tool(name: &str) -> PathBuf {
    #[cfg(windows)]
    return crate::sranipal_discovery::system_executable(&format!("{name}.exe"));
    #[cfg(not(windows))]
    PathBuf::from(name)
}

/// Downloads the newest uv (checksummed) and, for the data-folder copy, the vr_eyebrow project;
/// then has uv create `<vr_eyebrow>/.venv` with Python 3.12 and CPU PyTorch. uv's Python and
/// cache stay under `<data>/tools`. Returns the venv's python.
pub fn install_training_env(log: &JobLog, data: &Path, vr_eyebrow: &Path) -> Result<PathBuf, String> {
    let asset = UV_ASSET.ok_or("no uv build for this platform")?;
    let tools = data.join("tools");
    let uv_dir = tools.join("uv");
    std::fs::create_dir_all(&uv_dir).map_err(|e| format!("{}: {e}", uv_dir.display()))?;
    std::fs::create_dir_all(vr_eyebrow).map_err(|e| format!("{}: {e}", vr_eyebrow.display()))?;
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let env = vec![
        ("UV_PYTHON_INSTALL_DIR".to_string(), s(&tools.join("python"))),
        ("UV_CACHE_DIR".to_string(), s(&tools.join("uv-cache"))),
    ];
    let cmd = |program: PathBuf, args: &[&str]| PlannedCmd {
        program,
        args: args.iter().map(|a| a.to_string()).collect(),
        cwd: uv_dir.clone(),
        stage: Stage::Setup,
        env: env.clone(),
    };
    let download = |url: &str, to: &Path| {
        log.run(&cmd(system_tool("curl"), &["-fsSL", "--retry", "2", "-o", &s(to), url]))
    };

    // Outside .venv and before anything is replaced, so a step that fails or is killed still leaves it.
    let marker = vr_eyebrow.join(TRAINING_INSTALL_MARKER);
    std::fs::write(&marker, b"").map_err(|e| format!("{}: {e}", marker.display()))?;

    log.log("[setup] step 1/5: downloading uv");
    let url = format!("https://github.com/astral-sh/uv/releases/latest/download/{asset}");
    let archive = uv_dir.join(asset);
    let sha_file = uv_dir.join(format!("{asset}.sha256"));
    download(&url, &archive)?;
    download(&format!("{url}.sha256"), &sha_file)?;
    let sha = std::fs::read_to_string(&sha_file).map_err(|e| format!("{}: {e}", sha_file.display()))?;
    verify_sha256(&archive, sha.split_whitespace().next().unwrap_or_default())?;
    log.log("[setup] uv checksum ok");
    log.run(&cmd(system_tool("tar"), &["-xf", &s(&archive), "-C", &s(&uv_dir)]))?;
    let uv = if cfg!(windows) {
        uv_dir.join("uv.exe")
    } else {
        uv_dir.join("uv-x86_64-unknown-linux-gnu").join("uv")
    };

    // Only the data-folder copy is ours to refresh; a project folder chosen in Settings is left alone.
    if vr_eyebrow == data.join("vr_eyebrow") {
        log.log("[setup] step 2/5: downloading vr_eyebrow");
        let zip = tools.join("vr_eyebrow-main.zip");
        download(VR_EYEBROW_ZIP, &zip)?;
        extract_source_zip(&zip, vr_eyebrow)?;
        log.log(&format!("[setup] vr_eyebrow updated in {}", vr_eyebrow.display()));
    }
    if !vr_eyebrow.join("train.py").is_file() {
        return Err(format!("no train.py in {}", vr_eyebrow.display()));
    }

    let venv = vr_eyebrow.join(".venv");
    log.log("[setup] step 3/5: installing Python 3.12");
    // Newest Python versions lag torch wheels; 3.12 is supported long-term.
    log.run(&cmd(uv.clone(), &["python", "install", "3.12", "--no-bin", "--no-registry"]))?;
    // uv's minor-version junction (cpython-3.12-…) would become the venv's home, and Windows 11
    // refuses to follow a user-made junction from an elevated process (os error 448).
    remove_links_in(&tools.join("python"))?;
    log.log("[setup] step 4/5: creating the Python environment");
    log.run(&cmd(uv.clone(), &["venv", "--clear", "--managed-python", "--python", "3.12", &s(&venv)]))?;
    let python = crate::config::venv_python_in(vr_eyebrow)
        .ok_or_else(|| format!("uv venv did not create {}", venv.display()))?;
    let python_arg = s(&python);
    let mut args = vec!["pip", "install", "--python", &python_arg];
    args.extend(TRAINING_PACKAGES);
    log.log("[setup] step 5/5: downloading PyTorch and packages (the longest step)");
    // --index (not --index-url): CPU torch comes from the PyTorch index, anything else from PyPI.
    args.extend(["--index", "https://download.pytorch.org/whl/cpu"]);
    log.run(&cmd(uv, &args))?;
    // Removed only on success, so a failed or interrupted install keeps Install offered.
    std::fs::remove_file(&marker).map_err(|e| format!("{}: {e}", marker.display()))?;
    Ok(python)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sranibro-setup-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn checksum_mismatch_aborts_and_removes_the_download() {
        let dir = temp("sha");
        let file = dir.join("uv.zip");
        std::fs::write(&file, b"not uv").unwrap();
        let good = format!("{:x}", Sha256::digest(b"not uv"));
        assert!(verify_sha256(&file, &good).is_ok());
        assert!(verify_sha256(&file, &"0".repeat(64)).is_err());
        assert!(!file.exists(), "a bad download must not be kept");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vrcft_module_extracts_flat_into_custom_libs() {
        let dir = temp("vrcft");
        let zip_path = dir.join(VRCFT_MODULE_ZIP);
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
        let opts = zip::write::SimpleFileOptions::default();
        for name in ["SRanibro/SRanibro.dll", "module.json", "../escape.txt"] {
            zip.start_file(name, opts).unwrap();
            zip.write_all(name.as_bytes()).unwrap();
        }
        zip.finish().unwrap();

        let dest = dir.join("CustomLibs").join(VRCFT_MODULE_GUID);
        assert_eq!(install_vrcft_module(&zip_path, &dest).unwrap(), 2);
        assert_eq!(std::fs::read(dest.join("SRanibro.dll")).unwrap(), b"SRanibro/SRanibro.dll");
        assert!(dest.join("module.json").is_file());
        assert!(!dir.join("CustomLibs").join("escape.txt").exists());
        // Reinstall replaces in place.
        assert_eq!(install_vrcft_module(&zip_path, &dest).unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn source_zip_strips_top_folder_keeps_venv_and_rejects_escapes() {
        let dir = temp("veb");
        let write_zip = |path: &Path, names: &[&str]| {
            let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
            let opts = zip::write::SimpleFileOptions::default();
            for name in names {
                zip.start_file(*name, opts).unwrap();
                zip.write_all(name.as_bytes()).unwrap();
            }
            zip.finish().unwrap();
        };
        let dest = dir.join("vr_eyebrow");
        let venv_py = dest.join(".venv").join("python");
        std::fs::create_dir_all(venv_py.parent().unwrap()).unwrap();
        std::fs::write(&venv_py, b"py").unwrap();
        std::fs::write(dest.join("train.py"), b"old").unwrap();

        let good = dir.join("good.zip");
        write_zip(&good, &["vr_eyebrow-main/train.py", "vr_eyebrow-main/models/net.py"]);
        extract_source_zip(&good, &dest).unwrap();
        assert_eq!(std::fs::read(dest.join("train.py")).unwrap(), b"vr_eyebrow-main/train.py");
        assert!(dest.join("models").join("net.py").is_file());
        assert!(!dest.join("vr_eyebrow-main").exists());
        assert_eq!(std::fs::read(&venv_py).unwrap(), b"py");

        let bad = dir.join("bad.zip");
        write_zip(&bad, &["vr_eyebrow-main/train.py", "vr_eyebrow-main/../../escape.txt"]);
        assert!(extract_source_zip(&bad, &dest).is_err());
        assert!(!dir.join("escape.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(unix)]
    fn python_links_are_removed_but_installs_kept() {
        let dir = temp("links");
        let real = dir.join("cpython-3.12.16-x");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::write(real.join("python"), b"py").unwrap();
        std::os::unix::fs::symlink(&real, dir.join("cpython-3.12-x")).unwrap();
        remove_links_in(&dir).unwrap();
        assert!(!dir.join("cpython-3.12-x").exists());
        assert!(real.join("python").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
