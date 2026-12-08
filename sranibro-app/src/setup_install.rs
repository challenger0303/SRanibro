//! One-click installs for the Settings → Setup card: the bundled VRCFT module and the
//! eyebrow training environment (uv + Python + CPU PyTorch in the data folder).

use crate::brow_train::{JobLog, PlannedCmd, Stage};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const VRCFT_MODULE_GUID: &str = "4d4b786f-e496-4df9-9421-dae811edff06";
pub const VRCFT_MODULE_ZIP: &str = "SRanibro-VRCFT-module.zip";
/// In `vr_eyebrow` while Install runs: a venv that has python but not yet torch must read as missing.
pub const TRAINING_INSTALL_MARKER: &str = ".sranibro-installing";
pub const TRAINING_ENV_SIZE: &str = if cfg!(windows) { "about 140 MB" } else { "200+ MB" };

// Pinned uv release; bump the URL and hash together (hash from the release's .sha256 file).
#[cfg(all(windows, target_arch = "x86_64"))]
const UV: Option<(&str, &str)> = Some((
    "https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-pc-windows-msvc.zip",
    "b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a",
));
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const UV: Option<(&str, &str)> = Some((
    "https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-unknown-linux-gnu.tar.gz",
    "f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9",
));
#[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "linux", target_arch = "x86_64"))))]
const UV: Option<(&str, &str)> = None;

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

/// Downloads a checksummed uv, then has it create `<vr_eyebrow>/.venv` with Python 3.12 and
/// CPU PyTorch. uv's Python and cache stay under `<data>/tools`. Returns the venv's python.
pub fn install_training_env(log: &JobLog, data: &Path, vr_eyebrow: &Path) -> Result<PathBuf, String> {
    let (url, sha256) = UV.ok_or("no pinned uv build for this platform")?;
    let tools = data.join("tools");
    let uv_dir = tools.join("uv");
    std::fs::create_dir_all(&uv_dir).map_err(|e| format!("{}: {e}", uv_dir.display()))?;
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

    let archive = uv_dir.join(url.rsplit('/').next().unwrap_or("uv-archive"));
    log.run(&cmd(system_tool("curl"), &["-fsSL", "--retry", "2", "-o", &s(&archive), url]))?;
    verify_sha256(&archive, sha256)?;
    log.log("[setup] uv checksum ok");
    log.run(&cmd(system_tool("tar"), &["-xf", &s(&archive), "-C", &s(&uv_dir)]))?;
    let uv = if cfg!(windows) {
        uv_dir.join("uv.exe")
    } else {
        uv_dir.join("uv-x86_64-unknown-linux-gnu").join("uv")
    };

    let venv = vr_eyebrow.join(".venv");
    // Outside .venv and before `uv venv`, so a venv step that fails or is killed still leaves it.
    let marker = vr_eyebrow.join(TRAINING_INSTALL_MARKER);
    std::fs::write(&marker, b"").map_err(|e| format!("{}: {e}", marker.display()))?;
    log.run(&cmd(uv.clone(), &["venv", "--clear", "--managed-python", "--python", "3.12", &s(&venv)]))?;
    let python = crate::config::venv_python_in(vr_eyebrow)
        .ok_or_else(|| format!("uv venv did not create {}", venv.display()))?;
    let requirements = vr_eyebrow.join("requirements.txt");
    let (python_arg, requirements_arg) = (s(&python), s(&requirements));
    let mut args = vec!["pip", "install", "--python", &python_arg];
    if requirements.is_file() {
        args.extend(["-r", &requirements_arg]);
    } else {
        args.extend(["torch", "numpy"]);
    }
    // --index (not --index-url): CPU torch comes from the PyTorch index, anything else from PyPI.
    args.extend(["--index", "https://download.pytorch.org/whl/cpu"]);
    log.run(&cmd(uv, &args))?;
    // Removed only on success, so a failed or interrupted pip keeps Install offered.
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
}
