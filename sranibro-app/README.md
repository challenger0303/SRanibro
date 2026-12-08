# SRanibro application source — v0.1.11-beta

Application UI, configuration, eye processing, calibration, model-gaze integration and recorder source. See [SOURCE-LICENSE.md](SOURCE-LICENSE.md) for the source terms.

Windows requires stable Rust with the MSVC target and Windows SDK. From this directory:

```powershell
cargo test --locked --release --lib
cargo build --locked --release --bin sranibro-rs
cargo test --locked --release --features xr5-only --bin sranibro-xr5-dataset-collector
```

The result is `target/release/sranibro-rs.exe`. Available tracking paths depend on the configured adapters and runtime dependencies. For ready-to-run Windows packages, use the [official releases](https://github.com/challenger0303/SRanibro/releases). User models/runtimes are checked when using their respective tracking paths. Do not copy user settings into distributable packages.

To build the Windows installer with Inno Setup 6.3 or later, extract an official release that supports `service-setup`, extract its VRCFT module ZIP into a `vrcft` folder inside it, then run:

```powershell
iscc "/DSrcDir=<release folder>" /DAppVer=<version> packaging\windows\SRanibro.iss
```

Setup asks for administrator permission once and lets SRanibro stop and start Pimax's Tobii Platform Runtime service without further prompts. The uninstaller removes that permission and starts the service again.

The recorder defaults to a fixed point in SteamVR space while the user moves their head, and saves native Tobii reference directions/status/timing when available. Reference availability is not ground-truth fixation confidence. Hardware eye assignment, coordinate alignment and live accuracy remain separate checks.

Recorder **v0.4.2** adds Squint, Eyebrow up and Eyebrow down prompts. Eyebrow up keeps eye opening unchanged or permits slow relaxed blinks. See the [recording guide](tools/XR5-RECORDER-V042.md) and [Windows recorder release](https://github.com/challenger0303/SRanibro/releases/tag/xr5-recorder-v0.4.2).

## Ubuntu 24.04 XR5 preview

The dedicated Linux target uses `--features xr5-only`. See [Linux package setup and verification limits](packaging/linux-xr5/README-LINUX.md). The ready-to-run preview includes the existing XR5 model and a Linux CPU runtime.

```sh
cargo test --locked --features xr5-only --lib --bin sranibro-rs --message-format short
cargo build --locked --release --features xr5-only --bin sranibro-rs --message-format short
```
