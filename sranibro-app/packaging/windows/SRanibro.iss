#ifndef SrcDir
  #error Pass /DSrcDir=<release folder>
#endif
#ifndef AppVer
  #error Pass /DAppVer=<release version>
#endif

; shortcut: 0.1.12 is the assumed first EXE with service-setup (older EXEs ignore the argument and hang the hidden [Run] step); set it to the real release when it ships.
#define MinExeVersion PackVersionComponents(0, 1, 12, 0)
#define ExeVersion 0
#expr GetPackedVersion(AddBackslash(SrcDir) + "SRanibro.exe", ExeVersion)
#if ComparePackedVersion(ExeVersion, MinExeVersion) < 0
  #error SRanibro.exe is older than the first release with service-setup and service-undo
#endif

[Setup]
AppId={{B890963F-1B0F-489D-9E7D-A72F0D04DFAA}
AppName=SRanibro
AppVersion={#AppVer}
AppPublisher=challenger0303
AppPublisherURL=https://github.com/challenger0303/SRanibro
DefaultDirName={autopf}\SRanibro
DisableProgramGroupPage=yes
PrivilegesRequired=admin
UsedUserAreasWarning=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\..\assets\sranibro.ico
UninstallDisplayIcon={app}\SRanibro.exe
OutputBaseFilename=SRanibro-{#AppVer}-Windows-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SrcDir}\*"; DestDir: "{app}"; Excludes: "\vrcft,\sranibro*.toml"; Flags: ignoreversion recursesubdirs createallsubdirs
; shortcut: {userappdata} is the elevating account's profile; wrong when a standard user enters another admin's password; that user can install {app}\SRanibro-VRCFT-module.zip by hand (USER_GUIDE); move to a per-user first-run copy if that case appears.
Source: "{#SrcDir}\vrcft\*"; DestDir: "{userappdata}\VRCFaceTracking\CustomLibs\4d4b786f-e496-4df9-9421-dae811edff06"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\SRanibro"; Filename: "{app}\SRanibro.exe"
Name: "{autodesktop}\SRanibro"; Filename: "{app}\SRanibro.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SRanibro.exe"; Parameters: "service-setup"; StatusMsg: "Letting SRanibro take the eye tracker from Pimax's Tobii service..."; Flags: runhidden waituntilterminated
Filename: "{app}\SRanibro.exe"; Description: "{cm:LaunchProgram,SRanibro}"; Flags: postinstall nowait skipifsilent

[UninstallRun]
Filename: "{app}\SRanibro.exe"; Parameters: "service-undo"; Flags: runhidden waituntilterminated; RunOnceId: "ServiceUndo"
