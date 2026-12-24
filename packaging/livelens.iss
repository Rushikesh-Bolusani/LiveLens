; LiveLens installer (Inno Setup 6.3+). Per-user, no admin. See INSTALLER.md.
; Build:  "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" packaging\livelens.iss
; Without Tesseract:  ISCC /DBundleTesseract=0 packaging\livelens.iss

#define MyAppName "LiveLens"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Bolusani Rushikesh"
#define MyAppExeName "LiveLens.exe"
#define DistDir "D:\Downloads\LiveLens_app_v2\build\dist\LiveLens"
#ifndef BundleTesseract
  #define BundleTesseract 1
#endif
#define TessDir "C:\Program Files\Tesseract-OCR"
#define WebView2Guid "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"

[Setup]
; Keep AppId fixed forever: upgrades and the uninstaller find the install by it.
AppId={{F1248D78-4607-4943-B6BA-2606B12C97BD}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
VersionInfoVersion={#MyAppVersion}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=D:\Downloads\LiveLens_app_v2\build\installer
OutputBaseFilename=LiveLens-{#MyAppVersion}-setup
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
; GitHub Releases caps each file at 2 GiB; the payload compresses to more than that, so split it.
; Output: LiveLens-1.0.0-setup.exe + LiveLens-1.0.0-setup-1.bin, -2.bin, ... (all must sit in one folder).
DiskSpanning=yes
DiskSliceSize=2000000000
LicenseFile=..\LICENSE
InfoBeforeFile=THIRD_PARTY.md
SetupIconFile=..\ui\livelens.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "startup"; Description: "Start with Windows, so Ctrl+Alt+L always works (runs quietly in the tray)"; GroupDescription: "Startup:"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Excludes: "LiveLens-smoke.exe"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "THIRD_PARTY.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
#if BundleTesseract
; Minimal Tesseract 5.4.0 (UB Mannheim build): tesseract.exe + its 26-DLL import closure + English model (~120 MB, ~28 MB compressed).
Source: "{#TessDir}\tesseract.exe"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libLerc.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libarchive-13.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libb2-1.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libbz2-1.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libcrypto-3-x64.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libdeflate.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libexpat-1.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libgcc_s_seh-1.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libgif-7.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libiconv-2.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libjbig-0.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libjpeg-8.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libleptonica-6.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\liblz4.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\liblzma-5.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libopenjp2-7.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libpng16-16.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libsharpyuv-0.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libstdc++-6.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libtesseract-5.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libtiff-6.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libwebp-7.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libwebpmux-3.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libwinpthread-1.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\libzstd.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\zlib1.dll"; DestDir: "{app}\tesseract"; Flags: ignoreversion
Source: "{#TessDir}\tessdata\eng.traineddata"; DestDir: "{app}\tesseract\tessdata"; Flags: ignoreversion
Source: "{#TessDir}\doc\LICENSE"; DestDir: "{app}\tesseract"; DestName: "LICENSE.txt"; Flags: ignoreversion
; libjbig in the Tesseract folder is GPL: ship the licence text (see THIRD_PARTY.md)
Source: "GPL-3.0.txt"; DestDir: "{app}\tesseract"; Flags: ignoreversion
#endif

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon
Name: "{userstartup}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--tray"; Tasks: startup

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent

[Code]
const
  WebView2Url = 'https://developer.microsoft.com/microsoft-edge/webview2/consumer/';
  TesseractUrl = 'https://github.com/UB-Mannheim/tesseract/wiki';

function HasVersion(RootKey: Integer; SubKey: String): Boolean;
var
  V: String;
begin
  Result := RegQueryStringValue(RootKey, SubKey, 'pv', V) and (V <> '') and (V <> '0.0.0.0');
end;

{ Microsoft's documented check: pv under EdgeUpdate\Clients\<runtime GUID>, per-machine (32-bit view) or per-user. }
function WebView2Installed: Boolean;
begin
  Result := HasVersion(HKLM32, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{#WebView2Guid}')
    or HasVersion(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{#WebView2Guid}');
end;

procedure Offer(Msg, Url: String);
var
  Code: Integer;
begin
  if SuppressibleMsgBox(Msg + #13#10#13#10 + 'Open the download page now?', mbInformation, MB_YESNO, IDNO) = IDYES then
    ShellExec('open', Url, '', '', SW_SHOWNORMAL, ewNoWait, Code);
end;

function InitializeSetup: Boolean;
begin
  Result := True;  { never block: the app installs fine, it just needs the runtime before first launch }
  if not WebView2Installed then
    Offer('LiveLens needs the Microsoft Edge WebView2 Runtime, which is not installed on this PC. ' +
          'Install the "Evergreen Bootstrapper" from Microsoft (no admin needed), then start LiveLens.', WebView2Url);
#if !BundleTesseract
  if (FileSearch('tesseract.exe', GetEnv('PATH')) = '') and
     not FileExists(ExpandConstant('{commonpf64}\Tesseract-OCR\tesseract.exe')) then
    Offer('Text mode (OCR) needs Tesseract OCR, which was not found. Everything else works without it.', TesseractUrl);
#endif
end;
