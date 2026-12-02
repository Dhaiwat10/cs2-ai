# Run this ONCE inside an Administrator PowerShell on your TensorDock Windows GPU VM.
# It enables OpenSSH Server (for remote agent control), installs Python 3.11, Git, FFmpeg,
# and sets up C:\cs2-gemini with CUDA PyTorch + dxcam.

$ErrorActionPreference = "Stop"

Write-Host "==> 1. Enabling OpenSSH Server..."
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType Automatic
if (!(Get-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -DisplayName "OpenSSH Server (sshd)" -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22
}

Write-Host "==> 2. Installing Python 3.11, Git, and FFmpeg via winget..."
winget install -e --id Python.Python.3.11 --silent --accept-package-agreements --accept-source-agreements
winget install -e --id Git.Git --silent --accept-package-agreements --accept-source-agreements
winget install -e --id Gyan.FFmpeg --silent --accept-package-agreements --accept-source-agreements

# Refresh PATH in current shell
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

Write-Host "==> 3. Creating C:\cs2-gemini venv and installing CUDA PyTorch + dependencies..."
New-Item -ItemType Directory -Force -Path C:\cs2-gemini | Out-Null
Set-Location C:\cs2-gemini
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install ultralytics datasets huggingface-hub numpy opencv-python pillow pyyaml tqdm requests python-dotenv dxcam pywin32

Write-Host "==> 4. Done! Next:"
Write-Host "    - Add your Mac's ~/.ssh/id_ed25519.pub to C:\ProgramData\ssh\administrators_authorized_keys"
Write-Host "    - Install Steam + CS2, and set CS2 launch options: -insecure -windowed -noborder -w 1280 -h 720"
