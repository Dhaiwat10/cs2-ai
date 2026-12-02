# GCP Windows startup script: expand C: to 120GB, enable OpenSSH Server, authorize SSH key.
$ErrorActionPreference = "Continue"

# 1. Expand C: partition to full 120GB disk
try {
    $maxSize = (Get-PartitionSupportedSize -DriveLetter C).SizeMax
    Resize-Partition -DriveLetter C -Size $maxSize
} catch {}

# 2. Install & start OpenSSH Server
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType Automatic
if (!(Get-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -DisplayName "OpenSSH Server (sshd)" -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22
}

# 3. Authorize your ed25519 public key for Administrators (replace with your ~/.ssh/id_ed25519.pub)
$pubKey = "<YOUR_SSH_PUBLIC_KEY>"
$authPath = "C:\ProgramData\ssh\administrators_authorized_keys"
New-Item -ItemType Directory -Force -Path "C:\ProgramData\ssh" | Out-Null
Set-Content -Path $authPath -Value $pubKey -Encoding ascii
icacls $authPath /inheritance:r /grant "Administrators:F" /grant "SYSTEM:F" | Out-Null

# 4. Set PowerShell as default OpenSSH shell
New-ItemProperty -Path "HKLM:\SOFTWARE\OpenSSH" -Name DefaultShell -Value "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" -PropertyType String -Force | Out-Null
Restart-Service sshd
