$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

Write-Host "==> 1. Installing Python 3.11.9..."
if (!(Test-Path "C:\Program Files\Python311\python.exe")) {
    Invoke-WebRequest "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -OutFile "C:\Windows\Temp\python311.exe"
    Start-Process -FilePath "C:\Windows\Temp\python311.exe" -ArgumentList "/quiet InstallAllUsers=1 PrependPath=1 Include_test=0" -Wait
    Remove-Item "C:\Windows\Temp\python311.exe" -Force -ErrorAction SilentlyContinue
}
$py = "C:\Program Files\Python311\python.exe"
& $py --version

Write-Host "==> 2. Installing FFmpeg..."
if (!(Test-Path "C:\ffmpeg\bin\ffmpeg.exe")) {
    Invoke-WebRequest "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile "C:\Windows\Temp\ffmpeg.zip"
    Expand-Archive "C:\Windows\Temp\ffmpeg.zip" -DestinationPath "C:\Windows\Temp\ffmpeg_ext" -Force
    $inner = Get-ChildItem "C:\Windows\Temp\ffmpeg_ext" -Directory | Select-Object -First 1
    New-Item -ItemType Directory -Force -Path "C:\ffmpeg" | Out-Null
    Copy-Item "$($inner.FullName)\*" "C:\ffmpeg" -Recurse -Force
    $mp = [Environment]::GetEnvironmentVariable("Path", "Machine")
    if ($mp -notlike "*C:\ffmpeg\bin*") {
        [Environment]::SetEnvironmentVariable("Path", "$mp;C:\ffmpeg\bin", "Machine")
    }
    Remove-Item "C:\Windows\Temp\ffmpeg.zip","C:\Windows\Temp\ffmpeg_ext" -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "==> 3. Installing Steam..."
if (!(Test-Path "C:\Program Files (x86)\Steam\steam.exe")) {
    Invoke-WebRequest "https://cdn.fastly.steamstatic.com/client/installer/SteamSetup.exe" -OutFile "C:\Windows\Temp\SteamSetup.exe"
    Start-Process -FilePath "C:\Windows\Temp\SteamSetup.exe" -ArgumentList "/S" -Wait
    Remove-Item "C:\Windows\Temp\SteamSetup.exe" -Force -ErrorAction SilentlyContinue
}

Write-Host "==> 4. Creating C:\cs2-gemini\.venv and installing CUDA PyTorch + deps..."
Set-Location C:\cs2-gemini
if (!(Test-Path "C:\cs2-gemini\.venv\Scripts\python.exe")) {
    & $py -m venv .venv
}
$vpy = "C:\cs2-gemini\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
& $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $vpy -m pip install ultralytics datasets huggingface-hub numpy opencv-python pillow pyyaml tqdm requests python-dotenv dxcam pywin32

Write-Host "==> 5. Checking nvidia-smi..."
nvidia-smi
Write-Host "==> ALL APPS INSTALLED!"
