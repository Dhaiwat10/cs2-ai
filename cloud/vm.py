#!/usr/bin/env python3
"""
CLI to manage a GCP Windows GPU VM (NVIDIA L4, g2-standard-4) via gcloud + SSH/SCP.
Commands: create, status, ip, start, stop, ssh, exec, sync, pull, delete
Reads configuration from cs2-gemini/.env or environment variables.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def _cfg(key: str, default: str = "", required: bool = False) -> str:
    val = os.getenv(key, default).strip()
    if required and not val:
        sys.exit(f"Error: {key} is not set. Copy .env.example to .env and fill it in.")
    return val


def _gcloud_base() -> list[str]:
    project = _cfg("GCP_PROJECT", required=True)
    return ["gcloud", "--project", project]


def _instance_args() -> list[str]:
    name = _cfg("GCP_INSTANCE", "cs2-gemini-win")
    zone = _cfg("GCP_ZONE", "us-central1-a")
    return [name, "--zone", zone]


def _get_external_ip() -> str:
    ip = _cfg("VM_SSH_HOST", "")
    if ip:
        return ip
    cmd = _gcloud_base() + [
        "compute",
        "instances",
        "describe",
        *_instance_args(),
        "--format=get(networkInterfaces[0].accessConfigs[0].natIP)",
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    if not out:
        sys.exit("Error: Could not get external IP (is the VM running?).")
    return out


def _ssh_base() -> list[str]:
    host = _get_external_ip()
    port = _cfg("VM_SSH_PORT", "22")
    user = _cfg("VM_SSH_USER", "cs2user")
    key = os.path.expanduser(_cfg("VM_SSH_KEY", "~/.ssh/id_ed25519"))
    cmd = ["ssh", "-p", port, "-o", "StrictHostKeyChecking=accept-new"]
    if key and Path(key).exists():
        cmd += ["-i", key]
    cmd.append(f"{user}@{host}")
    return cmd


def _update_env_var(key: str, value: str) -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    lines = env_file.read_text().splitlines()
    out, found = [], False
    for line in lines:
        if line.strip().startswith(f"{key}="):
            out.append(f"{key}={value}")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"{key}={value}")
    env_file.write_text("\n".join(out) + "\n")


def cmd_create(args: argparse.Namespace) -> None:
    name = _cfg("GCP_INSTANCE", "cs2-gemini-win")
    zones = [z.strip() for z in args.zones.split(",") if z.strip()] if args.zones else [_cfg("GCP_ZONE", "us-central1-a")]
    machine = args.machine_type
    disk_gb = str(args.disk_gb)

    # Create firewall rule for SSH (22) & RDP (3389) if not already present
    fw_check = subprocess.run(
        _gcloud_base() + ["compute", "firewall-rules", "describe", "cs2-gemini-allow-ssh-rdp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if fw_check.returncode != 0:
        subprocess.run(
            _gcloud_base()
            + [
                "compute",
                "firewall-rules",
                "create",
                "cs2-gemini-allow-ssh-rdp",
                "--allow=tcp:22,tcp:3389",
                "--target-tags=cs2-gemini",
                "--description=Allow SSH and RDP for cs2-gemini Windows GPU VM",
            ],
            check=True,
        )

    for zone in zones:
        cmd = _gcloud_base() + [
            "compute",
            "instances",
            "create",
            name,
            "--zone",
            zone,
            f"--machine-type={machine}",
            "--maintenance-policy=TERMINATE",
            "--image-family=windows-2022",
            "--image-project=windows-cloud",
            f"--boot-disk-size={disk_gb}GB",
            "--boot-disk-type=pd-ssd",
            "--tags=cs2-gemini",
        ]
        if args.accelerator:
            cmd += [f"--accelerator={args.accelerator}"]
        if args.spot:
            cmd += ["--provisioning-model=SPOT", "--instance-termination-action=STOP"]

        print(f"Trying zone {zone}...")
        res = subprocess.run(cmd)
        if res.returncode == 0:
            _update_env_var("GCP_ZONE", zone)
            print(f"\nVM created in {zone}! Updated GCP_ZONE={zone} in .env.")
            print("Next, set a Windows password for RDP:")
            print(f"  gcloud --project {_cfg('GCP_PROJECT')} compute reset-windows-password {name} --zone {zone} --user {_cfg('VM_SSH_USER', 'cs2user')}")
            return
        print(f"Zone {zone} unavailable, trying next...")

    sys.exit("All requested zones failed.")


def cmd_status(_args: argparse.Namespace) -> None:
    cmd = _gcloud_base() + [
        "compute",
        "instances",
        "describe",
        *_instance_args(),
        "--format=table(name,zone.basename(),machineType.basename(),status,networkInterfaces[0].accessConfigs[0].natIP:label=EXTERNAL_IP)",
    ]
    subprocess.run(cmd, check=True)


def cmd_ip(_args: argparse.Namespace) -> None:
    print(_get_external_ip())


def cmd_start(_args: argparse.Namespace) -> None:
    cmd = _gcloud_base() + ["compute", "instances", "start", *_instance_args()]
    subprocess.run(cmd, check=True)
    cmd_status(_args)


def cmd_stop(_args: argparse.Namespace) -> None:
    cmd = _gcloud_base() + ["compute", "instances", "stop", *_instance_args()]
    subprocess.run(cmd, check=True)


def cmd_delete(_args: argparse.Namespace) -> None:
    cmd = _gcloud_base() + ["compute", "instances", "delete", *_instance_args(), "--quiet"]
    subprocess.run(cmd, check=True)


def cmd_ssh(_args: argparse.Namespace) -> None:
    os.execvp("ssh", _ssh_base())


def cmd_exec(args: argparse.Namespace) -> None:
    cmd = _ssh_base() + [args.command]
    raise SystemExit(subprocess.call(cmd))


def cmd_sync(args: argparse.Namespace) -> None:
    host = _get_external_ip()
    port = _cfg("VM_SSH_PORT", "22")
    user = _cfg("VM_SSH_USER", "cs2user")
    key = os.path.expanduser(_cfg("VM_SSH_KEY", "~/.ssh/id_ed25519"))
    remote_dir = args.remote_dir

    subprocess.run(
        _ssh_base() + [f'powershell -Command "New-Item -ItemType Directory -Force -Path {remote_dir}"'],
        check=True,
    )
    for sub in ["cloud", "data", "models", "live", "requirements.txt", "README.md"]:
        src = ROOT / sub
        if not src.exists():
            continue
        scp = ["scp", "-P", port, "-r", "-o", "StrictHostKeyChecking=accept-new"]
        if key and Path(key).exists():
            scp += ["-i", key]
        scp += [str(src), f"{user}@{host}:{remote_dir}/"]
        subprocess.run(scp, check=True)
    print(f"Synced code to {user}@{host}:{remote_dir}")


def cmd_pull(args: argparse.Namespace) -> None:
    host = _get_external_ip()
    port = _cfg("VM_SSH_PORT", "22")
    user = _cfg("VM_SSH_USER", "cs2user")
    key = os.path.expanduser(_cfg("VM_SSH_KEY", "~/.ssh/id_ed25519"))
    scp = ["scp", "-P", port, "-r", "-o", "StrictHostKeyChecking=accept-new"]
    if key and Path(key).exists():
        scp += ["-i", key]
    scp += [f"{user}@{host}:{args.remote_path}", args.local_path]
    subprocess.run(scp, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Manage GCP Windows GPU VM for cs2-gemini")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create the GCP Windows GPU VM (g2-standard-4, NVIDIA L4)")
    p_create.add_argument("--machine-type", default="g2-standard-4", help="g2-standard-4 (1x L4 24GB)")
    p_create.add_argument("--accelerator", default=None, help="Optional e.g. type=nvidia-tesla-t4,count=1")
    p_create.add_argument("--zones", default=None, help="Comma-separated zones to try in order")
    p_create.add_argument("--disk-gb", type=int, default=120)
    p_create.add_argument("--spot", action="store_true", help="Use Spot VM (~60 percent cheaper, may preempt)")

    sub.add_parser("status", help="Show VM status and external IP")
    sub.add_parser("ip", help="Print current external IP")
    sub.add_parser("start", help="Power on the VM")
    sub.add_parser("stop", help="Power off the VM (halts GPU/compute billing)")
    sub.add_parser("delete", help="Permanently delete the VM and its disk")
    sub.add_parser("ssh", help="Open interactive SSH session to the Windows VM")

    p_exec = sub.add_parser("exec", help="Run a command on the Windows VM via SSH")
    p_exec.add_argument("command", help="Command string to run remotely")

    p_sync = sub.add_parser("sync", help="Upload cs2-gemini scripts to the Windows VM")
    p_sync.add_argument("--remote-dir", default="C:/cs2-gemini")

    p_pull = sub.add_parser("pull", help="Download a file from the Windows VM")
    p_pull.add_argument("remote_path", help="Remote path, e.g. C:/cs2-gemini/recordings/demo.mp4")
    p_pull.add_argument("local_path", help="Local destination path")

    args = p.parse_args()
    {
        "create": cmd_create,
        "status": cmd_status,
        "ip": cmd_ip,
        "start": cmd_start,
        "stop": cmd_stop,
        "delete": cmd_delete,
        "ssh": cmd_ssh,
        "exec": cmd_exec,
        "sync": cmd_sync,
        "pull": cmd_pull,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
