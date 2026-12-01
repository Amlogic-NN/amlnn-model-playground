#!/usr/bin/env python3
"""Download and install a published AMLNN wheel into a Debian board venv."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.request

from amlnn import WHEEL_URLS

ROOT = Path(__file__).resolve().parents[1]


def run(command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(part) for part in command], check=True)


def board_check():
    release = Path("/etc/os-release")
    info = release.read_text(encoding="utf-8") if release.exists() else ""
    if platform.system() != "Linux" or platform.machine().lower() not in ("aarch64", "arm64"):
        raise RuntimeError("This installer requires a Linux aarch64 board")
    if not any(line.startswith("ID=debian") or
               (line.startswith("ID_LIKE=") and "debian" in line)
               for line in info.splitlines()):
        raise RuntimeError("This installer requires Debian or a Debian-based OS")


def download(profile):
    url = WHEEL_URLS[profile]
    target_dir = ROOT / ".amlnn" / "dist"
    target_dir.mkdir(parents=True, exist_ok=True)
    wheel = target_dir / url.rsplit("/", 1)[-1]
    if wheel.is_file() and wheel.stat().st_size:
        print(f"Using downloaded wheel: {wheel}")
        return wheel
    temp = wheel.with_suffix(wheel.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    print(f"Downloading {url}", flush=True)
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if not temp.stat().st_size:
            raise RuntimeError("Downloaded wheel is empty")
        os.replace(temp, wheel)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {wheel} ({wheel.stat().st_size} bytes)")
    return wheel


def environment(path):
    python = path / "bin" / "python"
    if not python.is_file():
        uv = shutil.which("uv")
        if uv:
            run([uv, "python", "install", "3.10"])
            run([uv, "venv", "--python", "3.10", path])
        else:
            python310 = shutil.which("python3.10")
            if not python310:
                raise RuntimeError("Install uv or Python 3.10 before running this script")
            run([python310, "-m", "venv", path])
    result = subprocess.run([str(python), "-c", "import sys; print(sys.version_info[:2] == (3, 10))"],
                            capture_output=True, text=True, check=True)
    if result.stdout.strip() != "True":
        raise RuntimeError(f"{path} does not use Python 3.10; choose another --venv path")
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=sorted(WHEEL_URLS), default="vision")
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv", help="Virtual environment directory")
    parser.add_argument("--download-only", action="store_true", help="Download wheel without installing")
    parser.add_argument("--with-image", action="store_true", help="Also install Pillow for the vision image demo")
    args = parser.parse_args()
    if args.with_image and args.profile != "vision":
        parser.error("--with-image requires the vision profile")
    if args.with_image and args.download_only:
        parser.error("--with-image cannot be combined with --download-only")
    board_check()
    wheel = download(args.profile)
    if args.download_only:
        return 0
    venv = args.venv if args.venv.is_absolute() else ROOT / args.venv
    python = environment(venv)
    uv = shutil.which("uv")
    if uv:
        run([uv, "pip", "install", "--python", python, wheel])
    else:
        run([python, "-m", "pip", "install", wheel])
    if args.with_image:
        if uv:
            run([uv, "pip", "install", "--python", python, "Pillow"])
        else:
            run([python, "-m", "pip", "install", "Pillow"])
    print(f"Installed {args.profile}. Run with {python}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"install-wheel: {error}", file=sys.stderr)
        sys.exit(1)
