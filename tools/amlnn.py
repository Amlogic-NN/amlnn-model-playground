#!/usr/bin/env python3
"""One entry point for local AMLNN example build environments."""
import argparse
import json
import importlib.util
import os
import platform
from pathlib import Path
import shlex
import socket
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".amlnn" / "config.json"
WHEEL_URLS = {
    "vision": "https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlnn_edge_toolkit_lite-1.0.0-cp310-cp310-linux_aarch64.whl",
    "llm": "https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_toolkit_lite/amlllm_edge_toolkit_lite-1.2.0-cp310-cp310-linux_aarch64.whl",
    "full": "https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/amlnn_toolkit/amlnn_edge_toolkit/amlnn_edge_toolkit-1.0.0-cp310-cp310-linux_aarch64.whl",
}
KEYS = {
    "sdk": "AMLNN_HOME",
    "ndk": "ANDROID_NDK_PATH",
    "yocto_sdk": "YOCTO_SDK_ROOT",
    "gcc": "GCC_COMPILER",
}


def read_config():
    if not CONFIG.exists():
        return {}
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object")
    return {key: data[key] for key in KEYS if isinstance(data.get(key), str)}


def save_config(data):
    CONFIG.parent.mkdir(exist_ok=True)
    CONFIG.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def effective(data):
    values = {key: os.environ.get(env) or data.get(key, "") for key, env in KEYS.items()}
    if not values["sdk"]:
        sibling = ROOT.parent / "amlnn-toolkit" / "amlnn_runtime"
        if sibling.is_dir():
            values["sdk"] = str(sibling)
    return values


def path_check(label, value, suffix=""):
    if not value:
        print(f"FAIL {label}: not configured")
        return False
    path = Path(value).expanduser()
    if suffix:
        path /= suffix
    ok = path.exists()
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {path}")
    return ok


def doctor(values, mode):
    ok = path_check("AMLNN_HOME", values["sdk"], "nn_runtime")
    if not shutil.which("bash"):
        print("FAIL bash: required by example build scripts")
        ok = False
    else:
        print(f"OK   bash: {shutil.which('bash')}")
    if not shutil.which("cmake"):
        print("FAIL cmake: not on PATH")
        ok = False
    else:
        print(f"OK   cmake: {shutil.which('cmake')}")
    if mode == "android":
        ok = path_check("ANDROID_NDK_PATH", values["ndk"], "build/cmake/android.toolchain.cmake") and ok
    elif mode == "yocto":
        ok = path_check("YOCTO_SDK_ROOT", values["yocto_sdk"], "sysroots") and ok
    else:
        compiler = values["gcc"] or "aarch64-none-linux-gnu"
        binary = compiler if compiler.endswith("-gcc") else compiler + "-gcc"
        if not shutil.which(binary):
            print(f"FAIL compiler: {binary} not on PATH")
            ok = False
        else:
            print(f"OK   compiler: {shutil.which(binary)}")
    return ok


def export_env(values, shell):
    for key, env in KEYS.items():
        if not values[key]:
            continue
        value = str(Path(values[key]).expanduser()) if key != "gcc" else values[key]
        if shell == "bash":
            print(f"export {env}={shlex.quote(value)}")
        elif shell == "powershell":
            print(f"$env:{env} = '{value.replace(chr(39), chr(39) * 2)}'")
        else:
            print(f"{env}={value}")



def debian_wheel(values, profile):
    sdk = Path(values["sdk"]).expanduser() if values["sdk"] else None
    toolkit = sdk.parent if sdk else None
    if profile == "full":
        folder = toolkit / "amlnn_toolkit" / "whl" / "aarch64" if toolkit else None
    else:
        name = "amlnn_edge_toolkit_lite" if profile == "vision" else "amlllm_edge_toolkit_lite"
        folder = toolkit / "amlnn_toolkit_lite" / name / "whl" / "aarch64" if toolkit else None
    wheels = sorted(folder.glob("*-cp310-cp310-*.whl")) if folder else []
    return wheels[-1] if wheels else WHEEL_URLS.get(profile)

def doctor_debian(values, profile):
    ok = True
    release = Path("/etc/os-release")
    info = release.read_text(encoding="utf-8") if release.exists() else ""
    is_debian = any(line.startswith(("ID=debian", "ID_LIKE=debian")) or
                    (line.startswith("ID_LIKE=") and "debian" in line)
                    for line in info.splitlines())
    print(f"{'OK  ' if is_debian else 'FAIL'} OS: Debian or Debian-based")
    ok &= is_debian
    arch = platform.machine().lower()
    arch_ok = arch in ("aarch64", "arm64")
    print(f"{'OK  ' if arch_ok else 'FAIL'} CPU: {arch} (wheel requires aarch64)")
    ok &= arch_ok
    version_ok = sys.version_info[:2] == (3, 10)
    print(f"{'OK  ' if version_ok else 'FAIL'} Python: {sys.version.split()[0]} (wheel requires 3.10)")
    ok &= version_ok
    wheel = debian_wheel(values, profile)
    source_ok = bool(wheel)
    if isinstance(wheel, str) and wheel.startswith("https://"):
        try:
            with urllib.request.urlopen(urllib.request.Request(wheel, method="HEAD", headers={"User-Agent": "curl/8.0"}), timeout=8) as response:
                source_ok = response.status == 200
        except Exception as error:
            print(f"Wheel download check failed: {error}", file=sys.stderr)
            source_ok = False
    print(f"{'OK  ' if source_ok else 'FAIL'} {profile} wheel: {wheel or 'no local or published wheel configured'}")
    ok &= source_ok
    return bool(ok)
def main():
    parser = argparse.ArgumentParser(description="Configure, check, and build AMLNN examples")
    sub = parser.add_subparsers(dest="command", required=True)
    configure = sub.add_parser("config", help="Save local paths (environment variables override them)")
    for key in KEYS:
        configure.add_argument("--" + key.replace("_", "-"))
    sub.add_parser("show", help="Show effective configuration")
    env = sub.add_parser("env", help="Print shell activation commands")
    env.add_argument("--shell", choices=["bash", "powershell", "plain"], default="bash")
    check = sub.add_parser("doctor", help="Check selected build environment")
    check.add_argument("--mode", choices=["debian", "android", "linux", "yocto"], default="debian")
    check.add_argument("--profile", choices=["vision", "llm", "full"], default="vision")
    install = sub.add_parser("install", help="Install a Debian board Python wheel into this Python environment")
    install.add_argument("--profile", choices=["vision", "llm", "full"], default="vision")
    link = sub.add_parser("link", help="PC-to-board inference through amlnn-link / nnserver2")
    link.add_argument("action", choices=["list", "infer", "classify"])
    link.add_argument("--transport", choices=["socket", "usb"], default="socket")
    link.add_argument("--host", help="Board IP for socket transport")
    link.add_argument("--port", type=int, default=8308)
    link.add_argument("--model", help="ADLA model path for infer")
    link.add_argument("--input", help="NumPy input for infer, or image path for classify")
    link.add_argument("--topk", type=int, default=5, help="Number of classes shown by classify")
    link.add_argument("--dma", action="store_true", help="Request USB DMA path")
    run = sub.add_parser("run", help="Run a model locally on a Debian board")
    run.add_argument("--model", required=True, help="Local ADLA model")
    run_input = run.add_mutually_exclusive_group(required=True)
    run_input.add_argument("--input", help="Local preprocessed NumPy .npy input tensor")
    run_input.add_argument("--image", help="Image to classify with the bundled MobileNetV2")
    run_input.add_argument("--smoke", action="store_true", help="Generate a neutral tensor to check model execution")
    run.add_argument("--labels", default=str(ROOT / "examples" / "mobilenet" / "model" / "imagenet_labels_1001.txt"))
    run.add_argument("--topk", type=int, default=5)
    run.add_argument("--output", help="Optional .npz output archive")
    build = sub.add_parser("build", help="Build one example using saved environment")
    build.add_argument("example", help="Directory name under examples/")
    build.add_argument("--mode", choices=["android", "linux", "yocto"], required=True)
    build.add_argument("--abi", choices=["arm64-v8a", "armeabi-v7a"], default="arm64-v8a")
    build.add_argument("--bits", choices=["32", "64"], default="64")
    args = parser.parse_args()
    data = read_config()
    if args.command == "config":
        changed = False
        for key in KEYS:
            value = getattr(args, key)
            if value is not None:
                data[key] = str(Path(value).expanduser().resolve()) if key != "gcc" else value
                changed = True
        if not changed:
            parser.error("config requires at least one path option")
        save_config(data)
        print(f"Saved {CONFIG}")
        return 0
    values = effective(data)
    if args.command == "show":
        for key, name in KEYS.items():
            print(f"{name}={values[key] or '(unset)'}")
        return 0
    if args.command == "env":
        export_env(values, args.shell)
        return 0
    if args.command == "doctor":
        return 0 if (doctor_debian(values, args.profile) if args.mode == "debian" else doctor(values, args.mode)) else 1
    if args.command == "install":
        if not doctor_debian(values, args.profile):
            return 1
        wheel = str(debian_wheel(values, args.profile))
        command = (["uv", "pip", "install", "--python", sys.executable, wheel]
                   if shutil.which("uv") else [sys.executable, "-m", "pip", "install", wheel])
        return subprocess.run(command, check=False).returncode
    if args.command == "run":
        model = Path(args.model)
        input_file = Path(args.input) if args.input else None
        image_file = Path(args.image) if args.image else None
        if not model.is_file() or model.suffix.lower() != ".adla":
            print(f"ADLA model does not exist: {model}", file=sys.stderr)
            return 1
        if input_file and (not input_file.is_file() or input_file.suffix.lower() != ".npy"):
            print(f"NumPy input does not exist: {input_file}", file=sys.stderr)
            return 1
        if image_file and not image_file.is_file():
            print(f"Image does not exist: {image_file}", file=sys.stderr)
            return 1
        if args.topk < 1:
            parser.error("--topk must be positive")
        if args.output and Path(args.output).suffix != ".npz":
            parser.error("--output must end in .npz")
        try:
            import numpy as np
            from amlnnlite.api import AMLNNLite
        except ImportError as error:
            print(f"Vision runtime is unavailable: {error}. Install it with: python3 tools/install-wheel.py vision", file=sys.stderr)
            return 1
        nn = AMLNNLite()
        try:
            nn.init_runtime(mode="native")
            nn.load_model(path=str(model.resolve()))
            info = nn.get_tensor_info()
            input_meta = info["inputs"][0]
            expected = tuple(int(x) for x in input_meta["dims"][:input_meta["n_dims"]])
            dtype = np.dtype(input_meta["type_name"].lower())
            if args.smoke:
                fill = input_meta.get("zp", 0) if np.issubdtype(dtype, np.integer) else 0
                tensor = np.full(expected, fill, dtype=dtype)
                print(f"Smoke input: shape={tensor.shape} dtype={tensor.dtype} fill={fill}; this checks execution, not classification accuracy")
            elif image_file:
                try:
                    from PIL import Image
                except ImportError:
                    print("Image input requires Pillow: python3 tools/install-wheel.py vision --with-image", file=sys.stderr)
                    return 1
                if len(expected) != 4 or expected[0] != 1 or expected[3] != 3 or dtype != np.dtype("int8"):
                    print(f"Image demo requires NHWC int8 input; model has {expected} {dtype}", file=sys.stderr)
                    return 1
                scale = float(input_meta["scale"])
                if scale <= 0:
                    print("Model input scale must be positive", file=sys.stderr)
                    return 1
                with Image.open(image_file) as image:
                    pixels = np.asarray(image.convert("RGB").resize((expected[2], expected[1]), Image.Resampling.BILINEAR), dtype=np.float32)
                tensor = np.clip(np.rint((pixels / 255.0) / scale + int(input_meta["zp"])),
                                 -128, 127).astype(np.int8)[None, ...]
            else:
                tensor = np.load(input_file, allow_pickle=False)
            if tensor.shape != expected:
                print(f"Input shape {tensor.shape} does not match model {expected}", file=sys.stderr)
                return 1
            if tensor.dtype != dtype:
                print(f"Input dtype {tensor.dtype} does not match model {dtype}", file=sys.stderr)
                return 1
            outputs = nn.inference(inputs=[tensor])
            if not outputs:
                print("Inference returned no outputs", file=sys.stderr)
                return 1
            for index, output in enumerate(outputs):
                print(f"output {index}: shape={output.shape} dtype={output.dtype}")
            if image_file:
                labels = Path(args.labels).read_text(encoding="utf-8").splitlines()
                scores = np.asarray(outputs[0]).reshape(-1)
                if len(labels) != 1001 or scores.size != len(labels):
                    print(f"Expected 1001 class scores and labels, got {scores.size} and {len(labels)}", file=sys.stderr)
                    return 1
                if np.issubdtype(scores.dtype, np.integer):
                    output_meta = info["outputs"][0]
                    scores = (scores.astype(np.float32) - int(output_meta["zp"])) * float(output_meta["scale"])
                for rank, index in enumerate(np.argsort(scores)[-args.topk:][::-1], 1):
                    print(f"{rank}. {labels[index]} (class {index}, score {scores[index]:.4f})")
            if args.output:
                np.savez(args.output, *outputs)
                print(f"Saved {args.output}")
            return 0
        finally:
            nn.uninit()
    if args.command == "link":
        executable = importlib.util.find_spec("amlnn_link")
        if not executable:
            print("amlnn-link is not installed; run: python -m pip install amlnn-link", file=sys.stderr)
            return 1
        if args.transport == "socket":
            if not args.host:
                parser.error("socket transport requires --host BOARD_IP")
            try:
                with socket.create_connection((args.host, args.port), timeout=3):
                    pass
            except OSError as error:
                print(f"Cannot reach nnserver2 at {args.host}:{args.port}: {error}", file=sys.stderr)
                return 1
            command = [sys.executable, "-m", "amlnn_link", args.host, str(args.port)]
        else:
            command = [sys.executable, "-m", "amlnn_link", "--transport", "usb"]
        if args.dma:
            if args.transport != "usb":
                parser.error("--dma requires --transport usb")
            command += ["--dma"]
        if args.action == "classify":
            if args.transport != "socket":
                parser.error("classify currently supports socket transport only")
            classify = [sys.executable, str(ROOT / "examples" / "mobilenet" / "py" / "link_classify.py"),
                        "--host", args.host, "--port", str(args.port), "--topk", str(args.topk)]
            if args.model:
                classify += ["--model", args.model]
            if args.input:
                classify += ["--image", args.input]
            return subprocess.run(classify, check=False).returncode
        command += [args.action]
        if args.action == "infer":
            if not args.model or not args.input:
                parser.error("infer requires --model and --input")
            if not Path(args.model).is_file() or not Path(args.input).is_file():
                print("Model and input must be existing local files", file=sys.stderr)
                return 1
            if Path(args.input).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
                try:
                    import cv2  # amlnn-link uses OpenCV to read image inputs
                except ImportError:
                    print("Image input requires OpenCV in this PC environment: python -m pip install opencv-python-headless", file=sys.stderr)
                    return 1
            listing = subprocess.run(command[:-1] + ["list"], check=False,
                                     capture_output=True, text=True)
            if listing.returncode:
                print(listing.stderr or listing.stdout, file=sys.stderr)
                return listing.returncode
            model_name = Path(args.model).name
            remote = {}
            for line in listing.stdout.splitlines():
                if line.startswith("  ") and line.endswith(" bytes)"):
                    name, sep, size = line[2:-7].rpartition(" (")
                    if sep and size.isdigit():
                        remote[name] = int(size)
            if model_name in remote and remote[model_name] != Path(args.model).stat().st_size:
                print(f"Board already has {model_name} with a different size; use a unique model filename", file=sys.stderr)
                return 1
            print(f"Loading {model_name} on board (uploads it first if absent)...", flush=True)
            loaded = subprocess.run(command[:-1] + ["load", args.model], check=False,
                                    capture_output=True, text=True)
            print(loaded.stdout, end="")
            print(loaded.stderr, end="", file=sys.stderr)
            if loaded.returncode:
                if "not match" in (loaded.stdout + loaded.stderr):
                    print("Board rejected this ADLA model; check the target chip and runtime compatibility", file=sys.stderr)
                if model_name not in remote:
                    cleanup = subprocess.run(command[:-1] + ["delete", model_name],
                                             check=False, capture_output=True, text=True)
                    if cleanup.returncode == 0 and "Delete successful" in cleanup.stdout:
                        print(f"Removed rejected upload from board: {model_name}", file=sys.stderr)
                return loaded.returncode
            result = subprocess.run(command + [args.model, args.input], check=False,
                                    capture_output=True, text=True)
            print(result.stdout, end="")
            print(result.stderr, end="", file=sys.stderr)
            if result.returncode or "Payload " not in result.stdout:
                print("Inference produced no output payload", file=sys.stderr)
                return result.returncode or 1
            return 0
        return subprocess.run(command, check=False).returncode
    example = ROOT / "examples" / args.example
    if args.example in (".", "..") or Path(args.example).name != args.example or not example.is_dir():
        parser.error("example must name one directory directly under examples/")
    script = example / "cpp" / ("build-android.sh" if args.mode == "android" else "build-linux.sh")
    if not script.is_file():
        parser.error(f"build script not found: {script}")
    if not doctor(values, args.mode):
        return 1
    command = ["bash", str(script)]
    if args.mode == "android":
        command += ["-a", args.abi]
    elif args.mode == "yocto":
        command += ["-m", "yocto", "-b", args.bits, "-s", values["yocto_sdk"]]
    else:
        command += ["-m", "linux", "-b", args.bits]
    process_env = os.environ.copy()
    process_env.update({name: values[key] for key, name in KEYS.items() if values[key]})
    print("Running:", " ".join(shlex.quote(part) for part in command), flush=True)
    return subprocess.run(command, cwd=script.parent, env=process_env, check=False).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"amlnn: {error}", file=sys.stderr)
        sys.exit(2)
