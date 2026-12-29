"""Exercise the unpacked native release on its GitHub Actions runner."""
import getpass
import json
import os
import subprocess
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

from package_release import PLATFORMS, validate_binary

host = os.environ["RUNNER_OS"]
target = os.environ["RELEASE_TARGET"]
version = os.environ["RELEASE_VERSION"]
name = os.environ["PACKAGE_NAME"]
archive = Path("dist-release") / f"{name}.{os.environ['ARCHIVE_EXTENSION']}"

def command(*args):
    return subprocess.check_output(args, text=True, errors="replace").strip()

def check_image(binary):
    validate_binary(binary, PLATFORMS[target])
    if host == "macOS":
        print(command("otool", "-L", binary))
    elif host == "Linux":
        dependencies = command("ldd", binary)
        if "not found" in dependencies:
            raise SystemExit(f"{binary.name}: missing runtime library\n{dependencies}")
        print(dependencies)

def powershell(script):
    return command("powershell", "-NoProfile", "-NonInteractive", "-Command", script)

def smoke_gui(gui, prefix, stage):
    if host == "Windows" and powershell("[Environment]::UserInteractive") != "True":
        print("GUI launch skipped: no interactive Windows session")
        return
    if host == "macOS" and command("stat", "-f", "%Su", "/dev/console") != getpass.getuser():
        print("GUI launch skipped: runner has no active macOS console session")
        return

    log_path = stage / "gui.log"
    with log_path.open("wb") as log:
        app = subprocess.Popen([*prefix, gui], stdout=log, stderr=subprocess.STDOUT, cwd=stage)
        try:
            for attempt in range(30):
                time.sleep(0.5)
                if app.poll() is not None:
                    raise SystemExit(f"GUI exited with status {app.returncode}\n"
                                     f"{log_path.read_text(errors='replace')}")
                if host == "Linux" and "NMR-READ" in command("xwininfo", "-root", "-tree"):
                    print("GUI opened an NMR-READ window under Xvfb")
                    return
                if host == "Windows":
                    handle = powershell(
                        f"(Get-Process -Id {app.pid} -ErrorAction SilentlyContinue).MainWindowHandle"
                    )
                    if handle not in ("", "0"):
                        print("GUI opened a native Windows window")
                        return
                if host == "macOS" and attempt == 9:
                    print("Packaged macOS GUI remained running for five seconds")
                    return
            raise SystemExit(f"No NMR-READ window appeared\n{log_path.read_text(errors='replace')}")
        finally:
            if app.poll() is None:
                app.terminate()
                try:
                    app.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    app.kill()
                    app.wait()

with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as folder:
    stage = Path(folder)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as package:
            package.extractall(stage)
    else:
        with tarfile.open(archive, "r:gz") as package:
            package.extractall(stage, filter="data")
    root = stage / name
    cli = root / ("nmr-read.exe" if host == "Windows" else "nmr-read")
    if host == "macOS":
        gui = root / "NMR-READ.app" / "Contents" / "MacOS" / "nmr-read-gui"
    else:
        gui = root / ("nmr-read-gui.exe" if host == "Windows" else "nmr-read-gui")
    for binary in (cli, gui):
        check_image(binary)

    prefix = []
    if target == "x86_64-apple-darwin":
        prefix = ["/usr/bin/arch", "-x86_64"]
        probe = subprocess.run([*prefix, "/usr/bin/true"], capture_output=True)
        if probe.returncode:
            print("Intel binaries verified as x86-64; Rosetta unavailable for execution")
            raise SystemExit(0)

    actual_version = command(*prefix, cli, "--version")
    if actual_version != f"nmr-read {version}":
        raise SystemExit(f"Unexpected CLI version: {actual_version}")
    sample = stage / "smoke.csv"
    sample.write_text("ppm,real\n3,0\n2,1\n1,0.2\n0,0\n", encoding="utf-8")
    inspection = json.loads(command(*prefix, cli, "inspect", sample, "--json"))
    if inspection["shape"] != [4] or inspection["domains"] != ["Frequency"]:
        raise SystemExit(f"Could not inspect bundled smoke input: {inspection}")
    print(f"{actual_version} inspected a four-point frequency-domain CSV")
    measurement = json.loads(command(*prefix, cli, "quantify", sample, "--region", "A:3:0",
                                     "--reference", "A", "--target", "3", "--json"))
    if (len(measurement) != 1 or abs(measurement[0]["area"] - 1.2) > 1e-9
            or measurement[0]["relative"] != 3):
        raise SystemExit(f"Unexpected integration result: {measurement}")
    command(*prefix, cli, "analyze2d", "--help")
    print("Verified the packaged CLI's integration and 2D command")
    example = root / "docs/examples/qnmr.nmrflow.json"
    replay = json.loads(command(*prefix, cli, "run", example, "--json"))
    result = replay["samples"][0]["qnmr"]["2"]
    if not (abs(result["purity_percent"] - 98.0) < 0.12 and abs(result["concentration_mm"] - 140.0) < 0.2):
        raise SystemExit(f"Incorrect packaged qNMR result: {result}")
    print("Verified packaged qNMR workflow and concentration")
    smoke_gui(gui, prefix, stage)
