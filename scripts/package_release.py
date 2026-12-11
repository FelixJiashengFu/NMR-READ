#!/usr/bin/env python3
"""Package already-built NMR-READ native binaries into one platform archive."""

import argparse
from pathlib import Path
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile


PLATFORMS = {
    "x86_64-pc-windows-msvc": "windows-x86_64",
    "x86_64-unknown-linux-gnu": "linux-x86_64",
    "aarch64-apple-darwin": "macos-aarch64",
    "x86_64-apple-darwin": "macos-x86_64",
}
DOCUMENTS = ("README.md", "README.zh-CN.md", "LICENSE-APACHE", "LICENSE-MIT")


def validate_binary(path, platform):
    with path.open("rb") as stream:
        header = stream.read(64)
        valid = False
        if platform.startswith("windows") and len(header) == 64 and header[:2] == b"MZ":
            stream.seek(struct.unpack_from("<I", header, 60)[0])
            pe = stream.read(26)
            if len(pe) == 26 and pe[:4] == b"PE\0\0":
                machine, _, _, _, _, optional_size, flags, magic = struct.unpack_from("<HHIIIHHH", pe, 4)
                valid = (machine == 0x8664 and optional_size >= 2 and magic == 0x20B
                         and bool(flags & 0x2) and not (flags & 0x2000))
        elif platform.startswith("linux") and header[:7] == b"\x7fELF\x02\x01\x01" and len(header) == 64:
            kind, machine = struct.unpack_from("<HH", header, 16)
            entry = struct.unpack_from("<Q", header, 24)[0]
            valid = kind in (2, 3) and machine == 62 and entry != 0
        elif platform.startswith("macos") and header[:4] == b"\xcf\xfa\xed\xfe" and len(header) == 64:
            cpu, _, kind = struct.unpack_from("<III", header, 4)
            expected_cpu = 0x0100000C if platform == "macos-aarch64" else 0x01000007
            valid = cpu == expected_cpu and kind == 2
    if not valid:
        raise ValueError(f"{path} is not a {platform} executable")


def install_binary(source, destination, platform):
    validate_binary(source, platform)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o755)


def create_macos_app(root, build, repo, version, platform):
    bundle = root / "NMR-READ.app"
    contents = bundle / "Contents"
    gui = contents / "MacOS/nmr-read-gui"
    install_binary(build / gui.name, gui, platform)
    resources = contents / "Resources"
    resources.mkdir()
    # Render the repository artwork using the macOS image tools bundled with the runner.
    png = root.parent / "icon.png"
    subprocess.run(["sips", "-s", "format", "png", "-z", "512", "512",
                    str(repo / "docs/assets/logo.svg"), "--out", str(png)], check=True)
    subprocess.run(["sips", "-s", "format", "icns", str(png), "--out",
                    str(resources / "NMR-READ.icns")], check=True)
    numeric_version = re.match(r"\d+\.\d+\.\d+", version).group()
    info = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleExecutable": gui.name,
        "CFBundleIconFile": "NMR-READ.icns",
        "CFBundleIdentifier": "io.github.FelixJiashengFu.NMR-READ",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "NMR-READ",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": numeric_version,
        "CFBundleVersion": numeric_version,
        "NSHighResolutionCapable": True,
    }
    with (contents / "Info.plist").open("wb") as plist:
        plistlib.dump(info, plist)
    subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", str(bundle)], check=True)
    subprocess.run(["codesign", "--verify", "--strict", str(bundle)], check=True)
    return gui


def write_archive(root, archive, executables):
    files = sorted(path for path in root.rglob("*") if path.is_file())
    expected = {path.relative_to(root.parent).as_posix(): path in executables for path in files}
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
            for path in files:
                name = path.relative_to(root.parent).as_posix()
                member = zipfile.ZipInfo.from_file(path, name)
                member.create_system = 3
                member.compress_type = zipfile.ZIP_DEFLATED
                member.external_attr = (stat.S_IFREG | (0o755 if expected[name] else 0o644)) << 16
                with path.open("rb") as source, output.open(member, "w") as dest:
                    shutil.copyfileobj(source, dest)
        with zipfile.ZipFile(archive) as result:
            if result.testzip() is not None:
                raise ValueError(f"CRC verification failed for {archive}")
            members = [(m.filename, m.external_attr >> 16) for m in result.infolist()]
    else:
        with tarfile.open(archive, "w:gz") as output:
            for path in files:
                name = path.relative_to(root.parent).as_posix()
                member = output.gettarinfo(str(path), name)
                member.mode = 0o755 if expected[name] else 0o644
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                with path.open("rb") as source:
                    output.addfile(member, source)
        with tarfile.open(archive, "r:gz") as result:
            members = [(m.name, m.mode) for m in result.getmembers()]
    if (len(members) != len(expected) or set(name for name, _ in members) != expected.keys()
            or any(bool(mode & 0o111) != expected[name] for name, mode in members)):
        raise ValueError(f"Archive contents or executable modes did not verify for {archive}")


def package(repo, target, version, output):
    platform = PLATFORMS[target]
    is_macos = platform.startswith("macos")
    if is_macos and sys.platform != "darwin":
        raise ValueError("The macOS app bundle requires a macOS packaging runner")
    suffix = ".exe" if platform.startswith("windows") else ""
    extension = ".zip" if suffix else ".tar.gz"
    name = f"NMR-READ-v{version}-{platform}"
    build = repo / "target" / target / "release"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp) / name
        root.mkdir()
        cli = root / f"nmr-read{suffix}"
        install_binary(build / cli.name, cli, platform)
        if is_macos:
            gui = create_macos_app(root, build, repo, version, platform)
        else:
            gui = root / f"nmr-read-gui{suffix}"
            install_binary(build / gui.name, gui, platform)
        for document in DOCUMENTS:
            shutil.copyfile(repo / document, root / document)
        shutil.copytree(repo / "docs", root / "docs", ignore=shutil.ignore_patterns(".*", "__pycache__"))
        archive = root.parent / (name + extension)
        write_archive(root, archive, {cli, gui})
        return archive.replace(output / archive.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=PLATFORMS, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z][0-9A-Za-z.+-]*)?", args.version):
        parser.error("--version must be a numeric release version such as 0.1.0")
    try:
        print(package(Path.cwd(), args.target, args.version, args.output.resolve()))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Packaging failed: {error}\n")


if __name__ == "__main__":
    main()
