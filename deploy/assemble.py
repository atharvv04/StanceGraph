"""Assemble already audited data, assets and hash-pinned wheels for transfer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--wheelhouse", type=Path, action="append", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    frontend = root / "frontend"
    web = frontend / "dist"
    if output.exists() or output.is_relative_to(args.data.resolve()) or output.is_relative_to(web):
        parser.error("Use a fresh directory outside the input trees.")
    registry = json.loads((args.data / "registry.json").read_bytes())
    if registry.get("profile") != "public":
        parser.error("Use an audited public-profile bundle.")
    output.mkdir(parents=True)
    copytree(args.data, output / "data")
    copytree(web, output / "web")
    copy2(args.requirements, output / "requirements.txt")
    for name in ("start.py", "verify.py", "institutional.nginx.conf", "README.md", "DATA_RIGHTS.md"):
        copy2(root / "deploy" / name, output / name)

    wheels = output / "wheels"
    wheels.mkdir()
    for folder in args.wheelhouse:
        for wheel in folder.glob("*.whl"):
            copy2(wheel, wheels / wheel.name)

    packages = json.loads((frontend / "package-lock.json").read_bytes())["packages"]
    notices = output / "frontend-licenses"
    notices.mkdir()
    for name, data in packages.items():
        if not name or data.get("dev"):
            continue
        for file in (frontend / name).iterdir():
            if (file.is_file() and file.suffix.lower() in ("", ".md", ".txt")
                    and file.stem.lower().startswith(("license", "licence", "notice", "copying", "ofl"))):
                flat = name.removeprefix("node_modules/").replace("/", "-") + "-" + file.name
                copy2(file, notices / flat)

    manifest = [{"path": file.relative_to(output).as_posix(), "bytes": file.stat().st_size,
                 "sha256": sha256(file.read_bytes()).hexdigest()}
                for file in sorted(output.rglob("*")) if file.is_file()]
    (output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Assembled {len(manifest)} files ({sum(row['bytes'] for row in manifest):,} bytes).")


if __name__ == "__main__":
    main()

