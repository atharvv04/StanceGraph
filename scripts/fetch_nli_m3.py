"""Fetch two pinned quantized NLI models for the CPU benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen


MODELS = {
    "deberta-xsmall": ("onnx-community/nli-deberta-v3-xsmall-ONNX",
                       "e8b96a58cbfed9e8d43932208db32a2a74a98e51", 90_681_655),
    "multilingual-minilm": ("onnx-community/multilingual-MiniLMv2-L6-mnli-xnli-ONNX",
                            "ca5daf3d11b6c4b3143b1f4602a2edfb64c3ad7e", 107_415_176),
}


def download_one(root, name):
    repo, revision, weight_size = MODELS[name]
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for relative, limit in (("config.json", 16000), ("tokenizer.json", 20_000_000),
                            ("onnx/model_quantized.onnx", weight_size)):
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{relative}"
        destination = directory / Path(relative).name
        partial = destination.with_suffix(".part")
        digest = sha256()
        size = 0
        request = Request(url, headers={"User-Agent": "StanceGraph research benchmark/1.0"})
        with urlopen(request, timeout=45) as response, partial.open("wb") as out:
            while chunk := response.read(1_048_576):
                size += len(chunk)
                if size > limit:
                    raise ValueError(f"download exceeds pinned limit for {relative}")
                digest.update(chunk)
                out.write(chunk)
        if relative.endswith(".onnx") and size != weight_size:
            raise ValueError(f"wrong model size for {name}: {size}")
        partial.replace(destination)
        records.append({"path": destination.name, "source": url, "bytes": size, "sha256": digest.hexdigest()})
    receipt = {"model": repo, "revision": revision, "files": records}
    (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(name, weight_size, digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda name: download_one(args.directory, name), MODELS))
