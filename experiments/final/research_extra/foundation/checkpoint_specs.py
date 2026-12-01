"""Pinned public model weights for standard-library-only preparation."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

MODELS = {
    "tabicl": {
        "package": "tabicl",
        "file": "tabicl-classifier-v2-20260212.ckpt",
        "sha": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
        "source": "https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-classifier-v2-20260212.ckpt",
    },
    "tabpfn": {
        "package": "tabpfn",
        "file": "tabpfn-v2-classifier.ckpt",
        "sha": "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f",
        "source": "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/275f19d2add9c2c0de38f9ebaded3856599fa2e7/tabpfn-v2-classifier.ckpt",
    },
}

def file_sha256(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    checksum = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def require_sha256(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{path.name} SHA-256 mismatch: expected {expected}, got {actual}")


def ensure_checkpoint(directory, spec):
    destination = directory / spec["file"]
    if destination.exists() or destination.is_symlink():
        require_sha256(destination, spec["sha"])
        return "verified"
    # The temporary file must share the target filesystem for atomic publication.
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, prefix=f".{destination.name}.", suffix=".tmp",
                                delete=False) as handle:
            temporary = Path(handle.name)
            url = spec["source"].replace("/blob/", "/resolve/", 1) + "?download=true"
            request = Request(url, headers={"User-Agent": "wineQual-checkpoints/1.0"})
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
        require_sha256(temporary, spec["sha"])
        if destination.exists() or destination.is_symlink():
            require_sha256(destination, spec["sha"])
            return "verified"
        os.replace(temporary, destination)
        return "downloaded and verified"
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    args = parser.parse_args()
    directory = args.checkpoint_dir
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for spec in MODELS.values():
            status = ensure_checkpoint(directory, spec)
            print(f"{spec['file']}: {status}", flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Checkpoint preparation failed: {error}\n")


if __name__ == "__main__":
    main()
