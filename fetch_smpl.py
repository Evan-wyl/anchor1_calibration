"""Extract only the pinned SMPL rest skeleton from Anchor's release assets."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile
from urllib.request import urlopen

REVISION = "b63cbc26d96be4726896afafa8b116852252eca0"
URL = f"https://huggingface.co/ArchonRobotics/anchor/resolve/{REVISION}/anchor_assets.tar.gz"
ARCHIVE_SHA = "89b492db05500bc1a0620734c137f986255aee8e6459a52adbc214139250b65b"
REST_SHA = "4ae361524e9a94aaee8e47b5cfa17dea56cabff2c7e5086d65e3702daef3205d"
MEMBER = "deploy/utils/teleop/presets/smpl_rest_joints_24.npz"
REST = Path(__file__).resolve().parent / "assets/human/smpl_rest_joints_24.npz"


def extract(blob):
    if hashlib.sha256(blob).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Archive SHA256 differs from Anchor's config/resource_downloads.json")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        member = next(m for m in archive if m.name.removeprefix("./") == MEMBER and m.isfile())
        data = archive.extractfile(member).read()
    if hashlib.sha256(data).hexdigest() != REST_SHA:
        raise ValueError("Skeleton SHA256 differs from Anchor's config/runtime_resources.json")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Existing anchor_assets.tar.gz")
    args = parser.parse_args()
    if REST.exists():
        if hashlib.sha256(REST.read_bytes()).hexdigest() != REST_SHA:
            parser.error(f"Refusing to overwrite a different file at {REST}")
    else:
        if args.archive:
            blob = args.archive.read_bytes()
        else:
            with urlopen(URL, timeout=120) as response:
                blob = response.read()
        data = extract(blob)
        REST.parent.mkdir(parents=True, exist_ok=True)
        with REST.open("xb") as f:
            f.write(data)
    print(REST)
