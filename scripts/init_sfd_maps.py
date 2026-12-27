"""
Download the Schlegel, Finkbeiner & Davis (1998) dust maps for `dustmaps`.

Tries `dustmaps.sfd.fetch()` (Harvard Dataverse) first. If that fails, downloads
byte-identical copies from the GitHub mirror used by the `sfdmap` package, and
checks them against their known git blob hashes.
"""

import contextlib
import hashlib
import io
import os
import shutil
import urllib.request
from argparse import ArgumentParser
from pathlib import Path

SFD_MIRROR_URL = "https://github.com/kbarbary/sfddata/raw/master/{filename}"

# git blob hashes (as `git hash-object` / the GitHub API report them).
SFD_GIT_BLOB_HASHES = {
    "SFD_dust_4096_ngp.fits": "df94534e1e2b92ff308295ee364d4682a23e64ae",
    "SFD_dust_4096_sgp.fits": "d783f46849d793b479b4962135c7ff520115d914",
}


def git_blob_hash(path: Path) -> str:
    sha = hashlib.sha1()
    sha.update(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def sfd_files_valid(sfd_dir: Path) -> bool:
    for filename, expected_hash in SFD_GIT_BLOB_HASHES.items():
        path = sfd_dir / filename
        if not path.exists() or git_blob_hash(path) != expected_hash:
            return False
    return True


def download_sfd_from_mirror(sfd_dir: Path, timeout: float = 120.0):
    sfd_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected_hash in SFD_GIT_BLOB_HASHES.items():
        url = SFD_MIRROR_URL.format(filename=filename)
        partial_path = sfd_dir / f"{filename}.part"
        print(f"download {url}")
        with urllib.request.urlopen(url, timeout=timeout) as response:
            with open(partial_path, "wb") as f:
                shutil.copyfileobj(response, f)
        actual_hash = git_blob_hash(partial_path)
        if actual_hash != expected_hash:
            partial_path.unlink()
            msg = f"{filename}: hash {actual_hash} != expected {expected_hash}"
            raise RuntimeError(msg)
        os.replace(partial_path, sfd_dir / filename)  # only complete files land


def init_sfd_dustmaps(
    reset_config: bool = False, data_dir: str = None, skip_existing: bool = False
):
    try:
        from dustmaps.config import config

    except ModuleNotFoundError as e:
        msg = (
            "`dustmaps` not imported properly. try:"
            "\n    \033[33;1mpython3 -m pip install dustmaps\033[0m"
        )
        raise ModuleNotFoundError(msg)

    if reset_config:
        print("reset config")
        config.reset()  # Stop dustmaps config warning in CI

    if data_dir is not None:
        # Saved to ~/.dustmapsrc, so later processes (eg. pytest) use it too.
        config["data_dir"] = str(Path(data_dir).expanduser().resolve())

    from dustmaps.std_paths import data_dir as get_dustmaps_data_dir

    sfd_dir = Path(get_dustmaps_data_dir()) / "sfd"
    if skip_existing and sfd_files_valid(sfd_dir):
        print(f"SFD maps already in {sfd_dir}: skip download")
        return

    print("import sfd")
    from dustmaps import sfd

    print("calling dustmaps.sfd.fetch()")
    # On failure dustmaps prints the server's whole error page (eg. Dataverse's
    # HTML 403 during an outage): capture its output, and replay it only on success.
    fetch_output = io.StringIO()
    try:
        with contextlib.redirect_stdout(fetch_output):
            sfd.fetch()
    except Exception as e:
        print(f"sfd.fetch() failed ({type(e).__name__}: {e}): try GitHub mirror")
        download_sfd_from_mirror(sfd_dir)
    else:
        print(fetch_output.getvalue(), end="")

    if not sfd_files_valid(sfd_dir):
        raise RuntimeError(f"SFD maps in {sfd_dir} missing or corrupt")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--reset-config", default=False, action="store_true")
    parser.add_argument("--data-dir", default=None, help="where dustmaps keeps maps")
    parser.add_argument("--skip-existing", default=False, action="store_true")
    args = parser.parse_args()

    init_sfd_dustmaps(
        reset_config=args.reset_config,
        data_dir=args.data_dir,
        skip_existing=args.skip_existing,
    )
