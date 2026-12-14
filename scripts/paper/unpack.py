"""Make a separate, uncompressed copy of the analysis export."""

import gzip
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

from common import study_paths


def unpack(data, output):
    if output.exists():
        raise FileExistsError(f"Unpack destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".unpack-", dir=output.parent) as temporary:
        staging = Path(temporary) / "export"
        for source in data.rglob("*"):
            if not source.is_file():
                continue
            destination = staging / source.relative_to(data)
            if source.suffix == ".gz":
                destination = destination.with_suffix("")
                stream = gzip.open(source, "rb")
            else:
                stream = source.open("rb")
            with stream:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as target:
                    copyfileobj(stream, target, length=1024 * 1024)
        if output.exists():
            raise FileExistsError(f"Unpack destination already exists: {output}")
        staging.rename(output)


def main():
    data, output = study_paths(__doc__)
    unpack(data, output)
    print(f"Uncompressed export saved to {output}")


if __name__ == "__main__":
    main()
