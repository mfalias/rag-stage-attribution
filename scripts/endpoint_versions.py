"""The endpoint's version report (build step 6): endpoint spec §3, annotations 6a and 19a.

version_record() collects one side's record in-process: the interpreter, the platform, the
version of every distribution requirements.txt names, numpy's BLAS and LAPACK name and
version, the sha256 of requirements.txt, the commit and base image digest from the
environment, and the locale's encoding. Every value is whitelisted and shape-checked, so no
library path, document id or query id enters it; a value that cannot be read is null.

compare_versions() names the fields that differ between host and container, and the fields
null on either side, the host's base_image_digest exempt. It never raises: a difference is
reported, never refused (§3).
"""

from collections.abc import Mapping
from importlib import metadata  # noqa: F401
from pathlib import Path

CODE_COMMIT_ENV = "CODE_COMMIT"
BASE_IMAGE_DIGEST_ENV = "BASE_IMAGE_DIGEST"
FIELDS = ("python", "platform", "packages", "blas", "lapack", "requirements_sha256",
          "code_commit", "base_image_digest", "preferred_encoding", "utf8_mode")


def requirement_names(path: Path) -> list[str]:
    """Distribution names from name==version lines, in file order; comments, blank lines
    and lines without == are skipped."""
    raise NotImplementedError


def version_record(requirements_path: Path, environ: Mapping[str, str],
                   numpy_config: Mapping | None = None) -> dict:
    """One side's record with exactly FIELDS. numpy_config defaults to
    numpy.show_config(mode="dicts"); only each backend's name and version are kept."""
    raise NotImplementedError


def compare_versions(host: Mapping, container: Mapping) -> dict[str, list[str]]:
    """{"differ": [...], "null": [...]}, each sorted. Dict fields compare key by key
    ("packages.numpy"); null names carry the side ("host.code_commit"). base_image_digest
    is not compared, and is exempt from the null list on the host side. Never raises."""
    raise NotImplementedError
