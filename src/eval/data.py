"""Dataset file access. Every benchmark reads raw files from a pinned HF dataset revision.

`data_root` is an optional local mirror laid out as `<root>/<owner>__<name>/<path in repo>`; it is
used for offline machines and for the synthetic test fixtures. Files are never modified.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

csv.field_size_limit(sys.maxsize)


class DataUnavailable(Exception):
    """The dataset (or a file in it) could not be fetched. The message says what to do."""


class UnsupportedLanguage(Exception):
    """The benchmark does not ship this language/split. Not a failure: coverage, not error."""


def fetch(repo: str, path: str, revision: str | None, data_root: str | Path | None = None) -> Path:
    if data_root:
        local = Path(data_root) / repo.replace("/", "__") / path
        if not local.is_file():
            raise DataUnavailable(f"{local} not found in local data root")
        return local
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
        )
    except ImportError as exc:  # pragma: no cover
        raise DataUnavailable("huggingface_hub is required to download datasets") from exc
    try:
        return Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision))
    except GatedRepoError as exc:
        raise DataUnavailable(
            f"{repo} is gated: accept its terms on the Hub and set HF_TOKEN (or run `hf auth login`)"
        ) from exc
    except EntryNotFoundError as exc:
        raise UnsupportedLanguage(f"{repo}@{revision}: no file {path}") from exc
    except (RepositoryNotFoundError, LocalEntryNotFoundError, HfHubHTTPError, OSError) as exc:
        raise DataUnavailable(f"could not fetch {repo}/{path}: {type(exc).__name__}: {exc}") from exc


def read_tsv(path: Path) -> list[dict[str, str]]:
    # newline="" + the csv module is required: fields contain quotes and embedded newlines, so
    # counting lines (or splitting on tabs) gives the wrong number of rows for several languages.
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()
