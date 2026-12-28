"""Read prepared shards straight from a Hugging Face dataset repo, one parquet row group at a time.

Remote files are written as `hf://datasets/<owner>/<repo>@<commit>/<path>`. The commit is pinned when shards are
listed, so a run never sees a half-updated dataset. Only the bytes of the requested row group are downloaded.
"""

import hashlib
import io
import os
import random
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, get_token, hf_hub_download, hf_hub_url

PREFIX = "hf://datasets/"
COLUMNS = ["audio", "text", "duration"]
FOOTER_BYTES = 256 * 1024
MIN_FREE_CACHE_GB = 50
RETRY_MINUTES = float(os.environ.get("GEMMA_ASR_RETRY_MINUTES", 30))  # keep retrying an unreachable Hub this long

_sessions = threading.local()


def is_remote(path: str) -> bool:
    return path.startswith("hf://")


def split_url(url: str) -> tuple[str, str | None, str]:
    """hf://datasets/owner/repo[@rev][/path] -> (repo_id, revision, path)"""
    if not url.startswith(PREFIX):
        raise ValueError(f"expected {PREFIX}<owner>/<repo>[@revision], got {url}")
    owner, repo, *rest = url[len(PREFIX):].strip("/").split("/", 2)
    repo, _, rev = repo.partition("@")
    return f"{owner}/{repo}", rev or None, rest[0] if rest else ""


def _session() -> requests.Session:
    """One session per thread and process (connections must not be shared across DataLoader workers)."""
    if getattr(_sessions, "pid", None) != os.getpid():
        _sessions.pid, _sessions.http = os.getpid(), requests.Session()
    return _sessions.http


def _retry(what: str, fn):
    """Retry temporary failures with backoff; missing files and denied access fail at once."""
    t0, delay = time.time(), 1.0
    while True:
        try:
            return fn()
        except (TypeError, ValueError, AttributeError, ImportError):
            raise
        except Exception as e:  # network errors have a different base class in every huggingface_hub version
            resp = getattr(e, "response", None)
            code = getattr(resp, "status_code", None)
            if code in (400, 401, 403, 404, 416) or time.time() - t0 > RETRY_MINUTES * 60:
                raise
            wait = delay * (0.5 + random.random())
            try:
                wait = max(wait, float(resp.headers.get("retry-after", 0)) if resp is not None else 0)
            except ValueError:
                pass
            if delay >= 4:
                print(f"[hub] {what}: {type(e).__name__} {code or ''}, retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
            delay = min(delay * 2, 60.0)


def resolve(url: str) -> str:
    """Pin the revision of hf://datasets/owner/repo to a commit hash."""
    repo, rev, path = split_url(url)
    if rev is None or len(rev) != 40:
        rev = _retry("dataset info", lambda: HfApi().dataset_info(repo, revision=rev)).sha
    return f"{PREFIX}{repo}@{rev}" + (f"/{path}" if path else "")


def list_files(url: str, prefix: str) -> list[str]:
    repo, rev, _ = split_url(resolve(url))
    files = _retry("list files", lambda: HfApi().list_repo_files(repo, repo_type="dataset", revision=rev))
    return [f"{PREFIX}{repo}@{rev}/{f}" for f in sorted(files) if f.startswith(prefix)]


def download(url: str) -> str:
    """Download a whole file into the Hugging Face cache and return its local path."""
    repo, rev, path = split_url(url)
    return _retry(path, lambda: hf_hub_download(repo, path, repo_type="dataset", revision=rev))


def read_range(url: str, start: int | None, length: int) -> bytes:
    """Bytes [start, start+length); start=None reads the last `length` bytes."""
    repo, rev, path = split_url(url)
    http_url = hf_hub_url(repo, path, repo_type="dataset", revision=rev)
    rng = f"bytes=-{length}" if start is None else f"bytes={start}-{start + length - 1}"

    def get():
        token = get_token()
        headers = {"Range": rng, "Accept-Encoding": "identity"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        r = _session().get(http_url, headers=headers, timeout=(20, 60))
        r.raise_for_status()
        if r.status_code != 206 or (start is not None and len(r.content) != length):
            raise EOFError(f"incomplete range reply for {path}: HTTP {r.status_code}, {len(r.content)} bytes")
        return r.content

    return _retry(path, get)


def _footer(url: str) -> pq.FileMetaData:
    tail = read_range(url, None, FOOTER_BYTES)
    if tail[-4:] != b"PAR1":
        raise ValueError(f"{url} is not a parquet file")
    need = int.from_bytes(tail[-8:-4], "little") + 8
    if need > len(tail):
        tail = read_range(url, None, need)
    return pq.read_metadata(io.BytesIO(tail[-need:]))


def read_metadata(files: list[str], threads: int = 16) -> dict[str, pq.FileMetaData]:
    with ThreadPoolExecutor(threads) as ex:
        return dict(zip(files, ex.map(lambda f: _footer(f) if is_remote(f) else pq.read_metadata(f), files)))


class _Window(io.RawIOBase):
    """A read-only file of which only bytes [start, start+len(data)) are available."""

    def __init__(self, data: bytes, start: int, size: int):
        self.data, self.start, self.size, self.pos = data, start, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos if whence == 1 else self.size) + off
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else n
        a = self.pos - self.start
        if a < 0 or a + n > len(self.data):
            raise OSError("read outside the downloaded row group")
        self.pos += n
        return self.data[a : a + n]


def _cached(cache_dir: str, key: str, length: int, fetch) -> bytes:
    path = os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest())
    try:
        with open(path, "rb") as f:
            data = f.read()
        if len(data) == length:
            return data
    except OSError:
        pass
    data = fetch()
    try:  # the cache is only an optimisation: never fail because of it
        os.makedirs(cache_dir, exist_ok=True)
        if shutil.disk_usage(cache_dir).free > MIN_FREE_CACHE_GB * 1e9:
            tmp = f"{path}.{os.getpid()}.{random.random()}"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
    except OSError as e:
        print(f"[hub] cache write failed: {e}", flush=True)
    return data


def read_row_group(path: str, meta: pq.FileMetaData, rg: int, cache_dir: str | None = None) -> list[tuple]:
    """Rows [(audio_bytes, text, duration)] of one row group of a local or remote shard."""
    if not is_remote(path):
        with pq.ParquetFile(path, metadata=meta) as pf:
            t = pf.read_row_group(rg, columns=COLUMNS)
    else:
        g, lo, hi = meta.row_group(rg), None, 0
        for j in range(g.num_columns):
            c = g.column(j)
            if c.path_in_schema.split(".")[0] in COLUMNS:
                a = c.data_page_offset
                if c.has_dictionary_page and c.dictionary_page_offset:
                    a = min(a, c.dictionary_page_offset)
                lo, hi = a if lo is None else min(lo, a), max(hi, a + c.total_compressed_size)

        def fetch():
            return read_range(path, lo, hi - lo)

        data = _cached(cache_dir, f"{path}:{lo}:{hi}", hi - lo, fetch) if cache_dir else fetch()
        t = pq.ParquetFile(_Window(data, lo, hi), metadata=meta, pre_buffer=False).read_row_group(rg, columns=COLUMNS)
    return list(zip(*(t.column(c).to_pylist() for c in COLUMNS)))
