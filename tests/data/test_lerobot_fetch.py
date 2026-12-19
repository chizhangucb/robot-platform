"""Fetching from the hub, against a stand-in server: data files only, a size cap, checked bytes, no token."""

import hashlib
import json

import httpx
import pytest
from rplat.adapters.data_source.lerobot_import import FetchRefused, LeRobotImport, fetch_dataset
from rplat.adapters.data_source._lerobot_fixture import write_dataset

COMMIT = "f" * 40


class Hub:
    """A fake hub: a listing and the bytes of each file. Records every request it gets."""

    def __init__(
        self,
        files: dict[str, bytes],
        listing_extra=(),
        sizes: dict[str, int] | None = None,
        lfs: dict[str, str] | None = None,
        status: int = 200,
        license: str = "mit",
    ):
        self.files, self.requests = files, []
        self.sizes, self.lfs, self.status, self.license = sizes or {}, lfs or {}, status, license
        self.extra = list(listing_extra)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.startswith("/api/datasets/"):
            if self.status != 200:
                return httpx.Response(self.status)
            sib = [
                {
                    "rfilename": n,
                    **({} if self.sizes.get(n, len(b)) is None else {"size": self.sizes.get(n, len(b))}),
                    **({"lfs": {"sha256": self.lfs[n]}} if n in self.lfs else {}),
                }
                for n, b in self.files.items()
            ]
            return httpx.Response(
                200, json={"sha": COMMIT, "cardData": {"license": self.license}, "siblings": sib + self.extra}
            )
        marker = f"/resolve/{COMMIT}/"
        if marker in path:
            name = path.split(marker, 1)[1]
            return httpx.Response(200, content=self.files[name]) if name in self.files else httpx.Response(404)
        return httpx.Response(404)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler), follow_redirects=True)


def dataset_files(tmp_path):
    root = write_dataset(tmp_path / "src", episodes=2, frames=10)
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_fetch_gets_the_data_files_and_the_result_imports(tmp_path):
    files = dataset_files(tmp_path)
    hub = Hub(
        files,
        listing_extra=[
            {"rfilename": "videos/observation.images.up/chunk-000/file-000.mp4", "size": 9_000_000},
            {"rfilename": "load.py", "size": 100},
            {"rfilename": ".gitattributes", "size": 5},
        ],
    )
    got = fetch_dataset("org/name", tmp_path / "dl", client=hub.client())
    assert got.commit == COMMIT and got.root.name == f"org__name@{COMMIT}"
    assert set(got.files) == set(files)
    assert "load.py" in got.skipped and any(s.endswith(".mp4") for s in got.skipped)
    asked = {r.url.path for r in hub.requests if "/resolve/" in r.url.path}
    assert not any(p.endswith((".mp4", ".py")) for p in asked), "never asks for video or code"
    src = LeRobotImport(got.root, origin="hf:org/name", revision=got.commit)
    assert src.provenance()["provenance"] == f"hf:org/name@{COMMIT}" and src.license == "apache-2.0"
    assert len(list(src.episodes(5))) == 2


def test_no_token_or_credential_is_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_not_for_the_hub")
    hub = Hub(dataset_files(tmp_path))
    fetch_dataset("org/name", tmp_path / "dl", client=hub.client())
    assert hub.requests and all("authorization" not in r.headers for r in hub.requests)
    assert all("hf_not_for_the_hub" not in str(r.url) for r in hub.requests)


def test_over_the_limit_nothing_is_fetched(tmp_path):
    files = dataset_files(tmp_path)
    hub = Hub(files, sizes={"data/chunk-000/file-000.parquet": 300_000_000})
    with pytest.raises(FetchRefused, match="over the 200 MB limit"):
        fetch_dataset("org/name", tmp_path / "dl", client=hub.client())
    assert not [r for r in hub.requests if "/resolve/" in r.url.path] and not (tmp_path / "dl").exists()


def test_videos_do_not_count_against_the_limit(tmp_path):
    hub = Hub(dataset_files(tmp_path), listing_extra=[{"rfilename": "videos/a/file-000.mp4", "size": 10**10}])
    assert fetch_dataset("org/name", tmp_path / "dl", client=hub.client()).bytes > 0


def test_a_listed_size_that_is_a_lie_is_caught(tmp_path):
    files = dataset_files(tmp_path)
    name = "data/chunk-000/file-000.parquet"
    hub = Hub(files, sizes={name: len(files[name]) - 10})
    with pytest.raises(FetchRefused, match="more bytes than|got"):
        fetch_dataset("org/name", tmp_path / "dl", client=hub.client())
    assert not list((tmp_path / "dl").rglob("*.parquet"))


@pytest.mark.parametrize("size", [0, None, -1, "12", True, 1.5])
def test_a_listed_size_that_is_zero_missing_or_not_a_count_is_refused(tmp_path, size):
    """Grok pass: a size of 0, or none, turned the byte check off, so any body up to 1 KB was kept."""
    files = dataset_files(tmp_path)
    hub = Hub(files, sizes={"README.md": size})  # 64 bytes: under the old 1 KB slack
    with pytest.raises(FetchRefused, match="README.md"):
        fetch_dataset("org/name", tmp_path / "dl", client=hub.client())
    assert not (tmp_path / "dl").exists() or not any((tmp_path / "dl").rglob("*.md"))


def test_a_file_one_byte_longer_than_listed_is_refused(tmp_path):
    files = dataset_files(tmp_path)
    name = "README.md"
    hub = Hub(files, sizes={name: len(files[name]) - 1})
    with pytest.raises(FetchRefused, match=name):
        fetch_dataset("org/name", tmp_path / "dl", client=hub.client())


def test_a_hash_that_does_not_match_is_refused(tmp_path):
    files = dataset_files(tmp_path)
    name = "data/chunk-000/file-000.parquet"
    hub = Hub(files, lfs={name: "0" * 64})
    with pytest.raises(FetchRefused, match="sha256"):
        fetch_dataset("org/name", tmp_path / "dl", client=hub.client())
    assert not list((tmp_path / "dl").rglob("*.parquet"))


def test_a_matching_hash_is_accepted(tmp_path):
    files = dataset_files(tmp_path)
    name = "data/chunk-000/file-000.parquet"
    hub = Hub(files, lfs={name: hashlib.sha256(files[name]).hexdigest()})
    assert fetch_dataset("org/name", tmp_path / "dl", client=hub.client()).files


@pytest.mark.parametrize(
    "bad",
    [
        "../escape.parquet",
        "data/../../x.parquet",
        "/etc/passwd",
        "data/a b.parquet",
        "data/x.py",
        "meta/info.json.exe",
        "src/evil.py",
        "data/../meta/info.json",
    ],
)
def test_a_file_name_that_is_not_a_data_file_is_never_fetched(tmp_path, bad):
    files = dataset_files(tmp_path)
    hub = Hub(files, listing_extra=[{"rfilename": bad, "size": 10}])
    got = fetch_dataset("org/name", tmp_path / "dl", client=hub.client())
    assert bad in got.skipped and bad not in got.files
    assert not any(bad in r.url.path for r in hub.requests if "/resolve/" in r.url.path)
    assert not (tmp_path / "escape.parquet").exists()


@pytest.mark.parametrize("repo", ["name", "a/b/c", "../x", "org/..", "org/na me", "/org/name", "org/name?x=1", ""])
def test_a_bad_repo_id_is_refused_without_a_request(tmp_path, repo):
    hub = Hub({})
    with pytest.raises(FetchRefused):
        fetch_dataset(repo, tmp_path / "dl", client=hub.client())
    assert hub.requests == []


@pytest.mark.parametrize("rev", ["..", "a/../b", "-x", "a b", ""])
def test_a_bad_revision_is_refused(tmp_path, rev):
    with pytest.raises(FetchRefused):
        fetch_dataset("org/name", tmp_path / "dl", revision=rev, client=Hub({}).client())


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_a_listing_that_is_not_ok_is_refused(tmp_path, status):
    with pytest.raises(FetchRefused, match=str(status)):
        fetch_dataset("org/name", tmp_path / "dl", client=Hub({}, status=status).client())


def test_a_repo_that_is_not_a_lerobot_dataset_is_refused(tmp_path):
    with pytest.raises(FetchRefused, match="does not look like"):
        fetch_dataset("org/name", tmp_path / "dl", client=Hub({"README.md": b"hi"}).client())


def test_a_listing_with_no_commit_hash_is_refused(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"sha": "main", "siblings": []})

    with pytest.raises(FetchRefused, match="commit hash"):
        fetch_dataset("org/name", tmp_path / "dl", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_the_listing_is_asked_for_the_named_revision_and_files_by_commit(tmp_path):
    hub = Hub(dataset_files(tmp_path))
    fetch_dataset("org/name", tmp_path / "dl", revision="refs/pr/3", client=hub.client())
    assert hub.requests[0].url.raw_path.startswith(b"/api/datasets/org/name/revision/refs%2Fpr%2F3")
    assert all(f"/resolve/{COMMIT}/" in r.url.path for r in hub.requests[1:])
    json.dumps([str(r.url) for r in hub.requests])
