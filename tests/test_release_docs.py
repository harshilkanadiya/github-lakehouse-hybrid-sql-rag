import json

import httpx

from ingestion.fetch_release_docs import fetch_releases, make_client, write_jsonl


def _release(i: int, draft: bool = False) -> dict:
    return {
        "id": i,
        "tag_name": f"v{i}",
        "name": None,
        "body": f"## Fixes\n- bug {i}",
        "html_url": f"https://github.com/o/r/releases/tag/v{i}",
        "draft": draft,
        "prerelease": False,
        "author": {"login": "dev"},
        "created_at": "2025-01-01T00:00:00Z",
        "published_at": "2025-01-01T00:00:00Z",
    }


def test_fetch_releases_paginates_and_drops_drafts(tmp_path):
    pages = {1: [_release(i) for i in range(100)], 2: [_release(100), _release(101, draft=True)]}

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        headers = {"link": '<https://api.github.com/x?page=2>; rel="next"'} if page == 1 else {}
        return httpx.Response(200, json=pages[page], headers=headers)

    with make_client("dummy", transport=httpx.MockTransport(handler)) as client:
        releases = fetch_releases(client, "o/r")

    assert len(releases) == 101
    assert releases[0]["name"] == "v0"  # falls back to tag when name is empty
    assert releases[0]["repo_name"] == "o/r"

    out = tmp_path / "o__r.jsonl"
    write_jsonl(releases, out)
    lines = out.read_text().splitlines()
    assert len(lines) == 101 and json.loads(lines[-1])["tag_name"] == "v100"
