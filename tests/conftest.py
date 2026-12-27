import copy
import json

import pytest

# Trimmed copy of a real GH Archive IssuesEvent (same shape, fewer payload fields).
VALID_EVENT = {
    "id": "45123456789",
    "type": "IssuesEvent",
    "actor": {"id": 101, "login": "octocat", "url": "https://api.github.com/users/octocat"},
    "repo": {"id": 160919119, "name": "fastapi/fastapi"},
    "payload": {
        "action": "opened",
        "issue": {"number": 12345, "title": "Async middleware breaks streaming", "body": "..."},
    },
    "public": True,
    "created_at": "2025-01-06T15:04:05Z",
    "org": {"id": 156354296, "login": "fastapi"},
}


@pytest.fixture
def valid_event() -> dict:
    return copy.deepcopy(VALID_EVENT)


@pytest.fixture
def valid_line(valid_event) -> bytes:
    return json.dumps(valid_event).encode()
