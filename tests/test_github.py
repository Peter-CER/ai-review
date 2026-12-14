import io
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from ai_reviewer.github import (
    MAX_RETRIES,
    CommentKind,
    GitHubClient,
    GitHubError,
    InlineComment,
    NotFoundError,
    RateLimitError,
    TarballError,
)
from ai_reviewer.models import FileStatus

API = "https://api.github.com"
REPO = "octo/app"
TOKEN = "ghp_supersecrettoken"
FIXTURES = Path(__file__).parent / "fixtures" / "github"


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def gh(sleeps: list[float]) -> Iterator[GitHubClient]:
    with GitHubClient(TOKEN, sleep=sleeps.append) as client:
        yield client


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=API, assert_all_called=False) as router:
        yield router


def comment_json(id_: int, login: str, body: str, **extra: Any) -> dict[str, Any]:
    return {"id": id_, "user": {"login": login}, "body": body} | extra


# --- reading


def test_get_pull_request(gh: GitHubClient, api: respx.MockRouter) -> None:
    route = api.get(f"/repos/{REPO}/pulls/7").respond(json=fixture("pull.json"))
    pr = gh.get_pull_request(REPO, 7)
    assert (pr.number, pr.title, pr.body, pr.author) == (7, "Add mean() helper", "", "alice")
    assert pr.head_sha.startswith("headsha")
    assert (pr.base_ref, pr.base_sha[:7]) == ("main", "basesha")
    request = route.calls.last.request
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert request.headers["X-GitHub-Api-Version"] == "2022-11-28"


def test_get_files_follows_pagination(gh: GitHubClient, api: respx.MockRouter) -> None:
    next_url = f"{API}/repositories/1/pulls/7/files?per_page=100&page=2"
    api.get(f"/repos/{REPO}/pulls/7/files", params={"per_page": "100"}).respond(
        json=fixture("files_page1.json"), headers={"Link": f'<{next_url}>; rel="next"'}
    )
    api.get(next_url).respond(json=fixture("files_page2.json"))
    files = gh.get_files(REPO, 7)
    assert [f.path for f in files] == ["calc.py", "logo.png", "src/new_name.py"]
    assert files[0].patch is not None and files[0].patch.startswith("@@")
    assert files[1].patch is None
    assert (files[2].status, files[2].previous_path) == (FileStatus.RENAMED, "src/old_name.py")


def test_pagination_over_three_pages(gh: GitHubClient, api: respx.MockRouter) -> None:
    pages = [f"{API}/repositories/1/issues/7/comments?page={n}" for n in (2, 3)]
    api.get(f"/repos/{REPO}/issues/7/comments").respond(
        json=[comment_json(1, "a", "one")], headers={"Link": f'<{pages[0]}>; rel="next"'}
    )
    api.get(pages[0]).respond(
        json=[comment_json(2, "b", "two")],
        headers={"Link": f'<{pages[1]}>; rel="next", <{pages[0]}>; rel="prev"'},
    )
    api.get(pages[1]).respond(json=[comment_json(3, "c", "three")])
    api.get(f"/repos/{REPO}/pulls/7/comments").respond(json=[])
    assert [c.id for c in gh.list_comments(REPO, 7)] == [1, 2, 3]


def test_list_comments_merges_issue_and_review_comments(
    gh: GitHubClient, api: respx.MockRouter
) -> None:
    api.get(f"/repos/{REPO}/issues/7/comments").respond(json=[comment_json(1, "alice", "hi")])
    api.get(f"/repos/{REPO}/pulls/7/comments").respond(
        json=[comment_json(2, "bot", "nit", path="a.py", line=3, in_reply_to_id=None)]
    )
    comments = gh.list_comments(REPO, 7)
    assert [(c.id, c.kind) for c in comments] == [(1, CommentKind.ISSUE), (2, CommentKind.REVIEW)]
    assert (comments[1].path, comments[1].line) == ("a.py", 3)


def test_get_file_returns_raw_content(gh: GitHubClient, api: respx.MockRouter) -> None:
    route = api.get(f"/repos/{REPO}/contents/.ai-review.yml", params={"ref": "main"}).respond(
        text="review:\n  language: sk\n"
    )
    assert gh.get_file(REPO, ".ai-review.yml", "main") == "review:\n  language: sk\n"
    assert route.calls.last.request.headers["Accept"] == "application/vnd.github.raw+json"


def test_get_file_missing_returns_none(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get(f"/repos/{REPO}/contents/.ai-review.yml").respond(404, json={"message": "Not Found"})
    assert gh.get_file(REPO, ".ai-review.yml", "main") is None


def test_get_permission(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get(f"/repos/{REPO}/collaborators/alice/permission").respond(
        json={"permission": "write", "role_name": "maintain", "user": {"login": "alice"}}
    )
    assert gh.get_permission(REPO, "alice") == "write"


def test_get_authenticated_login(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get("/user").respond(json={"login": "review-bot", "id": 9})
    assert gh.get_authenticated_login() == "review-bot"


# --- CI logs


def test_failed_job_log_returns_last_lines(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get(f"/repos/{REPO}/commits/abc/check-runs").respond(json=fixture("check_runs.json"))
    log_text = "\n".join(f"line {n}" for n in range(1, 501))
    api.get(f"/repos/{REPO}/actions/jobs/13/logs").respond(text=log_text)
    result = gh.get_failed_job_log(REPO, "abc", max_lines=3)
    assert result == "Failed job: test\nline 498\nline 499\nline 500"


def test_failed_job_log_follows_redirect_without_leaking_token(
    gh: GitHubClient, api: respx.MockRouter
) -> None:
    api.get(f"/repos/{REPO}/commits/abc/check-runs").respond(json=fixture("check_runs.json"))
    blob = "https://results.example.net/logs/13?sig=signed"
    api.get(f"/repos/{REPO}/actions/jobs/13/logs").respond(302, headers={"Location": blob})
    blob_route = api.get(blob).respond(text="boom")
    assert gh.get_failed_job_log(REPO, "abc") == "Failed job: test\nboom"
    assert "Authorization" not in blob_route.calls.last.request.headers


def test_no_failed_job_returns_none(gh: GitHubClient, api: respx.MockRouter) -> None:
    runs = {"total_count": 1, "check_runs": [fixture("check_runs.json")["check_runs"][0]]}
    api.get(f"/repos/{REPO}/commits/abc/check-runs").respond(json=runs)
    assert gh.get_failed_job_log(REPO, "abc") is None


# --- writing


def test_create_review_posts_one_comment_review(gh: GitHubClient, api: respx.MockRouter) -> None:
    route = api.post(f"/repos/{REPO}/pulls/7/reviews").respond(json={"id": 55})
    comments = [
        InlineComment(path="a.py", line=3, body="one"),
        InlineComment(path="b.py", line=9, start_line=7, body="two"),
    ]
    assert gh.create_review(REPO, 7, "sha1", comments, "summary") == 55
    sent = json.loads(route.calls.last.request.content)
    assert sent["event"] == "COMMENT"
    assert sent["commit_id"] == "sha1"
    assert sent["comments"] == [
        {"path": "a.py", "line": 3, "side": "RIGHT", "body": "one"},
        {"path": "b.py", "line": 9, "start_line": 7, "side": "RIGHT", "body": "two"},
    ]


MARKER = "<!-- ai-review:summary -->"


def test_upsert_creates_comment_when_marker_missing(
    gh: GitHubClient, api: respx.MockRouter
) -> None:
    api.get(f"/repos/{REPO}/issues/7/comments").respond(json=[comment_json(1, "alice", "hi")])
    post = api.post(f"/repos/{REPO}/issues/7/comments").respond(201, json={"id": 77})
    assert gh.upsert_issue_comment(REPO, 7, MARKER, f"new {MARKER}", author="review-bot") == 77
    assert json.loads(post.calls.last.request.content) == {"body": f"new {MARKER}"}


def test_upsert_updates_existing_comment(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get(f"/repos/{REPO}/issues/7/comments").respond(
        json=[comment_json(1, "alice", "hi"), comment_json(2, "review-bot", f"old {MARKER}")]
    )
    patch = api.patch(f"/repos/{REPO}/issues/comments/2").respond(json={"id": 2})
    post = api.post(f"/repos/{REPO}/issues/7/comments")
    assert gh.upsert_issue_comment(REPO, 7, MARKER, f"new {MARKER}", author="Review-Bot") == 2
    assert json.loads(patch.calls.last.request.content) == {"body": f"new {MARKER}"}
    assert not post.called


def test_upsert_ignores_marker_in_other_users_comment(
    gh: GitHubClient, api: respx.MockRouter
) -> None:
    api.get(f"/repos/{REPO}/issues/7/comments").respond(
        json=[comment_json(1, "mallory", f"pasted {MARKER}")]
    )
    patch = api.patch(f"/repos/{REPO}/issues/comments/1")
    api.post(f"/repos/{REPO}/issues/7/comments").respond(201, json={"id": 8})
    assert gh.upsert_issue_comment(REPO, 7, MARKER, "body", author="review-bot") == 8
    assert not patch.called


def test_reply_to_review_comment(gh: GitHubClient, api: respx.MockRouter) -> None:
    route = api.post(f"/repos/{REPO}/pulls/7/comments/50/replies").respond(201, json={"id": 51})
    assert gh.reply_to_review_comment(REPO, 7, 50, "done") == 51
    assert json.loads(route.calls.last.request.content) == {"body": "done"}


@pytest.mark.parametrize(
    ("kind", "path"),
    [
        (CommentKind.ISSUE, f"/repos/{REPO}/issues/comments/5/reactions"),
        (CommentKind.REVIEW, f"/repos/{REPO}/pulls/comments/5/reactions"),
    ],
)
def test_add_reaction(
    gh: GitHubClient, api: respx.MockRouter, kind: CommentKind, path: str
) -> None:
    route = api.post(path).respond(201, json={"id": 1, "content": "eyes"})
    gh.add_reaction(REPO, 5, kind, "eyes")
    assert json.loads(route.calls.last.request.content) == {"content": "eyes"}


# --- retries and errors


@pytest.mark.parametrize("status", [500, 502, 503, 429])
def test_retries_then_succeeds(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float], status: int
) -> None:
    api.get("/user").mock(
        side_effect=[
            httpx.Response(status),
            httpx.Response(status),
            httpx.Response(200, json={"login": "x"}),
        ]
    )
    assert gh.get_authenticated_login() == "x"
    assert sleeps == [1.0, 2.0]


def test_retries_network_errors(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    api.get("/user").mock(
        side_effect=[httpx.ConnectError("boom"), httpx.Response(200, json={"login": "x"})]
    )
    assert gh.get_authenticated_login() == "x"
    assert sleeps == [1.0]


def test_network_error_after_retries(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    api.get("/user").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(GitHubError, match="network error"):
        gh.get_authenticated_login()
    assert len(sleeps) == MAX_RETRIES


def test_honours_retry_after(gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]) -> None:
    api.get("/user").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json={"login": "x"}),
        ]
    )
    gh.get_authenticated_login()
    assert sleeps == [7.0]


def test_rate_limit_after_retries(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    route = api.get("/user").respond(429, json={"message": "API rate limit exceeded"})
    with pytest.raises(RateLimitError, match="429 API rate limit exceeded"):
        gh.get_authenticated_login()
    assert route.call_count == MAX_RETRIES + 1
    assert len(sleeps) == MAX_RETRIES


def test_primary_rate_limit_is_not_retried(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    route = api.get("/user").respond(
        403, headers={"x-ratelimit-remaining": "0"}, json={"message": "rate limit"}
    )
    with pytest.raises(RateLimitError):
        gh.get_authenticated_login()
    assert route.call_count == 1
    assert sleeps == []


def test_long_retry_after_is_not_waited_for(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    api.get("/user").respond(429, headers={"Retry-After": "3600"})
    with pytest.raises(RateLimitError):
        gh.get_authenticated_login()
    assert sleeps == []


def test_not_found(gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]) -> None:
    api.get(f"/repos/{REPO}/pulls/999").respond(404, json={"message": "Not Found"})
    with pytest.raises(NotFoundError) as info:
        gh.get_pull_request(REPO, 999)
    assert info.value.status == 404
    assert sleeps == []


def test_client_errors_are_not_retried(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    api.post(f"/repos/{REPO}/pulls/7/reviews").respond(422, json={"message": "Validation Failed"})
    with pytest.raises(GitHubError, match="422 Validation Failed") as info:
        gh.create_review(REPO, 7, "sha", [], "body")
    assert type(info.value) is GitHubError
    assert sleeps == []


def test_unexpected_payload_raises_github_error(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get("/user").respond(json={"id": 1})
    with pytest.raises(GitHubError, match="unexpected GitHub response"):
        gh.get_authenticated_login()


def test_token_never_in_error_messages(
    gh: GitHubClient, api: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    api.get("/user").respond(500, json={"message": "oops"})
    with pytest.raises(GitHubError) as info:
        gh.get_authenticated_login()
    assert TOKEN not in str(info.value)
    assert TOKEN not in caplog.text


# --- tarballs


def make_tarball(entries: list[tarfile.TarInfo | tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for entry in entries:
            if isinstance(entry, tarfile.TarInfo):
                tar.addfile(entry)
            else:
                name, data = entry
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def directory(name: str) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE
    info.mode = 0o755
    return info


def symlink(name: str, target: str) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = tarfile.SYMTYPE
    info.linkname = target
    return info


TARBALL_URL = f"/repos/{REPO}/tarball/abc"


def test_download_tarball_extracts_repo_root(
    gh: GitHubClient, api: respx.MockRouter, tmp_path: Path
) -> None:
    archive = make_tarball(
        [
            directory("octo-app-abc"),
            ("octo-app-abc/app/db.py", b"print('hi')\n"),
            symlink("octo-app-abc/link.py", "app/db.py"),
        ]
    )
    api.get(TARBALL_URL).respond(content=archive)
    root = gh.download_tarball(REPO, "abc", tmp_path)
    assert root == tmp_path / "octo-app-abc"
    assert (root / "app" / "db.py").read_text() == "print('hi')\n"
    assert (root / "link.py").read_text() == "print('hi')\n"


def test_download_tarball_follows_codeload_redirect(
    gh: GitHubClient, api: respx.MockRouter, tmp_path: Path
) -> None:
    codeload = "https://codeload.github.com/octo/app/legacy.tar.gz/abc?token=signed"
    api.get(TARBALL_URL).respond(302, headers={"Location": codeload})
    route = api.get(codeload).respond(content=make_tarball([("r/a.txt", b"a")]))
    root = gh.download_tarball(REPO, "abc", tmp_path)
    assert (root / "a.txt").read_text() == "a"
    assert "Authorization" not in route.calls.last.request.headers


@pytest.mark.parametrize(
    "entries",
    [
        [("root/a.txt", b"a"), ("root/../../evil.txt", b"x")],
        [("root/a.txt", b"a"), symlink("root/escape", "../../../etc/passwd")],
        [("root/a.txt", b"a"), symlink("root/abs", "/etc/passwd")],
        [("root/a.txt", b"a"), ("other/b.txt", b"b")],  # two top-level directories
        [("/etc/cron.d/evil", b"x")],  # absolute path
    ],
    ids=["dotdot", "symlink-escape", "symlink-absolute", "two-roots", "absolute"],
)
def test_download_tarball_rejects_unsafe_archives(
    gh: GitHubClient,
    api: respx.MockRouter,
    tmp_path: Path,
    entries: list[tarfile.TarInfo | tuple[str, bytes]],
) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    api.get(TARBALL_URL).respond(content=make_tarball(entries))
    with pytest.raises(TarballError):
        gh.download_tarball(REPO, "abc", dest)
    assert not (tmp_path / "evil.txt").exists()


def test_download_tarball_enforces_size_cap(
    gh: GitHubClient, api: respx.MockRouter, tmp_path: Path
) -> None:
    api.get(TARBALL_URL).respond(content=make_tarball([("root/big.bin", b"x" * 10_000)]))
    with pytest.raises(TarballError, match="larger than"):
        gh.download_tarball(REPO, "abc", tmp_path, max_bytes=100)


def test_download_tarball_not_found(
    gh: GitHubClient, api: respx.MockRouter, tmp_path: Path
) -> None:
    api.get(TARBALL_URL).respond(404, json={"message": "Not Found"})
    with pytest.raises(NotFoundError):
        gh.download_tarball(REPO, "abc", tmp_path)


# --- review fixes: write retries, unsafe paths, rate limits, caps


@pytest.mark.parametrize("status", [500, 502])
def test_writes_are_not_retried_on_server_errors(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float], status: int
) -> None:
    # GitHub may have applied the POST already; a retry could duplicate the whole review.
    route = api.post(f"/repos/{REPO}/pulls/7/reviews").respond(status)
    with pytest.raises(GitHubError):
        gh.create_review(REPO, 7, "sha", [], "body")
    assert route.call_count == 1
    assert sleeps == []


def test_writes_are_not_retried_on_read_timeout(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    route = api.post(f"/repos/{REPO}/pulls/7/comments/50/replies").mock(
        side_effect=httpx.ReadTimeout("slow")
    )
    with pytest.raises(GitHubError, match="network error"):
        gh.reply_to_review_comment(REPO, 7, 50, "done")
    assert route.call_count == 1


@pytest.mark.parametrize(
    "first",
    [
        httpx.ConnectError("refused"),
        httpx.Response(429, headers={"Retry-After": "1"}),
        httpx.Response(403, headers={"Retry-After": "1"}),
    ],
    ids=["connect-error", "429", "403-retry-after"],
)
def test_writes_are_retried_when_not_processed(
    gh: GitHubClient, api: respx.MockRouter, first: httpx.Response | Exception
) -> None:
    route = api.post(f"/repos/{REPO}/pulls/7/reviews").mock(
        side_effect=[first, httpx.Response(200, json={"id": 1})]
    )
    assert gh.create_review(REPO, 7, "sha", [], "body") == 1
    assert route.call_count == 2


def test_http_date_retry_after_falls_back_to_backoff(
    gh: GitHubClient, api: respx.MockRouter, sleeps: list[float]
) -> None:
    api.get("/user").mock(
        side_effect=[
            httpx.Response(503, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
            httpx.Response(200, json={"login": "x"}),
        ]
    )
    gh.get_authenticated_login()
    assert sleeps == [1.0]


def test_secondary_rate_limit_without_headers_is_rate_limit_error(
    gh: GitHubClient, api: respx.MockRouter
) -> None:
    api.get("/user").respond(403, json={"message": "You have exceeded a secondary rate limit."})
    with pytest.raises(RateLimitError):
        gh.get_authenticated_login()


def test_permission_403_is_plain_github_error(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get("/user").respond(403, json={"message": "Resource not accessible by integration"})
    with pytest.raises(GitHubError) as info:
        gh.get_authenticated_login()
    assert type(info.value) is GitHubError


@pytest.mark.parametrize(
    "path",
    ["../../other/private/contents/x", "/etc/passwd", "a//b", "a/./b", "docs/..", ""],
)
def test_get_file_rejects_unsafe_paths(gh: GitHubClient, api: respx.MockRouter, path: str) -> None:
    with pytest.raises(GitHubError, match="unsafe repository path"):
        gh.get_file(REPO, path, "main")
    assert not api.calls


def test_get_file_quotes_special_characters(gh: GitHubClient, api: respx.MockRouter) -> None:
    route = api.get(f"/repos/{REPO}/contents/dir/a%20b%3Fc.py").respond(text="x")
    assert gh.get_file(REPO, "dir/a b?c.py", "main") == "x"
    assert route.called


def test_get_permission_rejects_unknown_value(gh: GitHubClient, api: respx.MockRouter) -> None:
    api.get(f"/repos/{REPO}/collaborators/alice/permission").respond(json={"permission": "god"})
    with pytest.raises(GitHubError, match="unexpected GitHub response"):
        gh.get_permission(REPO, "alice")


def test_pagination_requires_wrapping_key(gh: GitHubClient, api: respx.MockRouter) -> None:
    # A changed payload must not look like "no failed checks".
    api.get(f"/repos/{REPO}/commits/abc/check-runs").respond(json={"total_count": 0})
    with pytest.raises(GitHubError, match="check_runs"):
        gh.get_failed_job_log(REPO, "abc")


def test_failed_job_log_includes_startup_failures(gh: GitHubClient, api: respx.MockRouter) -> None:
    run = {
        "id": 21,
        "name": "setup",
        "conclusion": "startup_failure",
        "app": {"slug": "github-actions"},
    }
    api.get(f"/repos/{REPO}/commits/abc/check-runs").respond(
        json={"total_count": 1, "check_runs": [run]}
    )
    api.get(f"/repos/{REPO}/actions/jobs/21/logs").respond(text="bad workflow")
    assert gh.get_failed_job_log(REPO, "abc") == "Failed job: setup\nbad workflow"


def test_download_tarball_enforces_extracted_size_cap(
    gh: GitHubClient, api: respx.MockRouter, tmp_path: Path
) -> None:
    api.get(TARBALL_URL).respond(content=make_tarball([("root/big.bin", b"\0" * 10_000)]))
    with pytest.raises(TarballError, match="expands to"):
        gh.download_tarball(REPO, "abc", tmp_path, max_extracted=1_000)
    assert not (tmp_path / "root").exists()


def test_download_tarball_rejects_escaping_hardlink(
    gh: GitHubClient, api: respx.MockRouter, tmp_path: Path
) -> None:
    link = tarfile.TarInfo("root/link")
    link.type = tarfile.LNKTYPE
    link.linkname = "../../../etc/passwd"
    dest = tmp_path / "dest"
    dest.mkdir()
    api.get(TARBALL_URL).respond(content=make_tarball([("root/a.txt", b"a"), link]))
    with pytest.raises(TarballError):
        gh.download_tarball(REPO, "abc", dest)


def test_download_tarball_server_error_is_not_retried(
    gh: GitHubClient, api: respx.MockRouter, tmp_path: Path, sleeps: list[float]
) -> None:
    route = api.get(TARBALL_URL).respond(502)
    with pytest.raises(GitHubError):
        gh.download_tarball(REPO, "abc", tmp_path)
    assert route.call_count == 1
    assert sleeps == []
