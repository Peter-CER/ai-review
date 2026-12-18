"""Hand-written GitHub REST connector on httpx: retries, pagination, errors, safe tarballs."""

import logging
import tarfile
import tempfile
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import IO, Any, Literal, Self
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ValidationError

from ai_reviewer.models import FileDiff, FileStatus, PullRequest

log = logging.getLogger(__name__)

API_URL = "https://api.github.com"
MAX_RETRIES = 3
MAX_RETRY_DELAY_S = 60.0
MAX_TARBALL_BYTES = 50 * 1024 * 1024
MAX_EXTRACTED_BYTES = 500 * 1024 * 1024  # guards against a compression bomb
MAX_TAR_MEMBERS = 100_000
MAX_PATH_DEPTH = 100
_ACTIONS_APP = "github-actions"
_FAILED_CONCLUSIONS = frozenset({"failure", "timed_out", "startup_failure"})
_IDEMPOTENT = frozenset({"GET", "HEAD"})

type Permission = Literal["admin", "write", "read", "none"]


class GitHubError(Exception):
    """A GitHub API call failed. Messages never contain the token."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class NotFoundError(GitHubError):
    pass


class RateLimitError(GitHubError):
    pass


class TarballError(GitHubError):
    """The repository archive is too large or contains unsafe entries."""


class CommentKind(StrEnum):
    ISSUE = "issue"  # PR conversation comment
    REVIEW = "review"  # inline review comment


class Comment(BaseModel):
    id: int
    kind: CommentKind
    author: str
    body: str
    path: str | None = None
    line: int | None = None  # None if the line is no longer part of the diff
    start_line: int | None = None
    side: Literal["LEFT", "RIGHT"] | None = None  # LEFT: a line of the old file
    start_side: Literal["LEFT", "RIGHT"] | None = None
    in_reply_to_id: int | None = None


class InlineComment(BaseModel):
    """One inline comment of a review; `line` must be commentable in the diff."""

    path: str
    line: int
    start_line: int | None = None
    side: Literal["RIGHT"] = "RIGHT"
    body: str


# Raw API shapes: only the fields we read, validated right after `response.json()`.


class _ApiUser(BaseModel):
    login: str


class _ApiRepo(BaseModel):
    full_name: str


class _ApiRef(BaseModel):
    ref: str
    sha: str
    repo: _ApiRepo | None = None  # null if the fork was deleted


class _ApiPull(BaseModel):
    number: int
    title: str
    body: str | None = None
    user: _ApiUser
    draft: bool = False
    head: _ApiRef
    base: _ApiRef


class _ApiFile(BaseModel):
    filename: str
    status: FileStatus
    previous_filename: str | None = None
    additions: int = 0
    deletions: int = 0
    patch: str | None = None


class _ApiComment(BaseModel):
    id: int
    user: _ApiUser | None = None  # null for deleted accounts
    body: str | None = None
    path: str | None = None
    line: int | None = None
    start_line: int | None = None
    side: Literal["LEFT", "RIGHT"] | None = None
    start_side: Literal["LEFT", "RIGHT"] | None = None
    in_reply_to_id: int | None = None


class _ApiApp(BaseModel):
    slug: str


class _ApiCheckRun(BaseModel):
    id: int
    name: str
    conclusion: str | None = None
    app: _ApiApp | None = None


class _ApiPermission(BaseModel):
    permission: Permission


class _ApiId(BaseModel):
    id: int


class GitHubClient:
    """Synchronous GitHub REST client. Use as a context manager so the connection pool closes."""

    def __init__(
        self,
        token: str,
        api_url: str = API_URL,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=api_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "ai-reviewer",
            },
            timeout=httpx.Timeout(30.0, connect=5.0),
            # Downloads redirect to codeload/blob storage; httpx drops the Authorization
            # header on cross-origin redirects, so the token stays with api.github.com.
            follow_redirects=True,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    # --- reading

    def get_pull_request(self, repo: str, number: int) -> PullRequest:
        pull = _parse(_ApiPull, self._request("GET", f"/repos/{repo}/pulls/{number}").json())
        return PullRequest(
            number=pull.number,
            title=pull.title,
            body=pull.body or "",
            author=pull.user.login,
            draft=pull.draft,
            head_sha=pull.head.sha,
            base_ref=pull.base.ref,
            base_sha=pull.base.sha,
            from_fork=pull.head.repo != pull.base.repo,
        )

    def get_files(self, repo: str, number: int) -> list[FileDiff]:
        """Changed files with their raw patches (not yet annotated, see `diff.annotate`)."""
        files = [
            _parse(_ApiFile, item) for item in self._paginate(f"/repos/{repo}/pulls/{number}/files")
        ]
        return [
            FileDiff(
                path=f.filename,
                status=f.status,
                previous_path=f.previous_filename,
                additions=f.additions,
                deletions=f.deletions,
                patch=f.patch,
            )
            for f in files
        ]

    def get_file(self, repo: str, path: str, ref: str) -> str | None:
        """Raw file content at `ref`, or None if the file does not exist.

        Raises `GitHubError` for unsafe paths (absolute, `..`), which could reach other endpoints.
        """
        try:
            response = self._request(
                "GET",
                f"/repos/{repo}/contents/{_quote_repo_path(path)}",
                params={"ref": ref},
                headers={"Accept": "application/vnd.github.raw+json"},
            )
        except NotFoundError:
            return None
        return response.text

    def download_tarball(
        self,
        repo: str,
        sha: str,
        dest: Path,
        *,
        max_bytes: int = MAX_TARBALL_BYTES,
        max_extracted: int = MAX_EXTRACTED_BYTES,
    ) -> Path:
        """Download and safely extract the repository at `sha` into `dest`; return the repo root."""
        with tempfile.NamedTemporaryFile(suffix=".tar.gz") as archive:
            self._stream_to(f"/repos/{repo}/tarball/{sha}", archive, max_bytes)
            archive.flush()
            return _extract_tarball(Path(archive.name), dest, max_extracted)

    def get_failed_job_log(self, repo: str, sha: str, max_lines: int = 200) -> str | None:
        """Last `max_lines` of the first failed GitHub Actions job for `sha`, or None."""
        runs = (
            _parse(_ApiCheckRun, item)
            for item in self._paginate(f"/repos/{repo}/commits/{sha}/check-runs", key="check_runs")
        )
        failed = next(
            (
                run
                for run in runs
                if run.conclusion in _FAILED_CONCLUSIONS
                and run.app
                and run.app.slug == _ACTIONS_APP
            ),
            None,
        )
        if failed is None:
            return None
        # For GitHub Actions the check run id is the job id.
        # Logs can be tens of MB: stream them and keep only the tail.
        with self._stream(f"/repos/{repo}/actions/jobs/{failed.id}/logs") as response:
            tail = deque(response.iter_lines(), maxlen=max_lines)
        return f"Failed job: {failed.name}\n" + "\n".join(tail)

    def get_permission(self, repo: str, login: str) -> Permission:
        """The user's repository permission: admin, write, read or none."""
        path = f"/repos/{repo}/collaborators/{quote(login, safe='')}/permission"
        return _parse(_ApiPermission, self._request("GET", path).json()).permission

    def get_authenticated_login(self) -> str:
        return _parse(_ApiUser, self._request("GET", "/user").json()).login

    def list_comments(self, repo: str, number: int) -> list[Comment]:
        """PR conversation comments followed by inline review comments."""
        return [
            *self._comments(CommentKind.ISSUE, f"/repos/{repo}/issues/{number}/comments"),
            *self._comments(CommentKind.REVIEW, f"/repos/{repo}/pulls/{number}/comments"),
        ]

    # --- writing

    def create_review(
        self, repo: str, number: int, sha: str, comments: list[InlineComment], body: str
    ) -> int:
        """Post all inline comments as one non-blocking review; returns the review id."""
        payload = {
            "commit_id": sha,
            "event": "COMMENT",
            "body": body,
            "comments": [c.model_dump(exclude_none=True) for c in comments],
        }
        response = self._request("POST", f"/repos/{repo}/pulls/{number}/reviews", json=payload)
        return _parse(_ApiId, response.json()).id

    def create_issue_comment(self, repo: str, number: int, body: str) -> int:
        path = f"/repos/{repo}/issues/{number}/comments"
        return _parse(_ApiId, self._request("POST", path, json={"body": body}).json()).id

    def upsert_issue_comment(
        self, repo: str, number: int, marker: str, body: str, *, author: str
    ) -> int:
        """Update `author`'s PR comment containing `marker`, or create one; returns the comment id.

        Matching on the author too means nobody can make the bot edit their comment by
        pasting the marker.
        """
        existing = next(
            (
                c
                for c in self._comments(
                    CommentKind.ISSUE, f"/repos/{repo}/issues/{number}/comments"
                )
                if marker in c.body and c.author.casefold() == author.casefold()
            ),
            None,
        )
        if existing is None:
            return self.create_issue_comment(repo, number, body)
        self._request("PATCH", f"/repos/{repo}/issues/comments/{existing.id}", json={"body": body})
        return existing.id

    def reply_to_review_comment(self, repo: str, number: int, comment_id: int, body: str) -> int:
        path = f"/repos/{repo}/pulls/{number}/comments/{comment_id}/replies"
        return _parse(_ApiId, self._request("POST", path, json={"body": body}).json()).id

    def add_reaction(self, repo: str, comment_id: int, kind: CommentKind, content: str) -> None:
        section = "issues" if kind is CommentKind.ISSUE else "pulls"
        path = f"/repos/{repo}/{section}/comments/{comment_id}/reactions"
        self._request("POST", path, json={"content": content})

    # --- plumbing

    def _comments(self, kind: CommentKind, path: str) -> Iterator[Comment]:
        for item in self._paginate(path):
            raw = _parse(_ApiComment, item)
            yield Comment(
                id=raw.id,
                kind=kind,
                author=raw.user.login if raw.user else "ghost",
                body=raw.body or "",
                path=raw.path,
                line=raw.line,
                start_line=raw.start_line,
                side=raw.side,
                start_side=raw.start_side,
                in_reply_to_id=raw.in_reply_to_id,
            )

    def _paginate(self, path: str, *, key: str | None = None) -> Iterator[Any]:
        """Yield raw items from every page, following `Link: rel="next"`."""
        url: str | None = path
        params: dict[str, Any] | None = {"per_page": 100}
        while url is not None:
            response = self._request("GET", url, params=params)
            data = response.json()
            if key is not None:
                if not isinstance(data, dict) or key not in data:
                    raise GitHubError(f"GET {_path_of(url)}: response has no {key!r}")
                data = data[key]
            items = data
            if not isinstance(items, list):
                raise GitHubError(
                    f"GET {_path_of(url)}: expected a list, got {type(items).__name__}"
                )
            yield from items
            url = response.links.get("next", {}).get("url")
            params = None  # the next link already carries the query

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Send a request with retries and backoff; map errors.

        Reads retry on 429, 5xx and network errors. Writes retry only when GitHub certainly did
        not process them (connect errors, 429, 403 with Retry-After): repeating a POST after a
        502 or read timeout could post the whole review twice.
        """
        path = _path_of(url)
        idempotent = method in _IDEMPOTENT
        for attempt in range(MAX_RETRIES + 1):
            last = attempt == MAX_RETRIES
            try:
                response = self._http.request(method, url, **kwargs)
            except httpx.TransportError as exc:
                not_sent = isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout)
                if last or not (idempotent or not_sent):
                    raise GitHubError(
                        f"{method} {path}: network error ({type(exc).__name__})"
                    ) from exc
                self._wait(attempt, None, method, path, type(exc).__name__)
                continue
            if _is_retryable(response, idempotent=idempotent) and not last:
                delay = _retry_after(response)
                if delay is not None and delay > MAX_RETRY_DELAY_S:
                    break  # too long to wait inside a CI job
                self._wait(attempt, delay, method, path, str(response.status_code))
                continue
            break
        _raise_for_status(response, method, path)
        return response

    def _wait(self, attempt: int, delay: float | None, method: str, path: str, why: str) -> None:
        seconds = delay if delay is not None else float(2**attempt)
        log.warning(
            "GitHub %s %s failed (%s); retry %d in %.0fs", method, path, why, attempt + 1, seconds
        )
        self._sleep(seconds)

    def _stream_to(self, url: str, out: IO[bytes], max_bytes: int) -> None:
        with self._stream(url) as response:
            size = 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise TarballError(
                        f"GET {_path_of(url)}: archive larger than {max_bytes} bytes"
                    )
                out.write(chunk)

    @contextmanager
    def _stream(self, url: str) -> Iterator[httpx.Response]:
        """Stream a GET without retries: a download is one long request; callers report errors."""
        path = _path_of(url)
        try:
            with self._http.stream("GET", url) as response:
                if response.is_error:
                    response.read()
                    _raise_for_status(response, "GET", path)
                yield response
        except httpx.TransportError as exc:
            raise GitHubError(f"GET {path}: network error ({type(exc).__name__})") from exc


def _parse[M: BaseModel](model: type[M], data: Any) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise GitHubError(
            f"unexpected GitHub response for {model.__name__}: {exc.error_count()} error(s)"
        ) from exc


def _quote_repo_path(path: str) -> str:
    segments = path.split("/")
    if any(segment in {"", ".", ".."} for segment in segments):
        raise GitHubError(f"unsafe repository path: {path!r}")
    return "/".join(quote(segment, safe="") for segment in segments)


def _path_of(url: str) -> str:
    # Log and report the path only: query strings of redirect targets can hold signed tokens.
    return httpx.URL(url).path


def _is_rate_limited(response: httpx.Response) -> bool:
    if response.status_code == 429:
        return True
    return response.status_code == 403 and (
        response.headers.get("x-ratelimit-remaining") == "0"
        or "retry-after" in response.headers
        or "rate limit" in _api_message(response).lower()  # secondary limits
    )


def _is_retryable(response: httpx.Response, *, idempotent: bool) -> bool:
    # Primary rate limit (403, remaining 0, no Retry-After) resets in up to an hour: don't wait.
    if response.status_code == 429:
        return True
    if response.status_code == 403:
        return "retry-after" in response.headers
    return idempotent and response.status_code >= 500


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # HTTP-date form: fall back to exponential backoff


def _raise_for_status(response: httpx.Response, method: str, path: str) -> None:
    if response.is_success:
        return
    status = response.status_code
    message = f"{method} {path}: HTTP {status} {_api_message(response)}".rstrip()
    if status == 404:
        raise NotFoundError(message, status)
    if _is_rate_limited(response):
        raise RateLimitError(message, status)
    raise GitHubError(message, status)


def _api_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return ""
    message = data.get("message") if isinstance(data, dict) else None
    return str(message)[:200] if message else ""


def _extract_tarball(archive: Path, dest: Path, max_extracted: int) -> Path:
    """Extract a GitHub archive into `dest` and return its single top-level directory.

    `filter="data"` rejects absolute paths, `..` escapes, links leaving `dest` and device files.
    """
    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = []
            for member in tar:  # iterate, so a header flood fails before it fills memory
                members.append(member)
                if len(members) > MAX_TAR_MEMBERS:
                    raise TarballError(f"archive has more than {MAX_TAR_MEMBERS} entries")
            if any(PurePosixPath(m.name).is_absolute() for m in members):
                raise TarballError("archive contains absolute paths")
            if any(len(PurePosixPath(m.name).parts) > MAX_PATH_DEPTH for m in members):
                # Extracting and deleting are recursive in the standard library.
                raise TarballError(f"archive is nested deeper than {MAX_PATH_DEPTH} levels")
            roots = {PurePosixPath(m.name).parts[0] for m in members if m.name}
            if len(roots) != 1:
                raise TarballError(f"archive must have one top-level directory, found {len(roots)}")
            total = sum(m.size for m in members if m.isfile())
            if total > max_extracted:
                raise TarballError(f"archive expands to {total} bytes, limit {max_extracted}")
            tar.extractall(dest, members=members, filter="data")
    except (tarfile.TarError, OSError) as exc:  # FilterError is a TarError
        raise TarballError(f"cannot extract archive: {exc}") from exc
    root = dest / roots.pop()
    if not root.is_dir():
        raise TarballError("archive top-level entry is not a directory")
    return root
