"""Review orchestration: load, redact, run the agent, filter, publish."""

import hashlib
import logging
import re
import tempfile
from collections import Counter
from pathlib import Path

import pathspec
from pydantic import BaseModel

from ai_reviewer.agent import run_agent
from ai_reviewer.config import CONFIG_PATH, LLMConfig, ReviewOptions, load_repo_config
from ai_reviewer.diff import DiffParseError, annotate
from ai_reviewer.github import (
    Comment,
    CommentKind,
    GitHubClient,
    GitHubError,
    InlineComment,
)
from ai_reviewer.llm import LLMClient, LLMError
from ai_reviewer.models import (
    Category,
    FileDiff,
    FileStatus,
    Finding,
    PullRequest,
    Review,
    Severity,
)
from ai_reviewer.redact import MASK, Secret, redact, redact_patch
from ai_reviewer.tools import TEST_PATH, Toolbox

log = logging.getLogger(__name__)

MAX_CHANGED_LINES = 1500
MAX_FILES_IF_LARGE = 15
# GitHub rejects comments over 65,536 characters; leave room for the other sections.
MAX_FINDINGS_CHARS = 40_000
MAX_LISTED_PATHS = 50
MAX_PATH_CHARS = 200
NEARBY_LINES = 3
SUMMARY_MARKER = "<!-- ai-review:summary"


class ReviewResult(BaseModel):
    """Everything needed to publish or print a review."""

    pr: PullRequest
    files: list[FileDiff]
    review: Review
    findings: list[Finding]  # after filtering
    hidden: int = 0  # findings over `max_comments`
    not_reviewed: list[str] = []
    warnings: list[str] = []
    already_posted: list[Finding] = []  # have a comment from an earlier run
    error: str | None = None  # the LLM failed; `findings` then holds only detected secrets


def run(
    repo: str,
    number: int,
    gh: GitHubClient,
    llm: LLMClient,
    llm_config: LLMConfig,
    bot_login: str,
    *,
    diff_only: bool = False,
) -> None:
    """Review a pull request and publish the result.

    An LLM failure is reported in the summary comment, so it never breaks the PR's CI.
    """
    pr = gh.get_pull_request(repo, number)
    result = review_pull_request(repo, pr, gh, llm, llm_config, diff_only=diff_only)
    publish(repo, result, gh, llm_config, bot_login)


def review_pull_request(
    repo: str,
    pr: PullRequest,
    gh: GitHubClient,
    llm: LLMClient,
    llm_config: LLMConfig,
    *,
    diff_only: bool = False,
) -> ReviewResult:
    """Produce a filtered review without writing anything to GitHub.

    With `diff_only` the model can't look at the rest of the repository.
    """
    # From the base branch: a PR must not be able to change its own review rules.
    config, warning = load_repo_config(gh.get_file(repo, CONFIG_PATH, pr.base_ref))
    changed = gh.get_files(repo, pr.number)
    files, not_reviewed = select_files(changed, config.ignore)
    # Scan every file: the size limit below would drop small config files first.
    scanned = [redact_file(file) for file in files]
    secrets = [finding for _, findings in scanned for finding in findings]
    shown, cut = limit_files([file for file, _ in scanned])
    warnings = [warning] if warning else []
    error: str | None = None
    shown_paths = {file.path for file in shown}
    if shown:
        safe_pr = pr.model_copy(update={"title": redact(pr.title), "body": redact(pr.body)})
        with tempfile.TemporaryDirectory(prefix="ai-review-") as folder:
            toolbox = None
            if not diff_only:
                toolbox = _open_toolbox(repo, pr, gh, Path(folder))
                if toolbox is None:
                    warnings.append(
                        "The repository could not be downloaded; only the diff was read."
                    )
            try:
                review = run_agent(
                    safe_pr,
                    shown,
                    llm,
                    config,
                    llm_config.max_input_tokens,
                    toolbox,
                    not_shown=[f.path for f in changed if f.path not in shown_paths],
                )
            except LLMError as exc:
                log.error("review failed: %s", exc)
                error = str(exc)
                review = Review(summary="Only the check for secrets ran.", complete=False)
    else:
        review = Review(summary="No reviewable changes.")
    findings, hidden = filter_findings([*secrets, *review.findings], config.review)
    return ReviewResult(
        pr=pr,
        files=files,
        review=review,
        findings=findings,
        hidden=hidden,
        not_reviewed=[*not_reviewed, *cut, *review.omitted],
        warnings=warnings,
        error=error,
    )


def _open_toolbox(repo: str, pr: PullRequest, gh: GitHubClient, folder: Path) -> Toolbox | None:
    try:
        root = gh.download_tarball(repo, pr.head_sha, folder)
    except GitHubError as exc:
        log.warning("cannot download the repository: %s", exc)
        return None
    return Toolbox(root, lambda: gh.get_failed_job_log(repo, pr.head_sha))


def select_files(files: list[FileDiff], ignore: list[str]) -> tuple[list[FileDiff], list[str]]:
    """Annotated files to review, and paths whose diff is missing or unreadable.

    Ignored files are not reported to the author: the team asked for that.
    """
    spec = pathspec.GitIgnoreSpec.from_lines(ignore)
    selected: list[FileDiff] = []
    skipped: list[str] = []
    for file in files:
        if spec.match_file(file.path):
            continue
        if file.patch is None and file.changed_lines > 0:
            skipped.append(file.path)  # GitHub leaves out very large text diffs
            continue
        try:
            selected.append(annotate(file))
        except DiffParseError as exc:
            log.warning("cannot parse the diff of %r: %s", file.path, exc)
            skipped.append(file.path)
    return selected, skipped


def limit_files(files: list[FileDiff]) -> tuple[list[FileDiff], list[str]]:
    """For a very large PR, keep only the largest files; also return the paths left out."""
    if sum(f.changed_lines for f in files) <= MAX_CHANGED_LINES:
        return files, []
    by_size = sorted(files, key=lambda f: f.changed_lines, reverse=True)
    return by_size[:MAX_FILES_IF_LARGE], [f.path for f in by_size[MAX_FILES_IF_LARGE:]]


def redact_file(file: FileDiff) -> tuple[FileDiff, list[Finding]]:
    """Mask secrets in a file's patch; report those in added lines, never with their value."""
    if file.patch is None:
        return file, []
    if file.status is FileStatus.REMOVED:
        return file.model_copy(update={"patch": ""}), []  # deleted content is never shown
    patch, secrets = redact_patch(file.patch)
    by_kind: dict[str, list[Secret]] = {}
    for secret in secrets:
        by_kind.setdefault(secret.kind, []).append(secret)
    findings = [_secret_finding(file.path, group) for group in by_kind.values()]
    return file.model_copy(update={"patch": patch}), findings


def _secret_finding(path: str, group: list[Secret]) -> Finding:
    """One finding for all secrets of a kind in a file: a comment per line would be noise."""
    first = group[0]
    others = ", ".join(str(secret.line) for secret in group[1:21])
    confidence = first.confidence
    if confidence < 1 and TEST_PATH.search(path):
        confidence = 0.4  # made-up passwords are normal in tests; known token formats are not
    return Finding(
        path=path,
        start_line=first.line,
        end_line=first.line,
        severity=Severity.CRITICAL,
        category=Category.SECURITY,
        title=f"Possible {first.kind} committed",
        body="If this is real, revoke it now: it stays in the git history even after it is "
        "removed. Load it from the environment or a secret store instead."
        + (f"\n\nAlso on line(s) {others}." if others else ""),
        confidence=confidence,
    )


def filter_findings(findings: list[Finding], options: ReviewOptions) -> tuple[list[Finding], int]:
    """Apply the thresholds, sort by severity then confidence, and cap the number.

    Returns the kept findings and how many were cut by `max_comments`.
    """
    kept = [
        f
        for f in findings
        if f.severity.rank >= options.min_severity.rank and f.confidence >= options.min_confidence
    ]
    kept.sort(key=lambda f: (f.severity.rank, f.confidence), reverse=True)
    return kept[: options.max_comments], max(0, len(kept) - options.max_comments)


def publish(
    repo: str, result: ReviewResult, gh: GitHubClient, llm_config: LLMConfig, bot_login: str
) -> None:
    """Post findings on changed lines as one review; the rest go into the summary comment."""
    pr = result.pr
    commentable = {file.path: file.commentable_lines for file in result.files}
    inline: list[Finding] = []
    rest: list[Finding] = []
    for finding in result.findings:
        lines = commentable.get(finding.path, frozenset())
        fits = all(n in lines for n in range(finding.start_line, finding.end_line + 1))
        (inline if fits else rest).append(finding)
    if inline:
        known = [
            comment
            for comment in gh.list_comments(repo, pr.number)
            if comment.kind is CommentKind.REVIEW
            and comment.author.casefold() == bot_login.casefold()
        ]
        repeated = [finding for finding in inline if _is_known(finding, known)]
        inline = [finding for finding in inline if finding not in repeated]
        result = result.model_copy(update={"already_posted": repeated})
    if inline:
        body = f"AI review: {_count(len(inline), 'inline comment')}. See the summary comment."
        try:
            gh.create_review(repo, pr.number, pr.head_sha, [_inline(f) for f in inline], body)
        except GitHubError as exc:
            if exc.status != 422:
                raise
            # GitHub rejects the whole review for one bad line; don't lose the findings.
            log.warning("GitHub rejected the inline comments: %s", exc)
            rest += inline
    _upsert_summary(
        repo,
        pr,
        gh,
        render_summary(result, rest, llm_config),
        bot_login,
        done=result.error is None and result.review.complete,
    )


def render_summary(result: ReviewResult, not_inline: list[Finding], llm_config: LLMConfig) -> str:
    """The summary comment's Markdown, without its marker."""
    review = result.review
    parts = ["## AI review", _verdict(result), clean_text(review.summary)]
    if not_inline:
        parts.append(_finding_list(not_inline))
    if result.already_posted:
        # Listed, not just counted: the match is a guess, and a finding must not vanish.
        listed = "\n".join(
            f"- {inline_code(f.path)} line {f.start_line} — {clean_text(f.title)}"
            for f in result.already_posted
        )
        parts.append(f"### Already commented on earlier\n\n{listed}")
    if result.hidden:
        parts.append(f"{_count(result.hidden, 'more finding')} hidden by `max_comments`.")
    if result.not_reviewed:
        paths = "\n".join(
            f"- {inline_code(path)}" for path in result.not_reviewed[:MAX_LISTED_PATHS]
        )
        more = len(result.not_reviewed) - MAX_LISTED_PATHS
        parts.append(
            f"### Not (fully) reviewed\n\n{paths}" + (f"\n- … and {more} more" if more > 0 else "")
        )
    parts += [f"> ⚠️ {clean_text(warning)}" for warning in result.warnings]
    usage = review.usage
    parts.append(
        _footer(
            llm_config,
            f"{usage.input_tokens + usage.output_tokens} tokens",
            _count(usage.tool_calls, "tool call"),
            f"{usage.duration_s:.0f} s",
        )
    )
    return "\n\n".join(parts)


def finding_key(finding: Finding) -> str:
    """Stable id of a finding, so a later run can recognise its own comment."""
    text = f"{finding.path}|{finding.category}|{finding.title}"
    return hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:10]


def suggestion_block(code: str | None) -> str | None:
    """A one-click suggestion, or None if there is none that is safe to apply."""
    # The model only saw the mask, so applying such a suggestion would break the file.
    # A marker inside one could pass for our own key.
    if code is None or MASK in code or "<!-- ai-review" in code:
        return None
    fence = "```"
    while fence in code:
        fence += "`"
    newline = "" if code == "" else "\n"  # an empty suggestion deletes the lines
    return f"{fence}suggestion\n{code.removesuffix(chr(10))}{newline}{fence}"


_KEY_MARKER = re.compile(r"<!-- ai-review:key=(\w+) category=(\w+) severity=(\w+) -->\s*$")


def _is_known(finding: Finding, comments: list[Comment]) -> bool:
    """True if one of the bot's inline `comments` already reports this finding.

    The model words the same problem differently each time, so besides the exact key a comment of
    the same category close by counts too, unless the new finding is more severe.
    """
    for comment in comments:
        marker = _KEY_MARKER.search(comment.body)  # at the end: earlier text is the model's
        if marker is None or comment.path != finding.path:
            continue
        key, category, severity = marker.groups()
        first, last = finding.start_line - NEARBY_LINES, finding.end_line + NEARBY_LINES
        nearby = comment.line is not None and first <= comment.line <= last
        # Every secret of one kind has the same title: one elsewhere is a new leak.
        if key == finding_key(finding) and (nearby or finding.category is not Category.SECURITY):
            return True
        if (
            nearby
            and category == finding.category
            and severity in set(Severity)
            and Severity(severity).rank >= finding.severity.rank
        ):
            return True
    return False


def _inline(finding: Finding) -> InlineComment:
    body = (
        f"**{finding.severity} · {finding.category}** — {clean_text(finding.title)}\n\n"
        f"{clean_text(finding.body)}"
    )
    if block := suggestion_block(finding.suggestion):
        body += f"\n\n{block}"
    body += f"\n\n<!-- ai-review:key={finding_key(finding)} category={finding.category} "
    body += f"severity={finding.severity} -->"
    multiline = finding.start_line < finding.end_line
    return InlineComment(
        path=finding.path,
        line=finding.end_line,
        start_line=finding.start_line if multiline else None,
        body=body,
    )


def _verdict(result: ReviewResult) -> str:
    if result.error:
        return f"**Review failed:** {clean_text(result.error)}"
    if not result.files:
        return "**Nothing was reviewed.**"
    if not result.review.complete:
        return "**Incomplete review.**"
    if not result.findings:
        return "**No issues found.**"
    counts = Counter(f.severity for f in result.findings)
    listed = ", ".join(
        f"{counts[severity]} {severity}" for severity in Severity if counts[severity]
    )
    return f"**{_count(len(result.findings), 'finding')}:** {listed}"


def _footer(llm_config: LLMConfig, *stats: str) -> str:
    return f"<sub>{' · '.join([f'{llm_config.provider} / {llm_config.model}', *stats])}</sub>"


def already_reviewed(repo: str, pr: PullRequest, gh: GitHubClient, bot_login: str) -> bool:
    """True if the bot's summary says that this commit was reviewed successfully."""
    marker = _summary_marker(pr, done=True)
    return any(
        comment.kind is CommentKind.ISSUE
        and comment.author.casefold() == bot_login.casefold()
        and comment.body.rstrip().endswith(marker)
        for comment in gh.list_comments(repo, pr.number)
    )


def _summary_marker(pr: PullRequest, *, done: bool) -> str:
    # A failed review must not stop the next run from trying again.
    return f"{SUMMARY_MARKER} sha={pr.head_sha}{'' if done else ' failed'} -->"


def _upsert_summary(
    repo: str, pr: PullRequest, gh: GitHubClient, body: str, bot_login: str, *, done: bool
) -> None:
    marked = f"{body}\n\n{_summary_marker(pr, done=done)}"
    gh.upsert_issue_comment(repo, pr.number, SUMMARY_MARKER, marked, author=bot_login)


def _finding_list(findings: list[Finding]) -> str:
    text = "### Findings without an inline comment\n"
    for i, f in enumerate(findings):
        item = (
            f"\n- **{f.severity}** {inline_code(f.path)} line {f.start_line} — "
            f"**{clean_text(f.title)}**\n\n" + _indent(clean_text(f.body))
        )
        if len(text) + len(item) > MAX_FINDINGS_CHARS:
            return f"{text}\n- … and {len(findings) - i} more"
        text += item
    return text


_CODE_OR_MENTION = re.compile(r"(```.*?```|`[^`\n]+`)|(?<![\w`])@(?=\w)", re.DOTALL)


def clean_text(text: str) -> str:
    """Make model text safe to embed: a PR can steer it.

    Prevents forged HTML comment markers, @mentions that notify people, and an unclosed code fence
    that would swallow whatever follows.
    """
    text = text.replace("<!--", "<\u200b!--")
    text = _CODE_OR_MENTION.sub(lambda m: m[1] or "@\u200b", text)
    if sum(line.lstrip().startswith("```") for line in text.split("\n")) % 2:
        text += "\n```"
    return text


def inline_code(path: str) -> str:
    """A path as inline code. Both the model and PR authors can choose odd names."""
    shown = path if path.isprintable() else repr(path)
    shown = shown.replace("<!--", "<\u200b!--").replace("`", "'")
    return f"`{shown[:MAX_PATH_CHARS]}`"


def _indent(text: str) -> str:
    return "\n".join(f"  {line}" if line else "" for line in text.split("\n"))


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"
