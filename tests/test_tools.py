import json
import os
from pathlib import Path
from typing import Any

import pytest

from ai_reviewer import tools
from ai_reviewer.github import GitHubError
from ai_reviewer.llm import ToolCall, ToolResult
from ai_reviewer.tools import TOOL_SPECS, Toolbox

TOKEN = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
KEY_BODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    files = {
        "src/app.py": "import db\n\n\ndef total(xs):\n    return sum(xs)\n",
        "src/db.py": "def connect(): ...\n",
        "src/deep/util.ts": "export const total = 1;\r\nnext\r\n",
        "tests/test_app.py": "def test_total(): ...\n",
        "web/app.spec.ts": "it('works')\n",
        "java/AppTest.java": "class AppTest {}\n",
        "long.txt": "".join(f"row {n}\n" for n in range(1, 1001)),
        "empty.txt": "",
        "node_modules/x/index.js": "total\n",
    }
    root = tmp_path / "repo"
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    (root / "logo.png").write_bytes(b"\x89PNG\0total")
    return root


def call(root: Path, name: str, **arguments: Any) -> ToolResult:
    box = Toolbox(root, lambda: None)
    return box.run(ToolCall(id="c", name=name, arguments=json.dumps(arguments)))


# --- read_file


def test_read_file_numbers_lines(root: Path) -> None:
    result = call(root, "read_file", path="src/app.py", start=4, end=5)
    assert result.content == "    4 def total(xs):\n    5     return sum(xs)"
    assert not result.is_error


def test_read_file_is_capped(root: Path) -> None:
    rows = call(root, "read_file", path="long.txt", start=11).content.split("\n")
    assert len(rows) == tools.MAX_READ_LINES + 1
    assert rows[-2].endswith("row 410")
    assert "1000 lines" in rows[-1]
    assert "start=411" in rows[-1]


def test_read_file_caps_characters(root: Path) -> None:
    (root / "wide.js").write_text(("x" * 5000 + "\n") * 150)
    result = call(root, "read_file", path="wide.js")
    assert len(result.content) < tools.MAX_RESULT_CHARS + 200
    assert "continue with start=" in result.content


def test_read_empty_file(root: Path) -> None:
    assert call(root, "read_file", path="empty.txt").content == "(empty file)"


@pytest.mark.parametrize(
    "path",
    [
        "../secret.txt",
        "/etc/passwd",
        "link.txt",
        "linkdir/secret.txt",
        "src",
        "nope.py",
        "a\0b",
        "",
    ],
)
def test_read_file_stays_in_the_workspace(root: Path, path: str) -> None:
    (root.parent / "secret.txt").write_text("outside")
    (root / "link.txt").symlink_to(root.parent / "secret.txt")
    (root / "linkdir").symlink_to(root.parent)
    result = call(root, "read_file", path=path)
    assert result.is_error
    assert "outside" not in result.content


@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "logo.png"},
        {"path": "src/app.py", "start": 99},
        {"path": "src/app.py", "start": 3, "end": 2},
        {"path": "src/app.py", "start": 0},
        {"path": "src/app.py", "extra": 1},
        {},
    ],
)
def test_read_file_bad_input_is_an_error_result(root: Path, arguments: dict[str, Any]) -> None:
    assert call(root, "read_file", **arguments).is_error


def test_key_lines_stay_masked_when_read_alone(root: Path) -> None:
    key = f"-----BEGIN PRIVATE KEY-----\n{KEY_BODY}\n-----END PRIVATE KEY-----\n"
    (root / "key.pem").write_text(key)
    assert "[REDACTED]" in call(root, "read_file", path="key.pem", start=2, end=2).content
    assert KEY_BODY not in call(root, "search", pattern="MIIE").content


# --- search


def test_search_shows_context(root: Path) -> None:
    content = call(root, "search", pattern=r"def total\b").content
    assert content.startswith("src/app.py\n")
    assert "    4 def total(xs):" in content
    assert "    5     return sum(xs)" in content


def test_search_skips_binary_dependencies_and_links(root: Path) -> None:
    (root.parent / "outside.txt").write_text("total")
    (root / "link.txt").symlink_to(root.parent / "outside.txt")
    content = call(root, "search", pattern="total").content
    for name in ("logo.png", "node_modules", "link.txt"):
        assert name not in content


@pytest.mark.parametrize("glob", ["*.ts", "**/*.ts", "src/**/*.ts", "src/deep/util.ts"])
def test_search_glob(root: Path, glob: str) -> None:
    content = call(root, "search", pattern="total", glob=glob).content
    assert "src/deep/util.ts" in content
    assert "app.py" not in content


def test_search_is_capped(root: Path) -> None:
    content = call(root, "search", pattern="^row").content
    assert "only the first 50 matches" in content
    assert "row 53" not in content


def test_search_masks_secrets(root: Path) -> None:
    (root / "conf.py").write_text(f"token = '{TOKEN}'\n")
    content = call(root, "search", pattern="token =").content
    assert "[REDACTED]" in content
    assert TOKEN not in content


def test_search_without_matches(root: Path) -> None:
    result = call(root, "search", pattern="zzz_nothing")
    assert (result.content, result.is_error) == ("No matches.", False)


def test_invalid_pattern_is_an_error_result(root: Path) -> None:
    result = call(root, "search", pattern="(")
    assert result.is_error
    assert "Invalid regular expression" in result.content


def test_pathological_pattern_is_stopped(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "SEARCH_TIMEOUT_S", 0.5)
    (root / "evil.txt").write_text("a" * 60 + "!\n")
    result = call(root, "search", pattern="(a+)+$", glob="evil.txt")
    assert result.is_error
    assert "too long" in result.content


def test_search_never_imports_repository_files(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / "json.py").write_text("raise SystemExit('planted')\n")
    monkeypatch.chdir(root)
    assert "src/app.py" in call(root, "search", pattern="def total").content


# --- find_tests, get_ci_log


def test_find_tests(root: Path) -> None:
    found = call(root, "find_tests", path="src/app.py").content.split("\n")
    assert found == ["java/AppTest.java", "tests/test_app.py", "web/app.spec.ts"]
    assert "No test files" in call(root, "find_tests", path="src/db.py").content


def ci_log(text: str | Exception | None) -> ToolResult:
    def fetch() -> str | None:
        if isinstance(text, Exception):
            raise text
        return text

    box = Toolbox(Path("/nonexistent"), fetch)
    return box.run(ToolCall(id="c", name="get_ci_log", arguments=""))


def test_ci_log_is_cleaned_and_masked() -> None:
    stamp = "2026-12-18T18:00:00.1234567Z "
    text = f"Failed job: check\n{stamp}\x1b[31mError\x1b[0m: boom\n{stamp}API_KEY=abcd1234efgh"
    assert ci_log(text).content == "Failed job: check\nError: boom\nAPI_KEY=[REDACTED]"


def test_ci_log_keeps_the_end() -> None:
    content = ci_log("some output\n" * 5_000 + "the error").content
    assert len(content) == tools.MAX_RESULT_CHARS
    assert content.endswith("the error")


def test_no_failed_job_is_not_reported_as_a_pass() -> None:
    result = ci_log(None)
    assert not result.is_error
    assert "may still be running" in result.content


def test_unreadable_ci_log_is_an_error_result() -> None:
    result = ci_log(GitHubError("no access", 403))
    assert result.is_error
    assert "not available" in result.content


def test_unknown_tool_and_broken_json(root: Path) -> None:
    box = Toolbox(root, lambda: None)
    assert box.run(ToolCall(id="c", name="delete_repo", arguments="{}")).is_error
    assert box.run(ToolCall(id="c", name="read_file", arguments="{oops")).is_error


def test_every_spec_can_be_called(root: Path) -> None:
    box = Toolbox(root, lambda: None)
    for spec in TOOL_SPECS:
        result = box.run(ToolCall(id="c", name=spec.name, arguments="{}"))
        assert result.content != "Unknown tool."


def test_odd_file_names_can_be_sent_and_hide_tokens(root: Path) -> None:
    Path(os.fsdecode(bytes(root / "tests") + b"/caf\xe9_test.py")).write_text("needle\n")
    (root / "tests" / f"test_{TOKEN}.py").write_text("needle\n")
    for result in (
        call(root, "search", pattern="needle"),
        call(root, "find_tests", path="caf.py"),
        call(root, "find_tests", path="ghp_.py"),
    ):
        assert not result.is_error
        result.content.encode()  # raises for lone surrogates
        assert TOKEN not in result.content


def test_find_tests_caps_characters(root: Path) -> None:
    folder = root / "tests" / ("d" * 200) / ("e" * 200) / ("f" * 200)
    folder.mkdir(parents=True)
    for n in range(60):
        (folder / f"test_app_{n}.py").touch()
    content = call(root, "find_tests", path="app.py").content
    assert len(content) < tools.MAX_RESULT_CHARS + 100


def test_brace_glob_is_rejected(root: Path) -> None:
    assert call(root, "search", pattern="total", glob="*.{ts,tsx}").is_error
