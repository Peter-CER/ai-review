import time

import pytest

from ai_reviewer.diff import parse_patch
from ai_reviewer.redact import MASK, Secret, redact, redact_log, redact_patch

KEY_BODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"
NEW_BODY = "MIIEowIBAAKCAQEAnewnewnewnewnew1"
BEGIN = "-----BEGIN " + "RSA PRIVATE KEY-----"
END = "-----END " + "RSA PRIVATE KEY-----"


def added(*lines: str) -> str:
    return f"@@ -0,0 +1,{len(lines)} @@\n" + "\n".join(f"+{line}" for line in lines)


def found(*lines: str) -> list[Secret]:
    return redact_patch(added(*lines))[1]


@pytest.mark.parametrize(
    ("line", "secret"),
    [
        ("key = AKIAIOSFODNN7ABCDEFG", "AKIAIOSFODNN7ABCDEFG"),
        ("token: ghp_abcdefghijklmnopqrstuvwxyz0123456789", "ghp_abcdef"),
        ("x = github_pat_11ABCDEFG0abcdefghijklmnop", "github_pat_11"),
        ('password = "hunter2!"', "hunter2!"),
        ("'api_key': 'sk-12345678'", "sk-12345678"),
        ('DB_PASSWORD: str = "hunter2!"', "hunter2!"),
        ('password := "hunter22x"', "hunter22x"),
        ("'password' => 'hunter22x'", "hunter22x"),
        ('const password: string = "hunter22x";', "hunter22x"),
        ('password = b"hunter22x"', "hunter22x"),
        ('password = "it\'s-secret1"', "secret1"),
        ("API_KEY=abcd1234efgh", "abcd1234efgh"),
        ("export API_KEY=abcd1234efgh", "abcd1234efgh"),
        ("API_KEY=abcd1234efgh  # prod", "abcd1234efgh"),
        ("DB_PASSWORD=ab$cd12345", "cd12345"),
        ("      - DB_PASSWORD=hunter22xyz", "hunter22xyz"),
        ("ENV API_KEY=abcd1234efgh", "abcd1234efgh"),
        ("  password: hunter22xyz", "hunter22xyz"),
    ],
)
def test_secret_is_masked_and_reported(line: str, secret: str) -> None:
    assert secret not in redact(line)
    assert MASK in redact(line)
    assert [s.line for s in found(line)] == [1]


@pytest.mark.parametrize(
    "line",
    [
        'password = os.environ["DB_PASSWORD"]',
        "    api_key=settings.llm_api_key",
        "    password: SecretStr",
        "    llm_api_key: SecretStr | None = None",
        'if password == "hunter22":',
        "password = get_password()",
        "API_KEY=$OTHER_KEY1",
        f'if "{BEGIN}" in text:',
    ],
)
def test_ordinary_code_is_untouched(line: str) -> None:
    assert redact(line) == line
    assert found(line, "    return True") == []


@pytest.mark.parametrize(
    "line",
    [
        'password = "changeme1"',
        'password = "your-api-key1"',
        'password = "Enter your password"',
        'API_KEY = "api_key"',
        'access_key = "accessKey"',
        '"password": "Passwort"',
        "PASSWORD=self.password1",
    ],
)
def test_placeholders_and_labels_are_masked_but_not_reported(line: str) -> None:
    assert MASK in redact(line)
    assert found(line) == []


def test_pattern_matches_are_less_certain_than_known_formats() -> None:
    assert found('password = "hunter2!"')[0].confidence < 1
    assert found("AKIAIOSFODNN7ABCDEFG")[0].confidence == 1


def test_private_key_block_is_masked_and_reported_once() -> None:
    lines = ["before", BEGIN, KEY_BODY, "short==", END, "after"]
    assert redact("\n".join(lines)).split("\n") == ["before", *[MASK] * 4, "after"]
    assert [(s.line, s.kind) for s in found(*lines)] == [(2, "private key")]


def test_pgp_key_with_blank_line_and_headers_is_masked() -> None:
    begin = "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----"
    end = "-----END PGP " + "PRIVATE KEY BLOCK-----"
    assert KEY_BODY not in redact(f"{begin}\nVersion: GnuPG v2\n\n{KEY_BODY}\n{end}")


def test_escaped_one_line_key_is_masked() -> None:
    line = f'KEY = "{BEGIN}\\n{KEY_BODY}\\n{END}"'
    assert KEY_BODY not in redact(line)
    assert redact(f"{line}\nafter").endswith("\nafter")


def test_key_that_starts_above_the_visible_lines_is_masked() -> None:
    assert redact(f"x = 1\n{KEY_BODY}\n{END}").split("\n")[:2] == ["x = 1", MASK]


def test_redacted_diff_still_parses_with_the_same_lines() -> None:
    patch = (
        f"@@ -1,5 +1,5 @@\n-{BEGIN}\n-{KEY_BODY}\n-{END}\n+{BEGIN}\n+{KEY_BODY}\n+{END}\n"
        " x = 1\n y = 2\n@@ -20 +20 @@\n-a\n+b"
    )
    redacted, _ = redact_patch(patch)
    assert KEY_BODY not in redacted

    def shape(text: str) -> list[tuple[str, int | None]]:
        return [(ln.kind, ln.new_line) for hunk in parse_patch(text) for ln in hunk.lines]

    assert shape(redacted) == shape(patch)
    assert " x = 1" in redacted


@pytest.mark.parametrize(
    "patch",
    [
        f"@@ -1,3 +1,3 @@\n {BEGIN}\n-{KEY_BODY}\n+{NEW_BODY}\n {END}",
        f"@@ -1,3 +1,3 @@\n {BEGIN}\n-{KEY_BODY}\n-{END}\n\\ No newline at end of file\n"
        f"+{NEW_BODY}\n+{END}",
    ],
    ids=["body only", "body and end"],
)
def test_replaced_key_is_masked_and_reported(patch: str) -> None:
    redacted, secrets = redact_patch(patch)
    assert KEY_BODY not in redacted
    assert NEW_BODY not in redacted
    assert [(s.line, s.kind) for s in secrets] == [(2, "private key")]


def test_key_marker_in_the_hunk_header() -> None:
    patch = f'@@ -5,2 +5,3 @@ KEY = """{BEGIN}\n {KEY_BODY}\n+{NEW_BODY}\n {END}'
    redacted, secrets = redact_patch(patch)
    assert redacted.startswith(f"@@ -5,2 +5,3 @@ {MASK}\n")
    assert KEY_BODY not in redacted
    assert [s.line for s in secrets] == [6]


def test_key_cut_off_by_the_hunk_does_not_mask_the_next_hunk() -> None:
    patch = f"@@ -0,0 +1,2 @@\n+{BEGIN}\n+{KEY_BODY}\n@@ -9 +11 @@\n-a\n+b"
    assert redact_patch(patch)[0].endswith("@@ -9 +11 @@\n-a\n+b")


@pytest.mark.parametrize(
    "line",
    [
        " " * 1_000_000 + "x",
        "password:" + " " * 1_000_000 + "x",
        "password=" * 100_000,
        "+" * 1_000_000 + "x",
        "API_KEY=" + "a" * 1_000_000 + " x",
    ],
    ids=["spaces", "name and spaces", "names", "base64", "value"],
)
def test_hostile_lines_do_not_hang(line: str) -> None:
    started = time.monotonic()
    redact(f"{BEGIN}\n{line}\n" + "\n".join([line[:5_000]] * 20) + f"\n{END}")
    redact(line)
    assert time.monotonic() - started < 2


@pytest.mark.parametrize(
    "line",
    [
        "+ export API_KEY=abcd1234efgh",
        "docker run -e API_KEY=abcd1234efgh img",
        "API_KEY=abcd1234efgh cmd run",
        "Authorization: Bearer abcd1234efgh5678",
    ],
)
def test_secrets_inside_log_lines_are_masked(line: str) -> None:
    assert "abcd1234" not in redact_log(line)
