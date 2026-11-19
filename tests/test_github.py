import pytest

from repomind.github import language_for, parse_repo_url


@pytest.mark.parametrize("url", [
    "https://github.com/pallets/click",
    "https://github.com/pallets/click/",
    "https://github.com/pallets/click.git",
    "github.com/pallets/click",
])
def test_parse_repo_url(url):
    assert parse_repo_url(url) == ("pallets", "click")


def test_parse_repo_url_rejects_other_sites():
    with pytest.raises(ValueError):
        parse_repo_url("https://gitlab.com/a/b")


def test_language_detection_skips_lock_and_minified_files():
    assert language_for("src/app.py") == "python"
    assert language_for("package-lock.json") is None
    assert language_for("static/app.min.js") is None
    assert language_for("Dockerfile") == "dockerfile"
