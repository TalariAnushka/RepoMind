"""Download a public GitHub repository and read its source files."""

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import httpx

from . import config

# File extension -> language name (also used for syntax highlighting in the UI).
LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java", ".kt": "kotlin",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".php": "php", ".cs": "csharp",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".swift": "swift", ".scala": "scala", ".sh": "bash", ".sql": "sql",
    ".html": "html", ".css": "css", ".vue": "html", ".svelte": "html",
    ".md": "markdown", ".rst": "rst", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
    ".json": "json", ".cfg": "ini", ".ini": "ini",
}
SPECIAL_FILES = {"Dockerfile": "dockerfile", "Makefile": "makefile"}

SKIP_DIRS = {
    ".git", "node_modules", "vendor", "dist", "build", "__pycache__", ".venv", "venv",
    "env", "site-packages", ".next", ".nuxt", "coverage", ".idea", ".vscode", "target",
    ".mypy_cache", ".pytest_cache", ".tox", "out",
}
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock",
    "composer.lock", "Gemfile.lock", "uv.lock",
}

REPO_URL = re.compile(r"(?:https?://)?(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?(?:[#?].*)?$")


@dataclass
class SourceFile:
    path: str
    text: str
    language: str


@dataclass
class RepoSnapshot:
    owner: str
    name: str
    commit: str
    files: list[SourceFile] = field(default_factory=list)
    skipped: int = 0

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    def line_url(self, path: str, start: int, end: int) -> str:
        """Permanent link to exact lines at the indexed commit."""
        return f"https://github.com/{self.full_name}/blob/{self.commit}/{path}#L{start}-L{end}"


def parse_repo_url(url: str) -> tuple[str, str]:
    """'https://github.com/pallets/click' -> ('pallets', 'click')."""
    match = REPO_URL.match(url.strip())
    if not match:
        raise ValueError("Please enter a GitHub repository URL like https://github.com/owner/repo")
    return match.group(1), match.group(2)


def language_for(path: str) -> str | None:
    p = PurePosixPath(path)
    if p.name in SPECIAL_FILES:
        return SPECIAL_FILES[p.name]
    if p.name.endswith(".min.js") or p.name in SKIP_FILES:
        return None
    return LANGUAGES.get(p.suffix.lower())


def download_repo(url: str) -> RepoSnapshot:
    """Download the default branch as a zip and keep the readable source files."""
    owner, name = parse_repo_url(url)
    archive = f"https://github.com/{owner}/{name}/archive/HEAD.zip"
    response = httpx.get(archive, follow_redirects=True, timeout=120)
    if response.status_code == 404:
        raise ValueError(f"Repository {owner}/{name} was not found, or it is private.")
    response.raise_for_status()
    if len(response.content) > config.MAX_ZIP_BYTES:
        raise ValueError("This repository is too large to index.")

    zf = zipfile.ZipFile(io.BytesIO(response.content))
    root = zf.namelist()[0].split("/")[0]            # e.g. "click-08b803c..."
    commit = root.rsplit("-", 1)[-1]                   # the commit SHA at the end
    snapshot = RepoSnapshot(owner=owner, name=name, commit=commit)

    for info in zf.infolist():
        if info.is_dir():
            continue
        path = info.filename.split("/", 1)[1]          # drop the root folder
        parts = path.split("/")
        language = language_for(path)
        if language is None or any(part in SKIP_DIRS for part in parts[:-1]):
            continue
        if info.file_size > config.MAX_FILE_BYTES or len(snapshot.files) >= config.MAX_FILES:
            snapshot.skipped += 1
            continue
        raw = zf.read(info)
        if b"\x00" in raw:                             # binary file
            continue
        text = raw.decode("utf-8", errors="replace")
        if text.strip():
            snapshot.files.append(SourceFile(path=path, text=text, language=language))
    return snapshot
