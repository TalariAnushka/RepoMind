from repomind.chunking import chunk_file
from repomind.github import SourceFile

PY_CODE = '''import os

LIMIT = 10


@decorator
def login(user, password):
    """Check a password."""
    return user == "admin"


class Small:
    def a(self):
        return 1
'''


def test_python_functions_and_classes_become_chunks():
    chunks = chunk_file(SourceFile("auth.py", PY_CODE, "python"))
    by_symbol = {c.symbol: c for c in chunks}
    assert by_symbol["login"].kind == "function"
    assert by_symbol["login"].start_line == 6          # decorator line included
    assert by_symbol["login"].text.startswith("@decorator")
    assert by_symbol["Small"].kind == "class"
    assert any(c.kind == "module" and "import os" in c.text for c in chunks)


def test_large_class_is_split_into_methods():
    methods = "\n".join(f"    def m{i}(self):\n" + "        x = 1\n" * 10 for i in range(8))
    code = "class Big:\n    \"\"\"Doc.\"\"\"\n    size = 3\n\n" + methods
    chunks = chunk_file(SourceFile("big.py", code, "python"))
    symbols = [c.symbol for c in chunks]
    assert "Big" in symbols                       # class header chunk
    assert "Big.m0" in symbols and "Big.m7" in symbols
    header = next(c for c in chunks if c.symbol == "Big")
    assert "size = 3" in header.text and "def m0" not in header.text


def test_invalid_python_falls_back_to_line_windows():
    chunks = chunk_file(SourceFile("old.py", "print 'python 2'\n", "python"))
    assert [c.kind for c in chunks] == ["lines"]


def test_line_windows_cover_every_line_with_overlap():
    text = "\n".join(f"line {i}" for i in range(1, 151))
    chunks = chunk_file(SourceFile("app.js", text, "javascript"))
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 150
    assert chunks[1].start_line < chunks[0].end_line   # neighbours overlap
