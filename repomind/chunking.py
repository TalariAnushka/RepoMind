"""
Code-aware chunking.

Normal RAG cuts text every N characters, which can slice a function in half.
For Python we parse the code into a syntax tree (AST) and make one chunk per
function, method and class, so every chunk is a complete, meaningful unit.
Other languages fall back to overlapping windows of lines.
"""

import ast
from dataclasses import dataclass

from .github import SourceFile

WINDOW_LINES = 60      # size of a line-window chunk
OVERLAP_LINES = 10     # lines shared between neighbouring windows
MAX_SYMBOL_LINES = 120 # longer functions/classes are split into windows
SMALL_CLASS_LINES = 60 # classes up to this size stay in one chunk


@dataclass
class Chunk:
    path: str
    language: str
    start_line: int     # 1-based, inclusive
    end_line: int
    kind: str           # "function", "method", "class", "module" or "lines"
    symbol: str         # e.g. "Command.invoke"; empty for plain line windows
    text: str

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    @property
    def label(self) -> str:
        where = f"{self.path} (lines {self.start_line}-{self.end_line})"
        return f"{where} - {self.kind} {self.symbol}" if self.symbol else where

    def embedding_text(self) -> str:
        """What we embed: a short header gives the model context about where the code lives."""
        header = f"File: {self.path}\n"
        if self.symbol:
            header += f"{self.kind.capitalize()}: {self.symbol}\n"
        return header + self.text


def chunk_file(file: SourceFile) -> list[Chunk]:
    if file.language == "python":
        try:
            return _chunk_python(file)
        except SyntaxError:
            pass  # not valid Python 3 (e.g. Python 2 code): use line windows
    return _line_windows(file, 1, len(file.text.splitlines()), kind="lines", symbol="")


def _line_windows(file: SourceFile, start: int, end: int, kind: str, symbol: str) -> list[Chunk]:
    """Split lines start..end (1-based, inclusive) into overlapping windows."""
    lines = file.text.splitlines()
    chunks, step = [], WINDOW_LINES - OVERLAP_LINES
    first = start
    part = 1
    total_parts = max(1, -(-(end - start + 1 - OVERLAP_LINES) // step))
    while first <= end:
        last = min(first + WINDOW_LINES - 1, end)
        text = "\n".join(lines[first - 1:last])
        if text.strip():
            name = symbol if total_parts == 1 or not symbol else f"{symbol} (part {part})"
            chunks.append(Chunk(file.path, file.language, first, last, kind, name, text))
        if last == end:
            break
        first += step
        part += 1
    return chunks


def _node_span(node: ast.AST) -> tuple[int, int]:
    """Line range of a node, including its decorators."""
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return start, node.end_lineno


def _symbol_chunks(file: SourceFile, node: ast.AST, kind: str, symbol: str) -> list[Chunk]:
    start, end = _node_span(node)
    if end - start + 1 > MAX_SYMBOL_LINES:
        return _line_windows(file, start, end, kind, symbol)
    lines = file.text.splitlines()
    return [Chunk(file.path, file.language, start, end, kind, symbol,
                  "\n".join(lines[start - 1:end]))]


def _chunk_python(file: SourceFile) -> list[Chunk]:
    tree = ast.parse(file.text)
    lines = file.text.splitlines()
    chunks: list[Chunk] = []
    covered: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            chunks += _symbol_chunks(file, node, "function", node.name)
        elif isinstance(node, ast.ClassDef):
            start, end = _node_span(node)
            if end - start + 1 <= SMALL_CLASS_LINES:
                chunks += _symbol_chunks(file, node, "class", node.name)
            else:
                methods = [n for n in node.body
                           if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                # Class "header": signature, docstring and attributes before the first method.
                header_end = _node_span(methods[0])[0] - 1 if methods else end
                if header_end - start + 1 > MAX_SYMBOL_LINES:   # very long docstring
                    chunks += _line_windows(file, start, header_end, "class", node.name)
                else:
                    header = "\n".join(lines[start - 1:header_end])
                    chunks.append(Chunk(file.path, file.language, start, header_end,
                                        "class", node.name, header))
                for method in methods:
                    chunks += _symbol_chunks(file, method, "method", f"{node.name}.{method.name}")
        else:
            continue
        s, e = _node_span(node)
        covered.update(range(s, e + 1))

    # Everything outside functions and classes: imports, constants, scripts.
    leftover = [n for n in range(1, len(lines) + 1)
                if n not in covered and lines[n - 1].strip()]
    for block_start, block_end in _runs(leftover):
        chunks += _line_windows(file, block_start, block_end, "module", "")
    chunks.sort(key=lambda c: c.start_line)
    return chunks


def _runs(numbers: list[int], gap: int = 3) -> list[tuple[int, int]]:
    """Group line numbers into runs, allowing small gaps: [1,2,3,9,10] -> [(1,3),(9,10)]."""
    runs = []
    for n in numbers:
        if runs and n - runs[-1][1] <= gap:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return [tuple(r) for r in runs]
