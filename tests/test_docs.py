"""Command lines and options in the documentation must exist."""
import importlib
import re
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SOURCES = [*sorted(ROOT.glob("*.md")), *sorted((ROOT / "sherox").glob("*.py"))]
_SOURCES.remove(ROOT / "CHANGELOG.md")          # describes old versions too
# A line with a command, also `$(sherox.lid …)` or `… | sherox.asr …`, up to a pipe or comment.
_COMMAND_RE = re.compile(r"""(?:^\s*|\$\(|\| *|python -m )(sherox\.\w+)((?: +(?:"[^"\n]*"|[^\s#|`)"])+)+)""",
                         re.M)


def _commands():
    seen = {}
    for path in _SOURCES:
        text = re.sub(r"\\{1,2}\n\s*", "", path.read_text(encoding="utf-8"))
        for m in _COMMAND_RE.finditer(text):
            if m[2].lstrip().startswith("-") and not re.search(r"[…\[]|\.\.\.", m[2]):
                seen.setdefault((m[1], m[2].strip()), path.name)
    return [pytest.param(tool, args, id=f"{name}: {tool} {args}")
            for (tool, args), name in seen.items()]


def _parse(tool: str, argv: list[str]):
    try:
        module = importlib.import_module(tool)
    except ImportError as exc:                  # an optional extra is missing
        pytest.skip(str(exc))
    parse = getattr(module, "parse_args", None) or getattr(module, "parse_server_args")
    with patch.object(sys, "argv", [tool, *argv]):
        return parse()


@pytest.mark.parametrize("tool, args", _commands())
def test_documented_command(tool, args, capsys):
    try:
        _parse(tool, shlex.split(args))
    except SystemExit:
        pytest.fail(capsys.readouterr().err)


def _option_tables():
    """The ``--option`` lines of each tool's section in the README."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for section in re.split(r"^#{2,3} ", readme, flags=re.M):
        tool = re.match(r"`(sherox\.\w+)`", section)
        options = re.findall(r"^(--[a-z-]+(?:, --[a-z-]+)*)", section, re.M)
        if tool and options:
            yield pytest.param(tool[1], ", ".join(options).split(", "), id=tool[1])


@pytest.mark.parametrize("tool, options", list(_option_tables()))
def test_documented_options(tool, options, capsys):
    with pytest.raises(SystemExit):
        _parse(tool, ["--help"])
    known = set(re.findall(r"--[a-z-]+", capsys.readouterr().out))
    assert [o for o in options if o not in known] == []
