"""YAML loading that remembers the line number of every key and list item.

PyYAML's plain `safe_load` throws line info away; we compose the node tree first so the
compiler can say "workflow.yaml:12: ..." for every problem.
"""
from __future__ import annotations

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

Path = tuple


class YamlSyntaxError(Exception):
    def __init__(self, line: int, message: str):
        super().__init__(message)
        self.line, self.message = line, message


def load_with_lines(text: str) -> tuple[object, dict[Path, int], list[tuple[int, str]]]:
    """-> (data, {path: 1-based line}, [(line, message) for duplicate keys])"""
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            return None, {(): 1}, []
        data = loader.construct_document(node)
    except yaml.MarkedYAMLError as e:
        mark = e.problem_mark or e.context_mark
        raise YamlSyntaxError((mark.line + 1) if mark else 1, e.problem or str(e)) from None
    finally:
        loader.dispose()

    lines: dict[Path, int] = {(): node.start_mark.line + 1}
    dups: list[tuple[int, str]] = []

    def walk(n, path: Path) -> None:
        if isinstance(n, MappingNode):
            seen: set = set()
            for k, v in n.value:
                key = k.value if isinstance(k, ScalarNode) else None
                if key in seen:
                    dups.append((k.start_mark.line + 1, f"duplicate key {key!r}"))
                seen.add(key)
                lines.setdefault(path + (key,), k.start_mark.line + 1)
                walk(v, path + (key,))
        elif isinstance(n, SequenceNode):
            for i, item in enumerate(n.value):
                lines[path + (i,)] = item.start_mark.line + 1
                walk(item, path + (i,))

    walk(node, ())
    return data, lines, dups


def line_for(lines: dict[Path, int], path: Path) -> int:
    """Line of `path`, falling back to the nearest existing parent (e.g. for a missing field)."""
    p = tuple(path)
    while p and p not in lines:
        p = p[:-1]
    return lines.get(p, 1)
