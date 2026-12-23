"""Cycle 247: the package import graph is acyclic (SCC-break pin).

Before this cycle the all-import graph carried a 17-module strongly
connected component held together by lazy (call-time) imports, plus
a pack<->verify 2-cycle. Lazy edges make import order load-bearing:
a module that is only safe because some other module happened to be
imported first is a latent ImportError. The cycle-247 refactor
(frontiermath leaf, instrument-owned cell validators, producer-side
cache-profile validator, serving-owned fidelity/analysis, CLI-layer
surface-noise diff and bundle dispatch, and the two family dispatch
modules) removed every lazy cross-family edge, so both the
all-import graph and the top-level graph are DAGs.

These tests pin that state:

- the all-import graph (top-level, lazy, and TYPE_CHECKING edges)
  has no SCC larger than one module;
- the top-level graph is acyclic on its own;
- every formerly cyclic module imports cleanly as the first import
  in a fresh interpreter (import order is not load-bearing);
- the detector itself discriminates: adding one synthetic lazy
  back-edge to the extracted graph makes Tarjan report an SCC.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path

from tests._test_conventions import nonempty_glob

PKG = Path(__file__).parent.parent / "model_protocol_lab"

# The 17 modules of the pre-cycle-247 SCC, plus pack/verify (the
# 2-cycle) and the three modules this cycle created.
FORMERLY_CYCLIC = (
    "diffbackends",
    "diffreports",
    "diffreports_core",
    "diffreports_forms",
    "diffreports_probes",
    "diffreports_runlevel",
    "diffreports_text",
    "experiments",
    "experiments_runlevel",
    "reporting",
    "reporting_core",
    "reporting_forms",
    "reporting_probes",
    "reporting_runlevel",
    "reporting_text",
    "servingbackends",
    "surfacenoise",
    "pack",
    "verify",
    "frontiermath",
    "diffreports_dispatch",
    "reporting_dispatch",
)


def _module_names() -> set[str]:
    return {path.stem for path in nonempty_glob(PKG, "*.py")}


def _edges(tree: ast.Module, modules: set[str], *, top_level_only: bool) -> set[str]:
    found: set[str] = set()
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if node.module:
                target = node.module.split(".")[0]
                if target in modules:
                    found.add(target)
            else:
                for alias in node.names:
                    if alias.name in modules:
                        found.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("model_protocol_lab."):
                    target = alias.name.split(".")[1]
                    if target in modules:
                        found.add(target)
    return found


def _graph(*, top_level_only: bool) -> dict[str, set[str]]:
    modules = _module_names()
    graph: dict[str, set[str]] = {}
    for path in sorted(nonempty_glob(PKG, "*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        graph[path.stem] = _edges(tree, modules, top_level_only=top_level_only)
    return graph


def _sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    """Tarjan's algorithm; returns SCCs larger than one module."""
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = [0]

    def visit(node: str) -> None:
        index_of[node] = lowlink[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        for target in sorted(graph.get(node, ())):
            if target not in index_of:
                visit(target)
                lowlink[node] = min(lowlink[node], lowlink[target])
            elif target in on_stack:
                lowlink[node] = min(lowlink[node], index_of[target])
        if lowlink[node] == index_of[node]:
            component = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                components.append(sorted(component))

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    for node in graph:
        if node not in index_of:
            visit(node)
    return components


class TestImportGraphAcyclic(unittest.TestCase):
    """Test import graph acyclic."""

    def test_all_import_graph_has_no_scc(self):
        """Test all import graph has no scc."""
        self.assertEqual(_sccs(_graph(top_level_only=False)), [])

    def test_top_level_graph_has_no_scc(self):
        """Test top level graph has no scc."""
        self.assertEqual(_sccs(_graph(top_level_only=True)), [])

    def test_detector_catches_a_synthetic_back_edge(self):
        """Test detector catches a synthetic back edge."""
        graph = _graph(top_level_only=False)
        # reporting_runlevel -> frontiermath exists; the reverse
        # edge would close a cycle the detector must report.
        self.assertIn("frontiermath", graph["reporting_runlevel"])
        graph["frontiermath"] = {"reporting_runlevel"}
        components = _sccs(graph)
        self.assertTrue(
            any("frontiermath" in comp and "reporting_runlevel" in comp for comp in components),
            f"detector missed the synthetic cycle: {components}",
        )

    def test_formerly_cyclic_modules_import_first(self):
        """Test formerly cyclic modules import first."""
        for name in FORMERLY_CYCLIC:
            with self.subTest(module=name):
                proc = subprocess.run(
                    [sys.executable, "-c", f"import model_protocol_lab.{name}"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"importing {name} first failed:\n{proc.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
