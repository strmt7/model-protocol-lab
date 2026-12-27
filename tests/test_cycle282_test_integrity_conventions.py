"""Cycle 282: shared hypothesis profile + glob non-empty convention.

Spec: the Dec 16 test-integrity audit, recommendation 9 — retire the
flake-scan residuals with shared mechanisms: one hypothesis settings
profile (``derandomize`` + ``deadline=None``) and a non-empty
assertion convention for glob/corpus loops, so a glob matching
nothing fails loudly instead of passing every per-file assertion
vacuously. These tests pin both conventions over the whole suite by
AST census, with synthetic plants proving the census can fire.

BH19-15: the census resolves decorator and sink identity by binding,
not spelling — aliases, ``hypothesis.given`` attribute form, a
redefined ``FUZZ`` constant, or a shadow ``property_settings`` /
``nonempty_glob`` definition are all seen for what they are. An
imported ``FUZZ``/``FILE_FUZZ`` counts as the shared profile only
when its home module defines it sanctioned (module-level
``FUZZ = property_settings(...)`` with the resolved binding, never
rebound); an unresolvable home fails closed.

BH20-14/22: alias/getattr/importlib/star/subscript/partial
indirection resolves, applied ``given(...)(f)`` counts, and any
rebind form after a sanctioned FUZZ definition poisons it (in
module and in the cross-module registry).

BH19-34: the collection census covers every direct directory
collection — ``.glob``/``.rglob``/``.iterdir``, ``os.listdir`` /
``os.scandir`` / ``os.walk``, and the ``glob`` module's
``glob``/``iglob`` — each site either routed through
``nonempty_glob``/``nonempty_rglob`` or enumerated below with its
reason (exact-listing and empty-expectation assertions are
non-vacuous by construction; the two ``os.listdir`` family listings
assert their denominator in-method). The census scans ``test_*.py``
only: ``tests/_mutation_gate.py``'s direct glob stays outside it —
pyc cleanup there is possibly-empty by design.
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from hypothesis import HealthCheck

from tests._test_conventions import nonempty_glob, nonempty_rglob, property_settings

TESTS_DIR = Path(__file__).resolve().parent

# Direct collection calls that legitimately expect possibly-empty
# results, each with its reason, keyed (file, kind, enclosing
# qualname, pattern) — the qualname is line-stable, so a rename
# forces re-audit. Pattern is None where the call takes none
# (iterdir/listdir/scandir/walk) or the pattern is not a literal.
# Every other census collection in the suite goes through
# nonempty_glob/nonempty_rglob.
_DIRECT_COLLECTION_EXCEPTIONS = {
    (
        "test_adapter_integration.py",
        "iterdir",
        "TinyGPT2AdapterTests.test_pickle_weights_are_not_used",
        None,
    ): "assertIn model.safetensors pins the denominator",
    (
        "test_cycle132_security_findings.py",
        "iterdir",
        "TestSymlinkReportDir.test_symlinked_leaf_rejected_with_allow_empty",
        None,
    ): "exact empty listing after refusal",
    (
        "test_cycle161_crawl4ai_tool.py",
        "glob",
        "CrawlerContracts.test_install_repairs_incomplete_browser_cache",
        ".install-*",
    ): "leftover-cache assertion expects empty",
    (
        "test_cycle16_stop_matrix_verify.py",
        "os.listdir",
        "StopMatrixSensitivityTests._mutated",
        None,
    ): "fam_paths denominator asserted in-method (BH19-34)",
    (
        "test_cycle17_sensitivity_sweep_verify.py",
        "os.listdir",
        "SweepSensitivityTests._mutated",
        None,
    ): "fam_paths denominator asserted in-method (BH19-34)",
    (
        "test_cycle36_debug_repl_verify.py",
        "rglob",
        "TestRunDebug.test_cli_debug_script_end_to_end",
        "*",
    ): "temp-home leftover listing, compared exactly",
    (
        "test_cycle60_concurrency_robustness.py",
        "glob",
        "TestMutantRootsPidScoped.test_cycle20_staged_file_is_pid_scoped",
        None,
    ): "PID-staged file, length asserted in-method",
    (
        "test_cycle97_hostile_environment.py",
        "iterdir",
        "SaveReportAdversarialTests.test_write_permission_denied_no_partial_files",
        None,
    ): "exact empty listing after denied write",
    (
        "test_cycle97_hostile_environment.py",
        "iterdir",
        "SaveReportAdversarialTests.test_second_file_failure_removes_first",
        None,
    ): "exact empty listing, no half-built pair",
    (
        "test_hardening.py",
        "iterdir",
        "RoundThreeFixTests.test_prepare_report_dir_never_chmods_through_symlink",
        None,
    ): "exact empty listing of the symlink target",
    (
        "test_local_ci.py",
        "iterdir",
        "SourceAndVerdictTests.test_receipt_write_preserves_full_newline_terminated_json",
        None,
    ): "exact one-entry listing compared to [path]",
    (
        "test_w3_windows_workflow.py",
        "iterdir",
        "TestNativePrecisionReceipt.test_actual_nonzero_child_retains_log_and_numeric_status",
        None,
    ): "exact one-entry listing compared to [log]",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "SavePairTests.test_save_stamps_pair_and_cleans_staging",
        None,
    ): "exact two-entry listing compared by name",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "SavePairTests.test_failed_second_rename_leaves_no_pair",
        None,
    ): "exact empty listing after failed rename",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "CrashLeftoverResumeTests._assert_valid_pair",
        None,
    ): "exact three-entry listing compared by name",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "PairCoverageTests.test_staged_fdopen_failure_cleans_up",
        None,
    ): "exact empty listing after staging failure",
    (
        "test_w5_artifact_smoke.py",
        "iterdir",
        "ArtifactSmokeEndToEndTests.test_repeated_smoke_owns_fresh_scratch_and_receipt_binds_the_copy",
        None,
    ): "exact one-entry listing compared to [sentinel]",
    (
        "test_w5_census_gate.py",
        "glob",
        "TestReleaseBuildWiring.test_stray_in_package_tree_refuses_build",
        "*",
    ): "temp output listing expects empty after refusal",
    (
        "test_w5_census_gate.py",
        "glob",
        "TestReleaseBuildWiring.test_fifo_in_package_tree_refuses_build_by_name",
        "*",
    ): "temp output listing expects empty after refusal",
    (
        "test_w5_rebuild_check.py",
        "iterdir",
        "RebuildCheckTests.test_byte_identical_rebuild_passes",
        None,
    ): "exact one-entry listing compared to [sentinel]",
    (
        "test_w5_sdist_scope.py",
        "iterdir",
        "<module>",
        None,
    ): "checkout root listing; derived taint set asserted nonempty by plant test",
    (
        "test_wave20_wiring_pins.py",
        "iterdir",
        "ConfigPinTests.test_config_is_pinned_and_unshadowed",
        None,
    ): "checkout root listing for shadow-config absence; pyproject read pins denominator",
    (
        "test_wave20_wiring_pins.py",
        "iterdir",
        "ConfigPinTests.test_config_pin_detects_weakening_plants",
        None,
    ): "checkout root listing for shadow-config absence; pyproject read pins denominator",
    (
        "test_wave21_wiring_pins.py",
        "rglob",
        "snapshot",
        "*",
    ): "whole-tree config census; golden comparison pins denominator",
    (
        "test_cycle291_wave19_fence.py",
        "rglob",
        "_scope_fixture",
        "*",
    ): "fixture member enumeration; SOURCES set equality pins denominator",
}

_CONVENTIONS = ("property_settings", "nonempty_glob", "nonempty_rglob")
_TRACKED = frozenset({"given", "settings", "FUZZ", "FILE_FUZZ", *_CONVENTIONS})
# A def/class with one of these names anywhere shadows the convention
# (given/settings are excluded: local variables and methods with
# those names are common and harmless — module-level rebinding of
# given/settings is still flagged below).
_SHADOW_DEFS = frozenset({"FUZZ", "FILE_FUZZ", *_CONVENTIONS})


def _const_str(node: ast.expr) -> str | None:
    """Constant-fold a string expression (concat/join/format-free)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _const_str(node.left), _const_str(node.right)
        return left + right if left is not None and right is not None else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and node.args
        and isinstance(node.args[0], (ast.List, ast.Tuple))
    ):
        separator = _const_str(node.func.value)
        parts = [_const_str(element) for element in node.args[0].elts]
        if separator is not None and all(part is not None for part in parts):
            return separator.join(part for part in parts if part is not None)
    return None


def _module_bindings(tree: ast.Module) -> dict[str, str]:
    """Map each imported name to its resolved origin (BH20-14).

    Origins: ``hypothesis.given``/``hypothesis.settings``,
    ``conventions.<name>``, ``module.hypothesis``,
    ``module.conventions``, ``module.tests``, ``module.importlib``,
    ``importlib.import_module``, ``functools.partial``, and
    ``imported_fuzz:<home-module>.<name>`` for a ``FUZZ``/``FILE_FUZZ``
    imported from another test module (sanctioned only via the
    cross-module registry). Star imports from hypothesis/the
    conventions bind their tracked names; a tracked name imported
    from anywhere else binds as ``unbound:<name>`` so the use site
    fails closed instead of reading as an unknown decorator.
    """
    bindings: dict[str, str] = {}
    # Imports at any level bind (a function-level
    # ``from tests._test_conventions import nonempty_glob`` is the
    # same binding); rebinding/shadow checks stay module-level.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "*":
                    if module == "hypothesis":
                        bindings["given"] = "hypothesis.given"
                        bindings["settings"] = "hypothesis.settings"
                    elif module in ("tests._test_conventions", "_test_conventions"):
                        for name in _CONVENTIONS:
                            bindings[name] = f"conventions.{name}"
                    continue
                if module == "hypothesis" and alias.name in ("given", "settings"):
                    bindings[local] = f"hypothesis.{alias.name}"
                elif module in ("tests._test_conventions", "_test_conventions") and (
                    alias.name in _CONVENTIONS
                ):
                    bindings[local] = f"conventions.{alias.name}"
                elif module == "tests" and alias.name == "_test_conventions":
                    bindings[local] = "module.conventions"
                elif module == "importlib" and alias.name == "import_module":
                    bindings[local] = "importlib.import_module"
                elif module == "functools" and alias.name == "partial":
                    bindings[local] = "functools.partial"
                elif alias.name in ("FUZZ", "FILE_FUZZ"):
                    home = module.rsplit(".", 1)[-1]
                    bindings[local] = f"imported_fuzz:{home}.{alias.name}"
                elif alias.name in _TRACKED or local in _TRACKED:
                    bindings[local] = f"unbound:{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "hypothesis":
                    bindings[alias.asname or "hypothesis"] = "module.hypothesis"
                elif alias.name == "importlib":
                    bindings[alias.asname or "importlib"] = "module.importlib"
                elif alias.name == "functools":
                    bindings[alias.asname or "functools"] = "module.functools"
                elif alias.name in ("tests._test_conventions", "_test_conventions"):
                    # Without ``as``, ``import tests._test_conventions``
                    # binds ``tests``; the attribute chain resolves.
                    bindings[alias.asname or alias.name.split(".")[0]] = (
                        "module.conventions" if alias.asname else "module.tests"
                    )
                elif alias.name == "tests":
                    bindings[alias.asname or "tests"] = "module.tests"
    return bindings


def _module_origin(node: ast.expr, bindings: dict[str, str]) -> str | None:
    """Origin of a module-valued expression, or None."""
    if isinstance(node, ast.Name):
        origin = bindings.get(node.id)
        return origin if origin is not None and origin.startswith("module.") else None
    if isinstance(node, ast.Attribute) and node.attr == "_test_conventions":
        if _module_origin(node.value, bindings) == "module.tests":
            return "module.conventions"
        return None
    if isinstance(node, ast.Call) and node.args:
        # importlib.import_module('hypothesis') / import_module(...)
        func_origin = _resolve(node.func, bindings)
        if func_origin == "importlib.import_module" or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and _module_origin(node.func.value, bindings) == "module.importlib"
        ):
            name = _const_str(node.args[0])
            if name == "hypothesis":
                return "module.hypothesis"
            if name in ("tests._test_conventions", "_test_conventions"):
                return "module.conventions"
            if name == "tests":
                return "module.tests"
    return None


def _member_origin(module_origin: str | None, name: str) -> str | None:
    """Origin of ``<module>.<name>`` for a tracked member, or None."""
    if module_origin == "module.hypothesis" and name in ("given", "settings"):
        return f"hypothesis.{name}"
    if module_origin == "module.conventions" and name in _CONVENTIONS:
        return f"conventions.{name}"
    if module_origin == "module.importlib" and name == "import_module":
        return "importlib.import_module"
    if module_origin == "module.functools" and name == "partial":
        return "functools.partial"
    return f"unbound:{name}" if name in _TRACKED else None


def _resolve(node: ast.expr, bindings: dict[str, str]) -> str | None:
    """Resolve a decorator/call target expression to its origin.

    BH20-14: one-hop indirection resolves too — alias chains are
    propagated into ``bindings`` by the census, and here subscript
    selection (``[given][0]``, ``{'g': given}['g']``,
    ``vars(hypothesis)['given']``, ``hypothesis.__dict__['given']``),
    ``getattr(module, 'giv' + 'en')``, ``partial(given, ...)`` and
    ``given.__call__`` all resolve to the tracked origin.
    """
    if isinstance(node, ast.Call):
        func = node.func
        # getattr(obj, 'name') used as the callable itself.
        if isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2:
            name = _const_str(node.args[1])
            if name is not None:
                origin = _member_origin(_module_origin(node.args[0], bindings), name)
                if origin is not None:
                    return origin
                # getattr(anything, 'given') still spells a tracked
                # member; fail closed at the use site.
                if name in _TRACKED:
                    return f"unbound:{name}"
            return None
        if _resolve(func, bindings) == "functools.partial" and node.args:
            return _resolve(node.args[0], bindings)
        return _resolve(func, bindings)
    if isinstance(node, ast.Name):
        if node.id in bindings:
            return bindings[node.id]
        return f"unbound:{node.id}" if node.id in _TRACKED else None
    if isinstance(node, ast.Attribute):
        if node.attr == "__call__":
            return _resolve(node.value, bindings)
        origin = _member_origin(_module_origin(node.value, bindings), node.attr)
        if origin is not None:
            return origin
        return f"unbound:{node.attr}" if node.attr in _TRACKED else None
    if isinstance(node, ast.Subscript):
        # vars(module)['given'] / module.__dict__['given']
        name = _const_str(node.slice)
        base = node.value
        module_node: ast.expr | None = None
        if (
            isinstance(base, ast.Call)
            and isinstance(base.func, ast.Name)
            and base.func.id == "vars"
            and base.args
        ):
            module_node = base.args[0]
        elif isinstance(base, ast.Attribute) and base.attr == "__dict__":
            module_node = base.value
        if module_node is not None and name is not None:
            origin = _member_origin(_module_origin(module_node, bindings), name)
            if origin is not None:
                return origin
            return f"unbound:{name}" if name in _TRACKED else None
        if isinstance(base, (ast.List, ast.Tuple)) and isinstance(node.slice, ast.Constant):
            index = node.slice.value
            if isinstance(index, int) and -len(base.elts) <= index < len(base.elts):
                return _resolve(base.elts[index], bindings)
        if isinstance(base, ast.Dict) and name is not None:
            for key, value in zip(base.keys, base.values, strict=True):
                if key is not None and _const_str(key) == name:
                    return _resolve(value, bindings)
        return None
    return None


def _binding_events(
    tree: ast.Module,
) -> list[tuple[str, ast.expr | None, bool]]:
    """Module-scope binding events as (name, value, is_plain_assign).

    BH20-22: every form that can (re)bind a module name counts, not
    just a top-level plain assignment — conditional/try/for/with
    nesting, tuple unpacking, walrus, augmented assignment,
    ``del``, ``globals()['X'] = ...``, and assignment under a
    ``global`` declaration inside a function. Class bodies count
    (a class-level alias is visible to decorators in the class);
    ordinary function locals do not. ``value`` is None for
    del/augassign/for targets (never a sanctioned definition).
    """
    events: list[tuple[str, ast.expr | None, bool]] = []

    def target_names(target: ast.expr) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            names: list[str] = []
            for element in target.elts:
                names.extend(target_names(element))
            return names
        if isinstance(target, ast.Starred):
            return target_names(target.value)
        if isinstance(target, ast.Subscript):
            # globals()['FUZZ'] = ... / vars()['FUZZ'] = ...
            base = target.value
            if (
                isinstance(base, ast.Call)
                and isinstance(base.func, ast.Name)
                and base.func.id in ("globals", "vars")
                and not base.args
            ):
                name = _const_str(target.slice)
                return [name] if name is not None else []
        return []

    def visit_body(body: list[ast.stmt]) -> None:
        for node in body:
            visit(node)

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                plain = isinstance(target, ast.Name)
                for name in target_names(target):
                    events.append((name, node.value if plain else None, plain))
            visit(node.value)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                plain = isinstance(node.target, ast.Name)
                for name in target_names(node.target):
                    events.append((name, node.value if plain else None, plain))
                visit(node.value)
        elif isinstance(node, ast.AugAssign):
            for name in target_names(node.target):
                events.append((name, None, False))
            visit(node.value)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                for name in target_names(target):
                    events.append((name, None, False))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for name in target_names(node.target):
                events.append((name, None, False))
            visit_body(node.body)
            visit_body(node.orelse)
        elif isinstance(node, ast.NamedExpr):
            for name in target_names(node.target):
                events.append((name, None, False))
            visit(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Only a `global`-declared tracked name can rebind the
            # module binding from inside a function.
            declared = {
                name
                for child in ast.walk(node)
                if isinstance(child, ast.Global)
                for name in child.names
            }
            if declared:
                for child in ast.walk(node):
                    if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                        targets = (
                            list(child.targets) if isinstance(child, ast.Assign) else [child.target]
                        )
                        for target in targets:
                            for name in target_names(target):
                                if name in declared:
                                    events.append((name, None, False))
                    elif isinstance(child, ast.Delete):
                        for target in child.targets:
                            for name in target_names(target):
                                if name in declared:
                                    events.append((name, None, False))
        elif isinstance(node, ast.ClassDef):
            visit_body(node.body)
        else:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.stmt, ast.expr)):
                    visit(child)
                elif isinstance(child, ast.excepthandler):
                    visit_body(child.body)
                elif isinstance(child, ast.withitem):
                    if child.optional_vars is not None:
                        for name in target_names(child.optional_vars):
                            events.append((name, None, False))
                    visit(child.context_expr)

    visit_body(tree.body)
    return events


def _dynamic_code_mentions(tree: ast.Module) -> list[str]:
    """Tracked names an exec/eval string could (re)bind (BH20-22).

    Dynamic code is unanalysable by construction; a string naming a
    tracked binding fails closed. The suite carries no exec/eval
    calls at all, so this cannot false-refuse current code.
    """
    mentions: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("exec", "eval")
            and node.args
        ):
            text = _const_str(node.args[0])
            if text is None:
                mentions.append(f"{node.func.id}: dynamic code with a non-constant string")
            else:
                for name in sorted(_TRACKED):
                    if name in text:
                        mentions.append(f"{name}: {node.func.id} may rebind it")
    return mentions


def _sanctioned_fuzz_definitions(
    sources: dict[str, str],
) -> frozenset[tuple[str, str]]:
    """(module file, name) pairs whose FUZZ definition is sanctioned.

    Sanctioned means exactly one module-scope binding event for the
    name (BH20-22: conditional/tuple/augassign/del/globals/exec
    rebinds all poison), of the form ``FUZZ = property_settings(...)``
    (annotated assignment included) with the resolved conventions
    binding, and no shadow definition of the name. The substring
    prefilter is sound: a sanctioned definition's source
    necessarily contains the name it defines.
    """
    sanctioned: set[tuple[str, str]] = set()
    for filename, source in sources.items():
        if "FUZZ" not in source:
            continue
        tree = ast.parse(source)
        bindings = _module_bindings(tree)
        shadowed = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in ("FUZZ", "FILE_FUZZ")
        }
        dynamic = _dynamic_code_mentions(tree)
        events = _binding_events(tree)
        for name in ("FUZZ", "FILE_FUZZ"):
            mine = [event for event in events if event[0] == name]
            if (
                name not in shadowed
                and not any(mention.startswith(f"{name}:") for mention in dynamic)
                and len(mine) == 1
                and mine[0][2]
                and isinstance(mine[0][1], ast.Call)
                and _resolve(mine[0][1].func, bindings) == "conventions.property_settings"
            ):
                sanctioned.add((filename, name))
    return frozenset(sanctioned)


def _hypothesis_census(
    tree: ast.Module,
    sanctioned_fuzz: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[list[str], int]:
    """(violations, resolved @given count) for one parsed module."""
    bindings = _module_bindings(tree)
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in _SHADOW_DEFS
        ):
            violations.append(f"{node.name}: shadow definition")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and (
            node.name in ("given", "settings")
        ):
            violations.append(f"{node.name}: shadow definition")
    violations.extend(_dynamic_code_mentions(tree))
    # Binding propagation (BH20-14/22): alias assignments carry the
    # tracked origin to the new name; any other (re)binding of a
    # tracked name poisons it. Iterated so alias-of-alias resolves
    # regardless of statement order.
    events = _binding_events(tree)
    fuzz_events = {
        name: [event for event in events if event[0] == name] for name in ("FUZZ", "FILE_FUZZ")
    }
    for _ in range(len(events) + 1):
        changed = False
        for name, value, plain in events:
            if name in ("FUZZ", "FILE_FUZZ"):
                continue
            if name in _TRACKED:
                continue
            if value is None or not plain:
                continue
            origin = _resolve(value, bindings)
            if origin is None and isinstance(value, ast.Call):
                origin = _resolve(value.func, bindings)
                if origin == "conventions.property_settings":
                    origin = "sanctioned.fuzz"
                elif origin not in ("hypothesis.settings", "sanctioned.fuzz"):
                    origin = None
            if origin is not None and bindings.get(name) != origin:
                bindings[name] = origin
                changed = True
        if not changed:
            break
    for name, _value, _plain in events:
        if name in ("FUZZ", "FILE_FUZZ"):
            continue
        if name in _TRACKED:
            violations.append(f"{name}: rebound at module level")
            bindings.pop(name, None)
    for name, mine in fuzz_events.items():
        sanctioned = (
            len(mine) == 1
            and mine[0][2]
            and isinstance(mine[0][1], ast.Call)
            and _resolve(mine[0][1].func, bindings) == "conventions.property_settings"
        )
        if sanctioned:
            bindings[name] = "sanctioned.fuzz"
        elif mine:
            violations.append(f"{name}: redefined not via property_settings")
            bindings.pop(name, None)
    # A conventions name called through any other binding is a shadow
    # use, decorator or not (e.g. ``from elsewhere import
    # nonempty_glob``). Resolved conventions calls are sanctioned.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        origin = _resolve(node.func, bindings)
        if origin is not None and origin.startswith("unbound:"):
            name = origin.removeprefix("unbound:")
            if name in _CONVENTIONS:
                violations.append(f"{name}: called through an unresolved binding")
    given = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        origins = [_resolve(decorator, bindings) for decorator in node.decorator_list]
        if "hypothesis.settings" in origins or "unbound:settings" in origins:
            violations.append(f"{node.name}: bare @settings decorator")
        if "hypothesis.given" not in origins and "unbound:given" not in origins:
            continue
        given += 1
        profiled = "conventions.property_settings" in origins or "sanctioned.fuzz" in origins
        if not profiled:
            for origin in origins:
                if origin is not None and origin.startswith("imported_fuzz:"):
                    home, _, name = origin.removeprefix("imported_fuzz:").rpartition(".")
                    if (f"{home}.py", name) in sanctioned_fuzz:
                        profiled = True
        if not profiled:
            violations.append(f"{node.name}: @given without the shared profile")
    # Applied form (BH20-14): ``test_a = given(...)(lambda ...)`` in
    # a class body or at module level creates a property test with
    # no decorator list to census; count and judge it the same way.
    for node in ast.walk(tree):
        value: ast.expr | None = None
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
            value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Call)):
            continue
        if _resolve(value.func, bindings) not in ("hypothesis.given", "unbound:given"):
            continue
        given += 1
        inner = value.args[0] if value.args else None
        profiled = inner is not None and _resolve(inner, bindings) in (
            "conventions.property_settings",
            "sanctioned.fuzz",
        )
        if not profiled:
            violations.append(f"line {node.lineno}: applied given(...) without the shared profile")
    return violations, given


def _hypothesis_violations(
    source: str,
    sanctioned_fuzz: frozenset[tuple[str, str]] = frozenset(),
) -> list[str]:
    """Return convention violations in one module's source."""
    return _hypothesis_census(ast.parse(source), sanctioned_fuzz)[0]


def _direct_collections(source: str) -> list[tuple[str, str, str | None]]:
    """(kind, enclosing qualname, pattern) per direct collection call.

    Kinds: ``glob``/``rglob``/``iterdir`` (pathlib attribute form),
    ``os.listdir``/``os.scandir``/``os.walk``, and
    ``glob.glob``/``glob.iglob`` (the stdlib glob module, resolved by
    import binding so a pathlib ``.glob`` is never confused with it,
    and ``ast.walk`` is never an ``os.walk``). Bare names imported
    from ``os``/``glob`` count under their module kind. BH20-14:
    bound-method aliases (``g = ROOT.glob``), ``getattr`` selection,
    subscript/``vars``/``__dict__`` selection, module aliases
    (``o = os``), ``importlib.import_module('os')`` and star imports
    resolve to the same kinds.
    """
    tree = ast.parse(source)
    module_aliases: dict[str, str] = {}  # local name -> "os" | "glob"
    function_kinds: dict[str, str] = {}  # local name -> kind
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("os", "glob"):
                    module_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in ("os", "glob"):
            names = ("listdir", "scandir", "walk") if node.module == "os" else ("glob", "iglob")
            for alias in node.names:
                if alias.name == "*":
                    for name in names:
                        function_kinds[name] = f"{node.module}.{name}"
                elif alias.name in names:
                    function_kinds[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def module_of(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return module_aliases.get(node.id)
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if (isinstance(func, ast.Name) and func.id == "import_module") or (
                isinstance(func, ast.Attribute) and func.attr == "import_module"
            ):
                name = _const_str(node.args[0])
                return name if name in ("os", "glob") else None
        return None

    def kind_of(node: ast.expr) -> str | None:
        """Collection kind of a callable expression, or None."""
        if isinstance(node, ast.Name):
            return function_kinds.get(node.id)
        if isinstance(node, ast.Attribute):
            module = module_of(node.value)
            if module == "glob" and node.attr in ("glob", "iglob"):
                return f"glob.{node.attr}"
            if (
                module == "os" or (isinstance(node.value, ast.Name) and node.value.id == "os")
            ) and (node.attr in ("listdir", "scandir", "walk")):
                return f"os.{node.attr}"
            if node.attr in ("glob", "rglob", "iterdir"):
                return node.attr
            return None
        if isinstance(node, ast.Call):
            # getattr(obj, 'glob') / getattr(os, 'listdir')
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
            ):
                name = _const_str(node.args[1])
                if name is None:
                    return None
                module = module_of(node.args[0])
                if module in ("os", "glob"):
                    return kind_of(ast.Attribute(value=node.args[0], attr=name, ctx=ast.Load()))
                return name if name in ("glob", "rglob", "iterdir") else None
            return None
        if isinstance(node, ast.Subscript):
            name = _const_str(node.slice)
            base = node.value
            module_node: ast.expr | None = None
            if (
                isinstance(base, ast.Call)
                and isinstance(base.func, ast.Name)
                and base.func.id == "vars"
                and base.args
            ):
                module_node = base.args[0]
            elif isinstance(base, ast.Attribute) and base.attr == "__dict__":
                module_node = base.value
            if module_node is not None and name is not None:
                module = module_of(module_node)
                if module in ("os", "glob"):
                    return kind_of(ast.Attribute(value=module_node, attr=name, ctx=ast.Load()))
                return name if name in ("glob", "rglob", "iterdir") else None
            if isinstance(base, (ast.List, ast.Tuple)) and isinstance(node.slice, ast.Constant):
                index = node.slice.value
                if isinstance(index, int) and -len(base.elts) <= index < len(base.elts):
                    return kind_of(base.elts[index])
            if isinstance(base, ast.Dict) and name is not None:
                for key, value in zip(base.keys, base.values, strict=True):
                    if key is not None and _const_str(key) == name:
                        return kind_of(value)
            return None
        return None

    # Alias propagation: o = os, g = ROOT.glob, h = import_module('os').
    assignments: list[tuple[str, ast.expr]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments.append((target.id, node.value))
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assignments.append((node.target.id, node.value))
    for _ in range(len(assignments) + 1):
        changed = False
        for name, value in assignments:
            module = module_of(value)
            if module is not None and module_aliases.get(name) != module:
                module_aliases[name] = module
                changed = True
            kind = kind_of(value)
            if kind is not None and function_kinds.get(name) != kind:
                function_kinds[name] = kind
                changed = True
        if not changed:
            break
    found: list[tuple[str, str, str | None]] = []

    def pattern_of(node: ast.Call) -> str | None:
        first = node.args[0] if node.args else None
        return (
            first.value
            if isinstance(first, ast.Constant) and isinstance(first.value, str)
            else None
        )

    def visit(node: ast.AST, qualname: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            child_qualname = qualname
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                child_qualname = [*qualname, child.name]
            if isinstance(child, ast.Call):
                kind = kind_of(child.func)
                if kind is not None:
                    pattern = (
                        pattern_of(child)
                        if kind in ("glob", "rglob", "glob.glob", "glob.iglob")
                        else None
                    )
                    found.append((kind, ".".join(child_qualname) or "<module>", pattern))
            visit(child, child_qualname)

    visit(tree, [])
    return found


class HypothesisProfileTests(unittest.TestCase):
    """The shared profile is derandomized and deadline-free."""

    def test_profile_is_derandomized_and_deadline_free(self) -> None:
        profile = property_settings(max_examples=7, suppress_health_check=[HealthCheck.too_slow])
        self.assertTrue(profile.derandomize)
        self.assertIsNone(profile.deadline)
        self.assertEqual(profile.max_examples, 7)
        self.assertEqual(profile.suppress_health_check, (HealthCheck.too_slow,))

    def test_every_given_uses_the_shared_profile(self) -> None:
        sources = {
            path.name: path.read_text(encoding="utf-8")
            for path in nonempty_glob(TESTS_DIR, "test_*.py")
        }
        sanctioned = _sanctioned_fuzz_definitions(sources)
        given = 0
        violations = []
        for filename, source in sorted(sources.items()):
            module_violations, module_given = _hypothesis_census(ast.parse(source), sanctioned)
            given += module_given
            violations.extend(f"{filename}: {v}" for v in module_violations)
        self.assertEqual(violations, [])
        # Denominator stated: the census must actually cover the suite.
        self.assertEqual(given, 89)

    def test_census_detects_bare_settings_plant(self) -> None:
        plant = (
            "from hypothesis import given, settings\n"
            "@given(x=st.integers())\n"
            "@settings(max_examples=5)\n"
            "def test_plant(x):\n    pass\n"
            "@given(x=st.integers())\n"
            "def test_unprofiled(x):\n    pass\n"
        )
        self.assertEqual(
            _hypothesis_violations(plant),
            [
                "test_plant: bare @settings decorator",
                "test_plant: @given without the shared profile",
                "test_unprofiled: @given without the shared profile",
            ],
        )

    def test_census_is_binding_aware(self) -> None:
        # BH19-15 plants: every spelling evasion is flagged, every
        # resolved control is clean.
        plants = {
            "FUZZ redefined": (
                "from hypothesis import given, settings\n"
                "from tests._test_conventions import property_settings\n"
                "FUZZ = settings(derandomize=False)\n"
                "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
            ),
            "property_settings shadow": (
                "from hypothesis import given\n"
                "def property_settings(**k): pass\n"
                "@given(x=1)\n@property_settings()\ndef test_a(x): pass\n"
            ),
            "attribute given unprofiled": (
                "import hypothesis\n@hypothesis.given(x=1)\ndef test_a(x): pass\n"
            ),
            "attribute settings": (
                "import hypothesis\n"
                "from tests._test_conventions import property_settings\n"
                "@hypothesis.given(x=1)\n@hypothesis.settings(max_examples=5)\n"
                "@property_settings(max_examples=5)\ndef test_a(x): pass\n"
            ),
            "nonempty_glob shadow": "def nonempty_glob(r, *p): return []\n",
            "nonempty_glob foreign import": (
                "from elsewhere import nonempty_glob\nnonempty_glob(ROOT, '*.py')\n"
            ),
            "given rebound": "given = lambda **k: (lambda f: f)\n",
            "imported FUZZ unsanctioned home": (
                "from hypothesis import given\n"
                "from tests.test_nowhere import FUZZ\n"
                "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
            ),
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                self.assertNotEqual(_hypothesis_violations(plant), [], label)
        controls = {
            "attribute given profiled": (
                "import hypothesis\n"
                "from tests._test_conventions import property_settings\n"
                "@hypothesis.given(x=1)\n@property_settings(max_examples=5)\n"
                "def test_a(x): pass\n"
            ),
            "alias given and profile": (
                "from hypothesis import given as g\n"
                "from tests._test_conventions import property_settings as ps\n"
                "@g(x=1)\n@ps(max_examples=5)\ndef test_a(x): pass\n"
            ),
            "module attribute profile": (
                "from hypothesis import given\n"
                "import tests._test_conventions as conv\n"
                "@given(x=1)\n@conv.property_settings(max_examples=5)\n"
                "def test_a(x): pass\n"
            ),
            "sanctioned FUZZ": (
                "from hypothesis import given\n"
                "from tests._test_conventions import property_settings\n"
                "FUZZ = property_settings(max_examples=5)\n"
                "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
            ),
            "local settings variable": (
                "def helper():\n    settings = {}\n    given = settings\n    return given\n"
            ),
        }
        for label, plant in controls.items():
            with self.subTest(control=label):
                self.assertEqual(_hypothesis_violations(plant), [], label)
        # Cross-module registry: imported FUZZ counts only when its
        # home definition is sanctioned, and a rebound home poisons it.
        home = (
            "from tests._test_conventions import property_settings\n"
            "FUZZ = property_settings(max_examples=5)\n"
        )
        user = (
            "from hypothesis import given\n"
            "from tests.test_home import FUZZ\n"
            "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
        )
        registry = _sanctioned_fuzz_definitions({"test_home.py": home})
        self.assertEqual(registry, frozenset({("test_home.py", "FUZZ")}))
        self.assertEqual(_hypothesis_violations(user, registry), [])
        poisoned = _sanctioned_fuzz_definitions(
            {"test_home.py": home + "FUZZ = property_settings(max_examples=1)\n"}
        )
        self.assertEqual(poisoned, frozenset())
        self.assertNotEqual(_hypothesis_violations(user, poisoned), [])

    def test_census_resolves_indirection_plants(self) -> None:
        # BH20-14: every one-hop indirection of given/settings is
        # seen (17/30 evaded before); profiled controls stay clean.
        plants = {
            "alias given": "from hypothesis import given\ng = given\n@g(x=1)\ndef t(x): pass\n",
            "alias of alias": (
                "from hypothesis import given\ng = given\nh = g\n@h(x=1)\ndef t(x): pass\n"
            ),
            "getattr given": (
                "import hypothesis\ng = getattr(hypothesis, 'given')\n@g(x=1)\ndef t(x): pass\n"
            ),
            "getattr concat": (
                "import hypothesis\ng = getattr(hypothesis, 'giv' + 'en')\n"
                "@g(x=1)\ndef t(x): pass\n"
            ),
            "importlib given": (
                "import importlib\nh = importlib.import_module('hypothesis')\n"
                "@h.given(x=1)\ndef t(x): pass\n"
            ),
            "star given": "from hypothesis import *\n@given(x=1)\ndef t(x): pass\n",
            "foreign given": "from elsewhere import given\n@given(x=1)\ndef t(x): pass\n",
            "subscript given": ("from hypothesis import given\n@[given][0](x=1)\ndef t(x): pass\n"),
            "dict given": (
                "from hypothesis import given\n@{'g': given}['g'](x=1)\ndef t(x): pass\n"
            ),
            "partial given": (
                "from hypothesis import given\nfrom functools import partial\n"
                "@partial(given, x=1)\ndef t(x): pass\n"
            ),
            "given call attr": (
                "from hypothesis import given\n@given.__call__(x=1)\ndef t(x): pass\n"
            ),
            "vars given": ("import hypothesis\n@vars(hypothesis)['given'](x=1)\ndef t(x): pass\n"),
            "class assign given": (
                "from hypothesis import given\nclass T:\n"
                "    test_a = given(x=1)(lambda self, x: None)\n"
            ),
            "alias settings": (
                "from hypothesis import given, settings\n"
                "from tests._test_conventions import property_settings\n"
                "S = settings(max_examples=5)\n"
                "@given(x=1)\n@S\n@property_settings(5)\ndef t(x): pass\n"
            ),
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                violations, given = _hypothesis_census(ast.parse(plant))
                self.assertNotEqual(violations, [], label)
                self.assertEqual(given, 1, label)
        controls = {
            "alias given profiled": (
                "from hypothesis import given\n"
                "from tests._test_conventions import property_settings\n"
                "g = given\n@g(x=1)\n@property_settings(5)\ndef t(x): pass\n"
            ),
            "star given profiled": (
                "from hypothesis import *\n"
                "from tests._test_conventions import property_settings\n"
                "@given(x=1)\n@property_settings(5)\ndef t(x): pass\n"
            ),
            "annotated FUZZ": (
                "from hypothesis import given\n"
                "from tests._test_conventions import property_settings\n"
                "FUZZ: object = property_settings(5)\n"
                "@given(x=1)\n@FUZZ\ndef t(x): pass\n"
            ),
            "applied given profiled": (
                "from hypothesis import given\n"
                "from tests._test_conventions import property_settings\n"
                "class T:\n"
                "    test_a = given(x=1)(property_settings(5)(lambda self, x: None))\n"
            ),
        }
        for label, plant in controls.items():
            with self.subTest(control=label):
                self.assertEqual(_hypothesis_violations(plant), [], label)

    def test_fuzz_rebind_after_sanctioned_definition_poisons(self) -> None:
        # BH20-22: any rebind form after the sanctioned definition
        # voids the profile, in-module and in the cross-module
        # registry (5/6 home-poisoning plants were sanctioned).
        home = (
            "from hypothesis import settings\n"
            "from tests._test_conventions import property_settings\n"
            "FUZZ = property_settings(5)\n"
        )
        rebinds = {
            "conditional": "if True:\n    FUZZ = settings(derandomize=False)\n",
            "globals": "globals()['FUZZ'] = settings(derandomize=False)\n",
            "exec": "exec('FUZZ = settings(derandomize=False)')\n",
            "augassign": "FUZZ += settings(derandomize=False)\n",
            "tuple": "FUZZ, _x = settings(derandomize=False), 1\n",
            "del then import": "del FUZZ\nfrom hypothesis import settings as FUZZ\n",
            "for": "for FUZZ in [settings(derandomize=False)]:\n    pass\n",
            "walrus": "(FUZZ := settings(derandomize=False))\n",
            "global in function": (
                "def _poison():\n    global FUZZ\n    FUZZ = settings(derandomize=False)\n"
            ),
        }
        user = (
            "from hypothesis import given\n"
            "from tests.test_home import FUZZ\n"
            "@given(x=1)\n@FUZZ\ndef t(x): pass\n"
        )
        for label, rebind in rebinds.items():
            with self.subTest(rebind=label):
                poisoned_home = home + rebind
                registry = _sanctioned_fuzz_definitions({"test_home.py": poisoned_home})
                self.assertEqual(registry, frozenset(), label)
                self.assertNotEqual(_hypothesis_violations(user, registry), [], label)
                in_module = (
                    poisoned_home
                    + "from hypothesis import given\n@given(x=1)\n@FUZZ\ndef t(x): pass\n"
                )
                self.assertNotEqual(_hypothesis_violations(in_module), [], label)
        # Green control: the unrebound home stays sanctioned.
        registry = _sanctioned_fuzz_definitions({"test_home.py": home})
        self.assertEqual(registry, frozenset({("test_home.py", "FUZZ")}))
        self.assertEqual(_hypothesis_violations(user, registry), [])


class GlobConventionTests(unittest.TestCase):
    """Census globs fail loudly on empty; exceptions are enumerated."""

    def test_nonempty_glob_raises_on_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(AssertionError, "matched nothing"):
                nonempty_glob(root, "*.py")
            with self.assertRaisesRegex(AssertionError, "matched nothing"):
                nonempty_rglob(root, "*.py")

    def test_nonempty_glob_unions_patterns_sorted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.yml").write_text("", encoding="utf-8")
            (root / "a.yaml").write_text("", encoding="utf-8")
            self.assertEqual(
                [path.name for path in nonempty_glob(root, "*.yml", "*.yaml")],
                ["a.yaml", "b.yml"],
            )

    def test_direct_collections_are_only_the_enumerated_exceptions(self) -> None:
        found = {}
        for path in nonempty_glob(TESTS_DIR, "test_*.py"):
            for kind, qualname, pattern in _direct_collections(path.read_text(encoding="utf-8")):
                key = (path.name, kind, qualname, pattern)
                found[key] = found.get(key, 0) + 1
        self.assertEqual(set(found), set(_DIRECT_COLLECTION_EXCEPTIONS))
        # Denominator stated: 7 glob/rglob + 16 iterdir + 2 listdir.
        self.assertEqual(sum(found.values()), 25)

    def test_census_detects_direct_collection_plants(self) -> None:
        plants = {
            "for path in ROOT.glob('*.yml'):\n    assert path\n": [("glob", "<module>", "*.yml")],
            "import os\nos.listdir(ROOT)\n": [("os.listdir", "<module>", None)],
            "import os as o\no.scandir(ROOT)\n": [("os.scandir", "<module>", None)],
            "import os\nlist(os.walk(ROOT))\n": [("os.walk", "<module>", None)],
            "import glob\nglob.glob('*.py')\n": [("glob.glob", "<module>", "*.py")],
            "from glob import iglob\nlist(iglob('*.py'))\n": [("glob.iglob", "<module>", "*.py")],
            "from os import listdir\nlistdir(ROOT)\n": [("os.listdir", "<module>", None)],
            "class T:\n    def test_a(self):\n        list(ROOT.iterdir())\n": [
                ("iterdir", "T.test_a", None)
            ],
        }
        for plant, expected in plants.items():
            with self.subTest(plant=plant.splitlines()[-1]):
                self.assertEqual(_direct_collections(plant), expected)
        # Controls: the sanctioned helpers and ast.walk are not
        # direct collections.
        control = (
            "import ast\n"
            "from tests._test_conventions import nonempty_glob as ng\n"
            "ng(ROOT, '*.py')\n"
            "list(ast.walk(tree))\n"
        )
        self.assertEqual(_direct_collections(control), [])

    def test_census_resolves_collection_indirection_plants(self) -> None:
        # BH20-14: bound-method/getattr/module-alias/star/subscript
        # forms of a direct collection resolve to their kind
        # (9/11 evaded before).
        plants = {
            "bound alias": "g = ROOT.glob\ng('*.py')\n",
            "getattr glob": "getattr(ROOT, 'glob')('*.py')\n",
            "getattr concat": "getattr(ROOT, 'glo' + 'b')('*.py')\n",
            "module alias": "import os\no = os\no.listdir(ROOT)\n",
            "importlib os": (
                "import importlib\no = importlib.import_module('os')\no.listdir(ROOT)\n"
            ),
            "star os": "from os import *\nlistdir(ROOT)\n",
            "subscript": "import os\n[os.listdir][0](ROOT)\n",
            "vars os": "import os\nvars(os)['listdir'](ROOT)\n",
            "dict os": "import os\nos.__dict__['listdir'](ROOT)\n",
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                self.assertNotEqual(_direct_collections(plant), [], label)
        self.assertEqual(_direct_collections("g = ROOT.glob\n"), [])


if __name__ == "__main__":
    unittest.main()
