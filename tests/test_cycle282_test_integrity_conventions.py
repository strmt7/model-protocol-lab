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
        "_mutation_gate.py",
        "glob",
        "run_mutation_gate",
        None,
    ): "mutant file enumeration; gate asserts nonempty",
    (
        "_test_conventions.py",
        "glob",
        "nonempty_glob",
        None,
    ): "sanctioned helper implementation; raises on empty",
    (
        "_test_conventions.py",
        "rglob",
        "nonempty_rglob",
        None,
    ): "sanctioned helper implementation; raises on empty",
    (
        "test_wave21_wiring_pins.py",
        "rglob",
        "_config_content",
        "*",
    ): "config census; golden snapshot pins the denominator",
    (
        "test_wave21_wiring_pins.py",
        "iterdir",
        "_config_content",
        None,
    ): "config census; golden snapshot pins the denominator",
    (
        "test_wave21_wiring_pins.py",
        "iterdir",
        "_entry_census",
        None,
    ): "entry census; golden snapshot pins the denominator",
    (
        "test_wave21_wiring_pins.py",
        "rglob",
        "layer_a_raw_violations",
        "*",
    ): "shadow census; raw layer plants pin the denominator (BH23-2)",
    (
        "test_wave21_wiring_pins.py",
        "os.walk",
        "_walk_entries",
        None,
    ): "shadow census walk; raw layer plants pin the denominator (BH24-13)",
    (
        "test_wave21_wiring_pins.py",
        "glob",
        "layer_a_raw_violations",
        "lib/python*/site-packages",
    ): "venv interior census; legitimately empty without a venv (BH25-13)",
    (
        "test_wave21_wiring_pins.py",
        "glob",
        "layer_a_raw_violations",
        "Lib/site-packages",
    ): "venv interior census; legitimately empty without a venv (BH25-13)",
    (
        "test_wave21_wiring_pins.py",
        "iterdir",
        "layer_a_raw_violations",
        None,
    ): "shadow census; raw layer plants pin the denominator (BH24-27)",
    (
        "test_wave21_wiring_pins.py",
        "iterdir",
        "_load_docs",
        None,
    ): "workflow census; exact name set pins the denominator (BH23-10)",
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


_PROFILE_FLOOR = 5
# BH22-13 identity model: the dynamic builtins are tracked origins,
# not spellings. Any binding form that carries one (alias, container,
# class attribute, getattr/attrgetter selection, builtins module)
# resolves to the same origin; a selection that cannot be resolved
# on a tracked base fails closed (see _resolve).
_BUILTINS = frozenset(
    {"exec", "eval", "getattr", "setattr", "compile", "vars", "globals", "__import__"}
)
_OPERATOR = frozenset({"attrgetter", "methodcaller", "itemgetter"})
_ALLOWED_HELPERS = frozenset(
    {"_test_conventions", "_blocked_collect", "_collect_cache", "_mutation_gate"}
)
_PROFILE_REGISTRY = frozenset({"register_profile", "load_profile"})
_TRACKED_ORIGINS = frozenset(
    {
        "hypothesis.given",
        "hypothesis.settings",
        "conventions.property_settings",
        "conventions.nonempty_glob",
        "conventions.nonempty_rglob",
        "sanctioned.fuzz",
        "applied:hypothesis.given",
        "applied:unbound:given",
    }
)


def _const_str(node: ast.expr, env: dict[str, str] | None = None) -> str | None:
    """Constant-fold a string expression.

    BH21-11: folding is complete for pure string constructions over
    constants (concat, join, format/format_map, % , slicing,
    removeprefix/removesuffix/replace/case, chr-join) and names bound
    once to a constant string (``env``). Anything else is None and
    the caller fails closed where the value could name a tracked
    member.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and env is not None:
        return env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _const_str(node.left, env), _const_str(node.right, env)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        template = _const_str(node.left, env)
        if template is None:
            return None
        if isinstance(node.right, ast.Tuple):
            args = [_const_str(element, env) for element in node.right.elts]
            if any(arg is None for arg in args):
                return None
            try:
                return template % tuple(args)
            except (TypeError, ValueError):
                return None
        if isinstance(node.right, ast.Dict):
            mapping = {}
            for key, value in zip(node.right.keys, node.right.values, strict=True):
                name = _const_str(key, env) if key is not None else None
                text = _const_str(value, env)
                if name is None or text is None:
                    return None
                mapping[name] = text
            try:
                return template % mapping
            except (TypeError, ValueError, KeyError):
                return None
        single = _const_str(node.right, env)
        if single is None:
            return None
        try:
            return template % single
        except (TypeError, ValueError):
            return None
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            part = _const_str(value.value if isinstance(value, ast.FormattedValue) else value, env)
            if part is None:
                return None
            parts.append(part)
        return "".join(parts)
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        text = _const_str(node.value, env)
        bounds = []
        for bound in (node.slice.lower, node.slice.upper, node.slice.step):
            if bound is None:
                bounds.append(None)
            elif isinstance(bound, ast.Constant) and isinstance(bound.value, int):
                bounds.append(bound.value)
            elif (
                isinstance(bound, ast.UnaryOp)
                and isinstance(bound.op, ast.USub)
                and isinstance(bound.operand, ast.Constant)
                and isinstance(bound.operand.value, int)
            ):
                bounds.append(-bound.operand.value)
            else:
                return None
        if text is None:
            return None
        return text[slice(*bounds)]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        method = node.func.attr
        base = _const_str(node.func.value, env)
        if method == "join" and node.args:
            if isinstance(node.args[0], (ast.List, ast.Tuple)):
                parts = [_const_str(element, env) for element in node.args[0].elts]
                if base is not None and all(part is not None for part in parts):
                    return base.join(part for part in parts if part is not None)
            # ''.join(map(chr, [100, ...]))
            arg = node.args[0]
            if (
                base is not None
                and isinstance(arg, ast.Call)
                and isinstance(arg.func, ast.Name)
                and arg.func.id == "map"
                and len(arg.args) == 2
                and isinstance(arg.args[0], ast.Name)
                and arg.args[0].id == "chr"
                and isinstance(arg.args[1], (ast.List, ast.Tuple))
            ):
                chars = []
                for element in arg.args[1].elts:
                    if not (
                        isinstance(element, ast.Constant)
                        and isinstance(element.value, int)
                        and not isinstance(element.value, bool)
                    ):
                        return None
                    try:
                        chars.append(chr(element.value))
                    except (ValueError, OverflowError):
                        return None
                return base.join(chars)
            return None
        if base is None:
            return None
        args = [_const_str(argument, env) for argument in node.args]
        if method == "format" and all(arg is not None for arg in args):
            kwargs = {}
            for keyword in node.keywords:
                text = _const_str(keyword.value, env)
                if keyword.arg is None or text is None:
                    return None
                kwargs[keyword.arg] = text
            try:
                return base.format(*args, **kwargs)
            except (IndexError, KeyError, ValueError):
                return None
        if method == "format_map" and len(node.args) == 1 and isinstance(node.args[0], ast.Dict):
            mapping = {}
            for key, value in zip(node.args[0].keys, node.args[0].values, strict=True):
                name = _const_str(key, env) if key is not None else None
                text = _const_str(value, env)
                if name is None or text is None:
                    return None
                mapping[name] = text
            try:
                return base.format_map(mapping)
            except (KeyError, ValueError):
                return None
        if method in ("removeprefix", "removesuffix") and len(args) == 1 and args[0] is not None:
            return getattr(base, method)(args[0])
        if method == "replace" and len(args) in (2, 3) and all(a is not None for a in args):
            return base.replace(*[a for a in args if a is not None])
        if method in ("upper", "lower", "title", "strip", "lstrip", "rstrip") and not args:
            return getattr(base, method)()
    return None


def _const_int(node: ast.expr, env: dict[str, int] | None = None) -> int | None:
    """Constant-fold an int expression (bool excluded)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return None if isinstance(node.value, bool) else node.value
    if isinstance(node, ast.Name) and env is not None:
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _const_int(node.operand, env)
        if value is None:
            return None
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        left, right = _const_int(node.left, env), _const_int(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        return left * right
    return None


def _module_bindings(tree: ast.Module) -> dict[str, str]:
    """Map each imported name to its resolved origin (BH20-14).

    Origins: ``hypothesis.given``/``hypothesis.settings``,
    ``hypothesis.register_profile``/``load_profile`` (BH21-12: the
    profile registry is tracked so any reference can be refused),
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
                if module in ("hypothesis", "hypothesis._settings") and alias.name in (
                    "given",
                    "settings",
                    *_PROFILE_REGISTRY,
                ):
                    bindings[local] = f"hypothesis.{alias.name}"
                elif module in ("tests._test_conventions", "_test_conventions") and (
                    alias.name in _CONVENTIONS
                ):
                    bindings[local] = f"conventions.{alias.name}"
                elif module == "tests" and alias.name == "_test_conventions":
                    bindings[local] = "module.conventions"
                elif module == "importlib" and alias.name == "import_module":
                    bindings[local] = "importlib.import_module"
                elif module == "builtins" and alias.name in _BUILTINS:
                    bindings[local] = f"builtin.{alias.name}"
                elif module == "operator" and alias.name in _OPERATOR:
                    bindings[local] = f"operator.{alias.name}"
                elif module == "types" and alias.name == "FunctionType":
                    bindings[local] = "types.FunctionType"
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
                elif alias.name in ("builtins", "operator", "types"):
                    bindings[alias.asname or alias.name] = f"module.{alias.name}"
                elif alias.name in ("tests._test_conventions", "_test_conventions"):
                    bindings[alias.asname or alias.name.split(".")[0]] = (
                        "module.conventions" if alias.asname else "module.tests"
                    )
                elif alias.name == "tests":
                    bindings[alias.asname or "tests"] = "module.tests"
    return bindings


def _import_events(tree: ast.Module) -> list[tuple[str, str]]:
    """(local name, origin) per import binding, duplicates kept.

    BH21-11: imports are binding events in the same single-origin
    accounting as assignments — ``ps = property_settings`` followed
    by ``from hypothesis import settings as ps`` (or the reverse)
    is a mixed-origin name, never silently the last import walked.
    """
    events: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "*":
                    if module == "hypothesis":
                        events.append(("given", "hypothesis.given"))
                        events.append(("settings", "hypothesis.settings"))
                    elif module in ("tests._test_conventions", "_test_conventions"):
                        events.extend((name, f"conventions.{name}") for name in _CONVENTIONS)
                    continue
                if module in ("hypothesis", "hypothesis._settings") and alias.name in (
                    "given",
                    "settings",
                    *_PROFILE_REGISTRY,
                ):
                    events.append((local, f"hypothesis.{alias.name}"))
                elif module in ("tests._test_conventions", "_test_conventions") and (
                    alias.name in _CONVENTIONS
                ):
                    events.append((local, f"conventions.{alias.name}"))
                elif module == "tests" and alias.name == "_test_conventions":
                    events.append((local, "module.conventions"))
                elif module == "importlib" and alias.name == "import_module":
                    events.append((local, "importlib.import_module"))
                elif module == "builtins" and alias.name in _BUILTINS:
                    events.append((local, f"builtin.{alias.name}"))
                elif module == "operator" and alias.name in _OPERATOR:
                    events.append((local, f"operator.{alias.name}"))
                elif module == "types" and alias.name == "FunctionType":
                    events.append((local, "types.FunctionType"))
                elif module == "functools" and alias.name == "partial":
                    events.append((local, "functools.partial"))
                elif alias.name in ("FUZZ", "FILE_FUZZ"):
                    home = module.rsplit(".", 1)[-1]
                    events.append((local, f"imported_fuzz:{home}.{alias.name}"))
                elif alias.name in _TRACKED or local in _TRACKED:
                    events.append((local, f"unbound:{alias.name}"))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "hypothesis":
                    events.append((alias.asname or "hypothesis", "module.hypothesis"))
                elif alias.name == "importlib":
                    events.append((alias.asname or "importlib", "module.importlib"))
                elif alias.name == "functools":
                    events.append((alias.asname or "functools", "module.functools"))
                elif alias.name in ("builtins", "operator", "types"):
                    events.append((alias.asname or alias.name, f"module.{alias.name}"))
                elif alias.name in ("tests._test_conventions", "_test_conventions"):
                    events.append(
                        (
                            alias.asname or alias.name.split(".")[0],
                            "module.conventions" if alias.asname else "module.tests",
                        )
                    )
                elif alias.name == "tests":
                    events.append((alias.asname or "tests", "module.tests"))
    return events


def _named_module(name: str | None) -> str | None:
    """Module origin for a constant module name, or None."""
    if name in ("hypothesis", "hypothesis._settings"):
        return "module.hypothesis"
    if name in ("builtins", "operator", "types", "importlib", "functools"):
        return f"module.{name}"
    if name in ("tests._test_conventions", "_test_conventions"):
        return "module.conventions"
    if name == "tests":
        return "module.tests"
    if name is None:
        return "module.unknown"
    return None


def _extraction_elements(node: ast.expr) -> list[ast.expr] | None:
    """Elements a container/extraction expression may yield (BH24-6).

    ``[exec]``, ``{'e': exec}.values()``, ``list(reversed([exec]))``,
    ``[e for e in [exec]]`` and conditional branches all carry
    their element expressions; selection through any of them is
    the same identity as the element itself.
    """
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return list(node.elts)
    if isinstance(node, ast.Dict):
        return list(node.values)
    if isinstance(node, (ast.IfExp, ast.BoolOp)):
        branches = [node.body, node.orelse] if isinstance(node, ast.IfExp) else list(node.values)
        elements: list[ast.expr] = []
        for branch in branches:
            found = _extraction_elements(branch)
            elements.extend(found if found is not None else [branch])
        return elements
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        if len(node.generators) == 1 and isinstance(node.generators[0].target, ast.Name):
            target = node.generators[0].target.id
            if isinstance(node.elt, ast.Name) and node.elt.id == target:
                return _extraction_elements(node.generators[0].iter)
        return [node.elt]
    if isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Name)
            and func.id
            in (
                "list",
                "tuple",
                "set",
                "frozenset",
                "sorted",
                "reversed",
                "iter",
            )
            and node.args
        ):
            return _extraction_elements(node.args[0])
        if isinstance(func, ast.Attribute) and func.attr in ("values", "keys", "items"):
            base = func.value
            if isinstance(base, ast.Dict):
                if func.attr == "values":
                    return list(base.values)
                if func.attr == "keys":
                    return [key for key in base.keys if key is not None]
                return list(base.values)
            return _extraction_elements(base)
        if isinstance(func, ast.Name) and func.id in ("next", "min", "max") and node.args:
            return _extraction_elements(node.args[0])
    if isinstance(node, ast.Subscript):
        elements = _extraction_elements(node.value)
        if elements is not None:
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                index = node.slice.value
                if -len(elements) <= index < len(elements):
                    return [elements[index]]
            return elements
    return None


def _module_origin(
    node: ast.expr, bindings: dict[str, str], env: dict[str, str] | None = None
) -> str | None:
    """Origin of a module-valued expression, or None."""
    if isinstance(node, ast.Name):
        origin = bindings.get(node.id)
        if origin is not None and origin.startswith("module."):
            return origin
        # BH23-8: __builtins__ is the builtins module (or its dict
        # in a submodule) unless rebound to a tracked origin above.
        if node.id == "__builtins__" and origin is None:
            return "module.builtins"
        return None
    if isinstance(node, ast.Attribute) and node.attr == "_test_conventions":
        if _module_origin(node.value, bindings, env) == "module.tests":
            return "module.conventions"
        return None
    if isinstance(node, ast.Subscript):
        # sys.modules['hypothesis'] / sys.modules[name]
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "modules":
            return _named_module(_const_str(node.slice, env))
        # BH23-8: globals()['__builtins__'] / vars()['__builtins__']
        if (
            isinstance(base, ast.Call)
            and isinstance(base.func, ast.Name)
            and base.func.id in ("globals", "vars")
            and not base.args
            and _const_str(node.slice, env) == "__builtins__"
        ):
            return "module.builtins"
        # BH24-6: [__builtins__][0] / {'b': __builtins__}['b']
        elements = _extraction_elements(node)
        if elements:
            origins = {_module_origin(element, bindings, env) for element in elements}
            origins.discard(None)
            if len(origins) == 1:
                return origins.pop()
        return None
    if isinstance(node, ast.Call) and node.args:
        func_origin = _resolve(node.func, bindings, env)
        if (
            func_origin == "importlib.import_module"
            or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and _module_origin(node.func.value, bindings, env) == "module.importlib"
            )
            or (isinstance(node.func, ast.Name) and node.func.id == "__import__")
        ):
            return _named_module(_const_str(node.args[0], env))
    if isinstance(node, ast.Call):
        # BH24-6: sys.modules.get('builtins'), globals().get(
        # '__builtins__'), importlib.reload(builtins), and
        # extraction of a module from a container.
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            base = node.func.value
            if isinstance(base, ast.Attribute) and base.attr == "modules":
                return _named_module(_const_str(node.args[0], env))
            if (
                isinstance(base, ast.Call)
                and isinstance(base.func, ast.Name)
                and base.func.id in ("globals", "vars")
                and not base.args
                and _const_str(node.args[0], env) == "__builtins__"
            ):
                return "module.builtins"
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "reload"
            and node.args
            and _module_origin(node.func.value, bindings, env) == "module.importlib"
        ):
            return _module_origin(node.args[0], bindings, env)
        elements = _extraction_elements(node)
        if elements:
            origins = {_module_origin(element, bindings, env) for element in elements}
            origins.discard(None)
            if len(origins) == 1:
                return origins.pop()
    if isinstance(node, (ast.IfExp, ast.BoolOp)):
        elements = _extraction_elements(node) or []
        origins = {_module_origin(element, bindings, env) for element in elements}
        origins.discard(None)
        if len(origins) == 1:
            return origins.pop()
    return None


def _member_origin(module_origin: str | None, name: str) -> str | None:
    """Origin of ``<module>.<name>`` for a tracked member, or None."""
    if module_origin == "module.hypothesis" and name in (
        "given",
        "settings",
        *_PROFILE_REGISTRY,
    ):
        return f"hypothesis.{name}"
    if module_origin == "module.conventions" and name in _CONVENTIONS:
        return f"conventions.{name}"
    if module_origin == "module.importlib" and name == "import_module":
        return "importlib.import_module"
    if module_origin == "module.functools" and name == "partial":
        return "functools.partial"
    if module_origin == "module.builtins" and name in _BUILTINS:
        return f"builtin.{name}"
    if module_origin == "module.operator" and name in _OPERATOR:
        return f"operator.{name}"
    if module_origin == "module.types" and name == "FunctionType":
        return "types.FunctionType"
    return f"unbound:{name}" if name in _TRACKED else None


def _slot_path(node: ast.expr, env: dict[str, str] | None = None) -> str | None:
    """Dotted storage path of a Name/Attribute/Subscript chain.

    BH22-13 chain depth: ``A.B.g``, ``D['a']['g']``, ``L[0][0]`` are
    one path, not one-level ``base.key`` slots.
    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _slot_path(node.value, env)
        return f"{base}.{node.attr}" if base is not None else None
    if isinstance(node, ast.Subscript):
        base = _slot_path(node.value, env)
        if base is None:
            return None
        key = _const_str(node.slice, env)
        if (
            key is None
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
            and not isinstance(node.slice.value, bool)
        ):
            key = str(node.slice.value)
        return f"{base}.{key}" if key is not None else None
    return None


def _callable_is(
    node: ast.expr, bindings: dict[str, str], env: dict[str, str] | None, origin: str
) -> bool:
    """True when a callee expression is the named builtin/operator.

    Bare-name fallback: an unrebound bare ``getattr``/``attrgetter``
    is the builtin (a rebound one carries its own binding origin
    and does not match). BH22-13: identity, not spelling — aliases
    resolve through ``bindings`` to the same origin.
    """
    if _resolve(node, bindings, env) == origin:
        return True
    bare = origin.rsplit(".", 1)[-1]
    return (
        isinstance(node, ast.Name) and node.id == bare and bindings.get(node.id) in (None, origin)
    )


def _selection_origin(
    base: ast.expr,
    name: str | None,
    bindings: dict[str, str],
    env: dict[str, str] | None,
) -> str | None:
    """Origin of ``<base>.<name>`` selection (getattr/attrgetter/vars).

    BH22-14: the base may be the settings *class* (or a subclass),
    not only the hypothesis module. A non-constant name on a
    tracked base fails closed to the most dangerous member.
    """
    module_origin = _module_origin(base, bindings, env)
    base_origin = _resolve(base, bindings, env)
    if name is not None:
        origin = _member_origin(module_origin, name)
        if origin is not None:
            return origin
        if name in _PROFILE_REGISTRY and base_origin in (
            "hypothesis.settings",
            "subclass:hypothesis.settings",
            "module.hypothesis",
        ):
            return f"hypothesis.{name}"
        if name in _TRACKED:
            return f"unbound:{name}"
        if name in _PROFILE_REGISTRY:
            return f"unbound:{name}"
        return None
    if base_origin in ("hypothesis.settings", "subclass:hypothesis.settings"):
        return "hypothesis.register_profile"
    if module_origin in ("module.hypothesis", "module.conventions", "module.unknown"):
        return "unbound:given"
    if module_origin == "module.builtins":
        return "builtin.exec"
    return None


def _selection_origin_by_origin(base_origin: str | None, name: str | None) -> str | None:
    """Selection origin when only the base's origin is known."""
    if name is not None:
        origin = _member_origin(
            base_origin if base_origin and base_origin.startswith("module.") else None, name
        )
        if origin is not None:
            return origin
        if name in _PROFILE_REGISTRY and base_origin in (
            "hypothesis.settings",
            "subclass:hypothesis.settings",
            "module.hypothesis",
        ):
            return f"hypothesis.{name}"
        if name in _TRACKED or name in _PROFILE_REGISTRY:
            return f"unbound:{name}"
        return None
    if base_origin in ("hypothesis.settings", "subclass:hypothesis.settings"):
        return "hypothesis.register_profile"
    if base_origin in ("module.hypothesis", "module.conventions", "module.unknown"):
        return "unbound:given"
    if base_origin == "module.builtins":
        return "builtin.exec"
    return None


def _selector_origin(
    node: ast.expr, bindings: dict[str, str], env: dict[str, str] | None
) -> str | None:
    """Encoded origin of a stored selector construction (BH24-6).

    ``a = attrgetter('exec')``, ``p = partial(getattr, builtins)``
    and ``m = methodcaller('exec', code)`` are selectors whose
    later application selects the same member as the direct form;
    the encoding carries the selected name (and, for
    partial-getattr, the base origin) to the application site.
    """
    if not isinstance(node, ast.Call) or not node.args:
        return None
    for kind in ("attrgetter", "itemgetter", "methodcaller"):
        if _callable_is(node.func, bindings, env, f"operator.{kind}"):
            name = _const_str(node.args[0], env)
            return f"selector:{kind}:{name}" if name is not None else f"selector:{kind}:*"
    if (
        _resolve(node.func, bindings, env) == "functools.partial"
        and len(node.args) == 2
        and _callable_is(node.args[0], bindings, env, "builtin.getattr")
    ):
        base_origin = _module_origin(node.args[1], bindings, env) or _resolve(
            node.args[1], bindings, env
        )
        if base_origin is not None:
            return f"selector:partial-getattr:{base_origin}"
    return None


def _resolve(
    node: ast.expr,
    bindings: dict[str, str],
    env: dict[str, str] | None = None,
    scope: tuple[str, ...] = (),
) -> str | None:
    """Resolve a decorator/call target expression to its origin.

    BH20-14/BH21-11 forms plus BH22-13/14: builtin/operator identity
    through aliases, containers and class scope (``scope`` is the
    enclosing class-path stack, innermost last); storage chains of
    any depth via slot paths and ``alias:<path>`` origins; selection
    off the settings class/subclass. Unresolvable selection on a
    tracked base fails closed.
    """
    if isinstance(node, (ast.IfExp, ast.BoolOp)):
        branches = [node.body, node.orelse] if isinstance(node, ast.IfExp) else list(node.values)
        origins = {_resolve(branch, bindings, env, scope) for branch in branches}
        origins.discard(None)
        if len(origins) == 1:
            return origins.pop()
        # Mixed branches: the dangerous origin is the may-origin.
        for origin in sorted(origins):
            if origin.startswith(("builtin.", "hypothesis.", "applied:", "selector:", "unbound:")):
                return origin
        return sorted(origins)[0] if origins else None
    if isinstance(node, ast.Call):
        func = node.func
        # BH24-6: dict .get selection -- globals().get(k),
        # vars(mod).get(k), mod.__dict__.get(k), sys.modules.get(k),
        # {'g': given}.get('g'), slot-dict .get.
        if isinstance(func, ast.Attribute) and func.attr == "get" and node.args:
            base = func.value
            key = _const_str(node.args[0], env)
            module_origin = _module_origin(node, bindings, env)
            if module_origin is not None:
                return module_origin
            if (
                isinstance(base, ast.Call)
                and _callable_is(base.func, bindings, env, "builtin.globals")
                and not base.args
            ) or (
                isinstance(base, ast.Call)
                and _callable_is(base.func, bindings, env, "builtin.vars")
                and not base.args
            ):
                if key is None:
                    return "dynamic.unknown"
                if key == "__builtins__":
                    return "module.builtins"
                return bindings.get(key) or (
                    f"unbound:{key}" if key in _TRACKED | _PROFILE_REGISTRY else None
                )
            dict_base: ast.expr | None = None
            if (
                isinstance(base, ast.Call)
                and _callable_is(base.func, bindings, env, "builtin.vars")
                and base.args
            ):
                dict_base = base.args[0]
            elif isinstance(base, ast.Attribute) and base.attr == "__dict__":
                dict_base = base.value
            if dict_base is not None:
                return _selection_origin(dict_base, key, bindings, env)
            if isinstance(base, ast.Dict):
                if key is not None:
                    for dict_key, value in zip(base.keys, base.values, strict=True):
                        if dict_key is not None and _const_str(dict_key, env) == key:
                            return _resolve(value, bindings, env, scope)
                    return None
                elements = list(base.values)
                origins = {_resolve(element, bindings, env, scope) for element in elements}
                origins.discard(None)
                return origins.pop() if len(origins) == 1 else None
            path = _slot_path(base, env)
            if path is not None and key is not None and f"{path}.{key}" in bindings:
                return bindings[f"{path}.{key}"]
            base_origin = _resolve(base, bindings, env, scope)
            if base_origin is not None and base_origin.startswith("alias:") and key is not None:
                target = f"{base_origin.removeprefix('alias:')}.{key}"
                return bindings.get(target)
            if base_origin is not None and base_origin.startswith("module."):
                return _selection_origin_by_origin(base_origin, key)
        # BH24-6: extraction calls -- next(iter([exec])),
        # next(e for e in [exec]), max([exec], key=id).
        if (
            isinstance(func, ast.Name)
            and func.id in ("next", "min", "max")
            and node.args
            and bindings.get(func.id) in (None, f"builtin.{func.id}")
        ):
            elements = _extraction_elements(node.args[0])
            if elements:
                origins = {_resolve(element, bindings, env, scope) for element in elements}
                origins.discard(None)
                if len(origins) == 1:
                    return origins.pop()
                for origin in sorted(origins):
                    if origin.startswith(("builtin.", "hypothesis.", "applied:")):
                        return origin
        # BH24-6: stored selector application -- a(builtins) where
        # a = attrgetter('exec'), p('exec') where
        # p = partial(getattr, builtins).
        func_origin = _resolve(func, bindings, env, scope)
        if func_origin is not None and func_origin.startswith("selector:"):
            _tag, kind, payload = func_origin.split(":", 2)
            if kind in ("attrgetter", "itemgetter") and node.args:
                return _selection_origin(
                    node.args[0], None if payload == "*" else payload, bindings, env
                )
            if kind == "methodcaller" and node.args:
                return _selection_origin(
                    node.args[0], None if payload == "*" else payload, bindings, env
                )
            if kind == "partial-getattr" and node.args:
                return _selection_origin_by_origin(payload, _const_str(node.args[0], env))
        # BH24-6: immediate lambda -- (lambda b: b.exec)(__builtins__).
        if isinstance(func, ast.Lambda):
            local = dict(bindings)
            positional = [*func.args.posonlyargs, *func.args.args]
            defaults: list[ast.expr | None] = [None] * (
                len(positional) - len(func.args.defaults)
            ) + list(func.args.defaults)
            for index, argument in enumerate(positional):
                value = node.args[index] if index < len(node.args) else defaults[index]
                if value is not None:
                    origin = _module_origin(value, bindings, env) or _resolve(
                        value, bindings, env, scope
                    )
                    if origin is not None:
                        local[argument.arg] = origin
            for argument, default in zip(func.args.kwonlyargs, func.args.kw_defaults, strict=True):
                if default is not None:
                    origin = _module_origin(default, bindings, env) or _resolve(
                        default, bindings, env, scope
                    )
                    if origin is not None:
                        local[argument.arg] = origin
            return _resolve(func.body, local, env, scope)
        # BH24-6: dataclass field(default=exec) carries exec.
        if (isinstance(func, ast.Name) and func.id == "field") or (
            isinstance(func, ast.Attribute) and func.attr == "field"
        ):
            for keyword in node.keywords:
                if keyword.arg == "default":
                    return _resolve(keyword.value, bindings, env, scope)
                if keyword.arg == "default_factory" and isinstance(keyword.value, ast.Lambda):
                    return _resolve(keyword.value.body, bindings, env, scope)
        if _callable_is(func, bindings, env, "builtin.getattr") and len(node.args) >= 2:
            return _selection_origin(node.args[0], _const_str(node.args[1], env), bindings, env)
        # BH23-8/15: __getattribute__ selection, both spellings:
        # builtins.__getattribute__('exec') and
        # object.__getattribute__(settings, 'register_profile').
        if isinstance(func, ast.Attribute) and func.attr == "__getattribute__":
            if (
                isinstance(func.value, ast.Name)
                and func.value.id in ("object", "type")
                and len(node.args) >= 2
            ):
                return _selection_origin(node.args[0], _const_str(node.args[1], env), bindings, env)
            if node.args and _module_origin(func.value, bindings, env) is not None:
                return _selection_origin(func.value, _const_str(node.args[0], env), bindings, env)
            if node.args and _resolve(func.value, bindings, env, scope) in (
                "hypothesis.settings",
                "subclass:hypothesis.settings",
            ):
                return _selection_origin(func.value, _const_str(node.args[0], env), bindings, env)
        # BH23-8: partial(getattr, base, 'name')() is the selection;
        # BH24-6: partial(getattr, base)('name') is the same one
        # step further out.
        if (
            isinstance(func, ast.Call)
            and _resolve(func.func, bindings, env, scope) == "functools.partial"
            and len(func.args) >= 3
            and _callable_is(func.args[0], bindings, env, "builtin.getattr")
        ):
            return _selection_origin(func.args[1], _const_str(func.args[2], env), bindings, env)
        if (
            isinstance(func, ast.Call)
            and _resolve(func.func, bindings, env, scope) == "functools.partial"
            and len(func.args) == 2
            and _callable_is(func.args[0], bindings, env, "builtin.getattr")
            and node.args
        ):
            return _selection_origin(func.args[1], _const_str(node.args[0], env), bindings, env)
        # BH23-8: (lambda: None).__class__(code, {}) constructs a
        # function from a code object without naming FunctionType.
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "__class__"
            and isinstance(func.value, ast.Lambda)
        ):
            return "dynamic.function"
        if isinstance(func, ast.Call) and func.args and node.args:
            # attrgetter('given')(hypothesis) /
            # methodcaller('register_profile', ...)(settings)
            for kind in ("attrgetter", "methodcaller", "itemgetter"):
                if _callable_is(func.func, bindings, env, f"operator.{kind}"):
                    return _selection_origin(
                        node.args[0], _const_str(func.args[0], env), bindings, env
                    )
        if _resolve(func, bindings, env, scope) == "functools.partial" and node.args:
            return _resolve(node.args[0], bindings, env, scope)
        if _resolve(func, bindings, env, scope) == "types.FunctionType":
            return "dynamic.function"
        if _resolve(func, bindings, env, scope) in (
            "subclass:hypothesis.settings",
            "hypothesis.settings",
        ):
            return _resolve(func, bindings, env, scope)
        return _resolve(func, bindings, env, scope)
    if isinstance(node, ast.Name):
        for prefix in reversed(scope):
            stored = bindings.get(f"{prefix}.{node.id}")
            if stored is not None:
                return stored
        if node.id in bindings:
            return bindings[node.id]
        if node.id in _BUILTINS:
            return f"builtin.{node.id}"
        if node.id == "__builtins__":
            return "module.builtins"
        return f"unbound:{node.id}" if node.id in _TRACKED else None
    if isinstance(node, ast.Attribute):
        if node.attr == "__call__":
            return _resolve(node.value, bindings, env, scope)
        if node.attr == "__get__":
            return _resolve(node.value, bindings, env, scope)
        path = _slot_path(node, env)
        if path is not None and path in bindings:
            return bindings[path]
        base_origin = _resolve(node.value, bindings, env, scope)
        if base_origin is not None and base_origin.startswith("alias:"):
            target = f"{base_origin.removeprefix('alias:')}.{node.attr}"
            return bindings.get(target, f"alias:{target}")
        if node.attr in _PROFILE_REGISTRY and base_origin in (
            "hypothesis.settings",
            "subclass:hypothesis.settings",
        ):
            return f"hypothesis.{node.attr}"
        origin = _member_origin(_module_origin(node.value, bindings, env), node.attr)
        if origin is not None:
            return origin
        if node.attr in _PROFILE_REGISTRY:
            return f"unbound:{node.attr}"
        # BH23-8: type('X', (), {'e': exec}).e
        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "type"
            and len(node.value.args) >= 3
            and isinstance(node.value.args[2], ast.Dict)
        ):
            for key, value in zip(node.value.args[2].keys, node.value.args[2].values, strict=True):
                if key is not None and _const_str(key, env) == node.attr:
                    return _resolve(value, bindings, env, scope)
        return f"unbound:{node.attr}" if node.attr in _TRACKED else None
    if isinstance(node, ast.NamedExpr):
        # BH23-8: (e := exec)(...) resolves through the walrus value.
        return _resolve(node.value, bindings, env, scope)
    if isinstance(node, ast.Subscript):
        name = _const_str(node.slice, env)
        path = _slot_path(node, env)
        if path is not None and path in bindings:
            return bindings[path]
        base = node.value
        base_origin = _resolve(base, bindings, env, scope)
        if base_origin is not None and base_origin.startswith("alias:") and name is not None:
            target = f"{base_origin.removeprefix('alias:')}.{name}"
            return bindings.get(target, f"alias:{target}")
        module_node: ast.expr | None = None
        if (
            isinstance(base, ast.Call)
            and _callable_is(base.func, bindings, env, "builtin.getattr")
            and len(base.args) >= 2
            and _const_str(base.args[1], env) == "__dict__"
        ):
            # BH24-6: getattr(__builtins__, '__dict__')['exec']
            module_node = base.args[0]
        elif (
            isinstance(base, ast.Call)
            and isinstance(base.func, ast.Attribute)
            and base.func.attr == "__getattribute__"
            and len(base.args) >= 2
            and _const_str(base.args[1], env) == "__dict__"
        ) or (
            isinstance(base, ast.Call)
            and _callable_is(base.func, bindings, env, "builtin.vars")
            and base.args
        ):
            module_node = base.args[0]
        elif isinstance(base, ast.Attribute) and base.attr == "__dict__":
            module_node = base.value
        elif isinstance(base, ast.Call) and _callable_is(
            base.func, bindings, env, "builtin.globals"
        ):
            # globals()[name] with a non-constant key may be any
            # tracked binding; constant keys resolve by name.
            if name is None:
                return "dynamic.unknown"
            return bindings.get(name) or (
                f"unbound:{name}" if name in _TRACKED | _PROFILE_REGISTRY else None
            )
        if module_node is not None:
            return _selection_origin(module_node, name, bindings, env)
        # BH23-8: __builtins__['exec'] / module-alias dict access.
        if _module_origin(base, bindings, env) is not None:
            return _selection_origin(base, name, bindings, env)
        if isinstance(base, (ast.List, ast.Tuple)) and isinstance(node.slice, ast.Constant):
            index = node.slice.value
            if isinstance(index, int) and -len(base.elts) <= index < len(base.elts):
                return _resolve(base.elts[index], bindings, env, scope)
        if isinstance(base, ast.Dict) and name is not None:
            for key, value in zip(base.keys, base.values, strict=True):
                if key is not None and _const_str(key, env) == name:
                    return _resolve(value, bindings, env, scope)
        # BH24-6: extraction subscript -- list({'e': exec}.values())[0],
        # [e for e in [exec]][0], list(reversed([exec]))[0].
        elements = _extraction_elements(base)
        if elements:
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                index = node.slice.value
                if -len(elements) <= index < len(elements):
                    return _resolve(elements[index], bindings, env, scope)
            origins = {_resolve(element, bindings, env, scope) for element in elements}
            origins.discard(None)
            if len(origins) == 1:
                return origins.pop()
        return None
    return None


def _capture_names(pattern: ast.pattern) -> list[str]:
    """Names a match pattern binds (capture/star/rest, nested)."""
    names: list[str] = []
    for node in ast.walk(pattern):
        if (
            isinstance(node, ast.MatchAs)
            and node.name
            or isinstance(node, ast.MatchStar)
            and node.name
        ):
            names.append(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.append(node.rest)
    return names


def _binding_events(
    tree: ast.Module,
) -> list[tuple[str, ast.expr | None, bool, str]]:
    """Module/class-scope binding events (name, value, plain, kind).

    BH21-11: the event model is grammar-complete for names that can
    alias a tracked binding. Every Python binding form emits an
    event with the value expression it binds (paired elementwise
    for tuple unpacking): plain/annotated/augmented assignment,
    tuple/list/starred targets, ``for``/``with``/comprehension-free
    targets, walrus, ``match`` capture/star/rest, ``except ... as``,
    ``del``, function/class definition names, class-body attributes
    (``Class.attr``), container/attribute storage targets
    (``D['g'] = ...``, ``C.g = ...``), and the non-event writes
    ``globals()['X'] = ...``, ``__dict__['X'] = ...``,
    ``globals().update(...)``, ``vars(...).update(...)`` and
    ``setattr(base, 'X', ...)``. A dynamic write whose key cannot
    be folded emits the ``*`` poison marker. ``plain`` marks the
    one sanctioned FUZZ definition form (bare-name assignment at
    module scope); ``kind`` distinguishes subject-binding forms
    (for/with/match/except) whose value is the iterated/context/
    matched expression. Ordinary function locals do not emit;
    ``global``-declared names and storage/dynamic writes inside a
    function do.
    """
    events: list[tuple[str, ast.expr | None, bool, str]] = []
    # BH22-13: setattr identity through simple aliases, so
    # ``sa = setattr; sa(mod, 'N', 1)`` is still a dynamic write.
    setattr_names = {"setattr"}
    for _ in range(4):
        for _node in ast.walk(tree):
            if (
                isinstance(_node, ast.Assign)
                and isinstance(_node.value, ast.Name)
                and _node.value.id in setattr_names
            ):
                for _target in _node.targets:
                    if isinstance(_target, ast.Name):
                        setattr_names.add(_target.id)

    def emit(name: str, value: ast.expr | None, plain: bool, kind: str) -> None:
        events.append((name, value, plain, kind))

    def is_dynamic_base(base: ast.expr) -> bool:
        if (
            isinstance(base, ast.Call)
            and isinstance(base.func, ast.Name)
            and base.func.id in ("globals", "vars")
            and not base.args
        ):
            return True
        if isinstance(base, ast.Attribute) and base.attr == "__dict__":
            # self.__dict__ / cls.__dict__ is instance state, not
            # module state.
            return not (isinstance(base.value, ast.Name) and base.value.id in ("self", "cls"))
        if isinstance(base, ast.Subscript) and isinstance(base.value, ast.Attribute):
            return base.value.attr == "modules"
        return bool(isinstance(base, ast.Name) and base.id == "__dict__")

    def target_events(
        target: ast.expr,
        value: ast.expr | None,
        plain: bool,
        kind: str,
        prefix: str | None,
    ) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) >= len(target.elts):
                starred = [
                    index
                    for index, element in enumerate(target.elts)
                    if isinstance(element, ast.Starred)
                ]
                if not starred and len(value.elts) == len(target.elts):
                    for element, element_value in zip(target.elts, value.elts, strict=True):
                        target_events(element, element_value, False, "unpack", prefix)
                elif len(starred) == 1:
                    cut = starred[0]
                    tail = len(target.elts) - cut - 1
                    for element, element_value in zip(
                        target.elts[:cut], value.elts[:cut], strict=True
                    ):
                        target_events(element, element_value, False, "unpack", prefix)
                    target_events(
                        target.elts[cut],
                        ast.Tuple(
                            elts=list(value.elts[cut : len(value.elts) - tail]),
                            ctx=ast.Load(),
                        ),
                        False,
                        "unpack",
                        prefix,
                    )
                    for element, element_value in zip(
                        target.elts[cut + 1 :],
                        value.elts[len(value.elts) - tail :] if tail else [],
                        strict=True,
                    ):
                        target_events(element, element_value, False, "unpack", prefix)
                else:
                    for element in target.elts:
                        target_events(element, value, False, kind, prefix)
            else:
                for element in target.elts:
                    target_events(element, value, False, kind, prefix)
        elif isinstance(target, ast.Starred):
            target_events(target.value, value, False, kind, prefix)
        elif isinstance(target, ast.Name):
            if prefix:
                emit(f"{prefix}.{target.id}", value, False, "storage")
            else:
                emit(target.id, value, plain, kind)
        elif isinstance(target, ast.Attribute):
            path = _slot_path(target)
            if path is not None:
                emit(path, value, False, "storage")
            else:
                emit(f"@{target.attr}", value, False, "storage")
        elif isinstance(target, ast.Subscript):
            key = _const_str(target.slice)
            if (
                key is None
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, int)
                and not isinstance(target.slice.value, bool)
            ):
                key = str(target.slice.value)
            base = target.value
            if is_dynamic_base(base):
                emit(key if key is not None else "*", value, False, "dynamic")
            elif _slot_path(target) is not None:
                emit(_slot_path(target) or "@", value, False, "storage")
            elif key is not None:
                emit(f"@{key}", value, False, "storage")
            elif value is not None and any(
                isinstance(child, ast.Name) and child.id in _TRACKED for child in ast.walk(value)
            ):
                emit("*", value, False, "dynamic")

    def dict_events(mapping: ast.Dict, kind: str) -> None:
        for key, value in zip(mapping.keys, mapping.values, strict=True):
            if key is None:
                emit("*", value, False, kind)
                continue
            name = _const_str(key)
            emit(name if name is not None else "*", value, False, kind)

    def call_events(node: ast.Call) -> bool:
        """Emit storage/dynamic events for setattr/update writes."""
        func = node.func
        if isinstance(func, ast.Name) and func.id in setattr_names and len(node.args) >= 3:
            base, name_node, value = node.args[0], node.args[1], node.args[2]
            name = _const_str(name_node)
            if is_dynamic_base(base) or (
                isinstance(base, ast.Subscript)
                and isinstance(base.value, ast.Attribute)
                and base.value.attr == "modules"
            ):
                emit(name if name is not None else "*", value, False, "dynamic")
            elif isinstance(base, ast.Name) and name is not None:
                emit(f"{base.id}.{name}", value, False, "storage")
            elif name is not None:
                emit(f"@{name}", value, False, "storage")
            elif any(
                isinstance(child, ast.Name) and child.id in _TRACKED for child in ast.walk(value)
            ):
                emit("*", value, False, "dynamic")
            return True
        if isinstance(func, ast.Attribute) and func.attr == "update":
            base = func.value
            dynamic = is_dynamic_base(base) or (
                isinstance(base, ast.Call)
                and isinstance(base.func, ast.Name)
                and base.func.id == "vars"
                and bool(base.args)
                and not (isinstance(base.args[0], ast.Name) and base.args[0].id in ("self", "cls"))
            )
            if dynamic:
                for argument in node.args:
                    if isinstance(argument, ast.Dict):
                        dict_events(argument, "dynamic")
                    else:
                        emit("*", argument, False, "dynamic")
                for keyword in node.keywords:
                    if keyword.arg is None:
                        if isinstance(keyword.value, ast.Dict):
                            dict_events(keyword.value, "dynamic")
                        else:
                            emit("*", keyword.value, False, "dynamic")
                    else:
                        emit(keyword.arg, keyword.value, False, "dynamic")
                return True
        return False

    def visit_body(body: list[ast.stmt], prefix: str | None = None) -> None:
        for node in body:
            visit(node, prefix)

    def visit(node: ast.AST, prefix: str | None = None) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                target_events(target, node.value, isinstance(target, ast.Name), "assign", prefix)
            visit(node.value, prefix)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                target_events(
                    node.target,
                    node.value,
                    isinstance(node.target, ast.Name),
                    "assign",
                    prefix,
                )
                visit(node.value, prefix)
        elif isinstance(node, ast.AugAssign):
            target_events(node.target, None, False, "augassign", prefix)
            visit(node.value, prefix)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                target_events(target, None, False, "delete", prefix)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            target_events(node.target, node.iter, False, "for", prefix)
            visit(node.iter, prefix)
            visit_body(node.body, prefix)
            visit_body(node.orelse, prefix)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    target_events(item.optional_vars, item.context_expr, False, "with", prefix)
                visit(item.context_expr, prefix)
            visit_body(node.body, prefix)
        elif isinstance(node, ast.Match):
            visit(node.subject, prefix)
            for case in node.cases:
                for name in _capture_names(case.pattern):
                    if prefix:
                        emit(f"{prefix}.{name}", node.subject, False, "storage")
                    else:
                        emit(name, node.subject, False, "match")
                if case.guard is not None:
                    visit(case.guard, prefix)
                visit_body(case.body, prefix)
        elif isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            visit_body(node.body, prefix)  # type: ignore[attr-defined]
            for handler in node.handlers:  # type: ignore[attr-defined]
                if handler.name:
                    if prefix:
                        emit(f"{prefix}.{handler.name}", handler.type, False, "storage")
                    else:
                        emit(handler.name, handler.type, False, "except")
                visit_body(handler.body, prefix)
            visit_body(node.orelse, prefix)  # type: ignore[attr-defined]
            visit_body(node.finalbody, prefix)  # type: ignore[attr-defined]
        elif isinstance(node, ast.NamedExpr):
            target_events(node.target, node.value, False, "walrus", prefix)
            visit(node.value, prefix)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if prefix:
                emit(f"{prefix}.{node.name}", None, False, "storage")
            else:
                emit(node.name, None, False, "def")
            for decorator in node.decorator_list:
                visit(decorator, prefix)
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    visit(default, prefix)
            declared = {
                name
                for child in ast.walk(node)
                if isinstance(child, ast.Global)
                for name in child.names
            }
            if declared:
                start = len(events)
                visit_body(node.body, None)
                kept = [
                    event
                    for event in events[start:]
                    if event[0] in declared or event[0] == "*" or event[3] in ("storage", "dynamic")
                ]
                del events[start:]
                events.extend(kept)
            else:
                # Storage/dynamic writes inside a function still
                # reach module state (setattr/globals().update).
                start = len(events)
                visit_body(node.body, None)
                kept = [
                    event
                    for event in events[start:]
                    if event[0] == "*" or event[3] in ("storage", "dynamic")
                ]
                del events[start:]
                events.extend(kept)
        elif isinstance(node, ast.ClassDef):
            if prefix:
                emit(f"{prefix}.{node.name}", None, False, "storage")
            else:
                emit(node.name, None, False, "def")
            for decorator in node.decorator_list:
                visit(decorator, prefix)
            for base in node.bases:
                visit(base, prefix)
            visit_body(node.body, f"{prefix}.{node.name}" if prefix else node.name)
        elif isinstance(node, ast.Call):
            call_events(node)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.stmt, ast.expr)):
                    visit(child, prefix)
        else:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.stmt, ast.expr)):
                    visit(child, prefix)
                elif isinstance(child, ast.excepthandler):
                    if child.name and not prefix:
                        emit(child.name, child.type, False, "except")
                    visit_body(child.body, prefix)
                elif isinstance(child, ast.withitem):
                    if child.optional_vars is not None:
                        target_events(
                            child.optional_vars, child.context_expr, False, "with", prefix
                        )
                    visit(child.context_expr, prefix)

    visit_body(tree.body)
    return events


def _value_origin(
    value: ast.expr | None,
    bindings: dict[str, str],
    kind: str,
    env: dict[str, str],
) -> str | None:
    """Tracked origin a binding value carries, or None (unknown).

    Subject-binding forms (for/with/match/except) bind an element
    of the subject, so a unique tracked origin inside the subject
    is the bound origin; conditional values with a tracked branch
    and an unknown/other branch are ``mixed`` (poison). A call to
    ``property_settings`` is the sanctioned profile object; any
    other call carries its callable's origin (``given(...)`` is a
    given decorator, ``settings(...)`` a bare profile).
    """
    if value is None:
        return None
    # BH24-6: a stored selector keeps its encoded selection.
    selector = _selector_origin(value, bindings, env)
    if selector is not None:
        return selector
    # BH23-8: a module alias keeps its module origin
    # (b = importlib.import_module('builtins'); b.exec).
    module_origin = _module_origin(value, bindings, env)
    if module_origin is not None:
        return module_origin
    origin = _resolve(value, bindings, env)
    if isinstance(value, ast.Call) and origin in (
        "hypothesis.given",
        "unbound:given",
    ):
        # BH23-8: g = given(x=1) / partial(given, x=1) binds an
        # applied decorator, distinct from given itself.
        return f"applied:{origin}"
    if origin is not None:
        if isinstance(value, ast.Call) and origin == "conventions.property_settings":
            return "sanctioned.fuzz"
        if isinstance(value, ast.Call) and origin.startswith(("builtin.", "operator.")):
            # The result of eval/exec/getattr-selection is not the
            # builtin itself (g = e('given') binds given, judged
            # by the dynamic-code scan, not as an eval alias).
            # BH24-6: extraction calls are the exception -- the
            # result of next(iter([exec])) IS exec.
            if isinstance(value.func, ast.Name) and value.func.id in ("next", "min", "max"):
                return origin
            return None
        return origin
    if isinstance(value, (ast.IfExp, ast.BoolOp)):
        branches = (
            [value.body, value.orelse] if isinstance(value, ast.IfExp) else list(value.values)
        )
        origins = {_value_origin(branch, bindings, kind, env) for branch in branches}
        tracked = {item for item in origins if item in _TRACKED_ORIGINS}
        if len(tracked) == 1 and origins == tracked:
            return tracked.pop()
        return "mixed" if tracked else None
    path = _slot_path(value, env)
    if path is not None and any(key.startswith(f"{path}.") for key in bindings):
        return f"alias:{path}"
    if kind in ("for", "with", "match", "except", "unpack"):
        found = set()
        for child in ast.walk(value):
            if isinstance(child, ast.expr):
                child_origin = _resolve(child, bindings, env)
                if child_origin in _TRACKED_ORIGINS or (
                    child_origin is not None and child_origin.startswith(("builtin.", "operator."))
                ):
                    found.add(child_origin)
        if len(found) == 1:
            return found.pop()
        return "mixed" if found else None
    return None


def _container_slots(name: str, value: ast.expr, env: dict[str, str]) -> list[tuple[str, ast.expr]]:
    """(slot path, element) for nested dict/list/tuple literals."""
    # BH24-6: D = list([exec]) slots like D = [exec].
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("list", "tuple", "set", "frozenset", "sorted", "reversed")
        and value.args
    ):
        return _container_slots(name, value.args[0], env)
    slots: list[tuple[str, ast.expr]] = []
    if isinstance(value, ast.Dict):
        for key, element in zip(value.keys, value.values, strict=True):
            key_text = _const_str(key, env) if key is not None else None
            if key_text is not None:
                slots.append((f"{name}.{key_text}", element))
                slots.extend(_container_slots(f"{name}.{key_text}", element, env))
    elif isinstance(value, (ast.List, ast.Tuple)):
        for index, element in enumerate(value.elts):
            slots.append((f"{name}.{index}", element))
            slots.extend(_container_slots(f"{name}.{index}", element, env))
    return slots


def _census_bindings(
    tree: ast.Module,
) -> tuple[
    dict[str, str],
    set[str],
    list[tuple[str, ast.expr | None, bool, str]],
    dict[str, str],
    dict[str, int],
    dict[str, set[str]],
]:
    """(bindings, poisoned, events, string env, int env).

    BH21-11 single-origin accounting: a name (or storage slot
    ``base.key``) that ever carries a tracked origin must carry
    exactly that origin in every binding event — import, assign,
    unpack, for/with/match/except, walrus, storage, dynamic write,
    def, del. A second origin, an unknown value, or a delete
    poisons it; use of a poisoned name in decorator/profile/call
    position is a violation. Alias names are therefore
    single-assignment by convention, which is what makes the
    census decidable without flow analysis: order cannot launder
    a rebind (``ps = property_settings; ps = lambda ...`` and
    ``del ps; from hypothesis import settings as ps`` both poison).
    """
    events = _binding_events(tree)
    # BH22-24 constant-env integrity: admission requires exactly
    # one event of ANY kind for the name (assign/unpack/for/with/
    # match/walrus/except/augassign/delete/dynamic/storage), no
    # import event, no ``*`` dynamic write, no ``@name`` dynamic-
    # base write. ``N=5; globals()['N']=1`` is two events.
    event_counts: dict[str, int] = {}
    for name, _value, _plain, _kind in events:
        event_counts[name] = event_counts.get(name, 0) + 1
    imported = {name for name, _origin in _import_events(tree)}
    str_env: dict[str, str] = {}
    int_env: dict[str, int] = {}
    for name, value, _plain, kind in events:
        if kind != "assign" or value is None or "." in name or name.startswith("@"):
            continue
        if (
            event_counts.get(name, 0) != 1
            or name in imported
            or event_counts.get("*", 0)
            or event_counts.get(f"@{name}", 0)
        ):
            continue
        text = _const_str(value)
        if text is not None:
            str_env[name] = text
        number = _const_int(value)
        if number is not None:
            int_env[name] = number

    poisoned: set[str] = set()
    origins: dict[str, set[str]] = {}
    while True:
        origins = {}
        for name, origin in _import_events(tree):
            origins.setdefault(name, set()).add(origin)
        # BH22-13/14: a class name is an alias for its storage
        # path (D = C; @D.g resolves C.g); a settings subclass
        # carries the registry.
        for _node in ast.walk(tree):
            if isinstance(_node, ast.ClassDef):
                origins.setdefault(_node.name, set()).add(f"alias:{_node.name}")
        changed = True
        while changed:
            changed = False
            bindings = {
                name: next(iter(found))
                for name, found in origins.items()
                if len(found) == 1 and name not in poisoned
            }
            for _node in ast.walk(tree):
                if (
                    isinstance(_node, ast.ClassDef)
                    and any(
                        _resolve(base, bindings, str_env) == "hypothesis.settings"
                        for base in _node.bases
                    )
                    and "subclass:hypothesis.settings" not in origins.setdefault(_node.name, set())
                ):
                    # Replace the self-alias: registry selection
                    # is the load-bearing origin for a subclass.
                    origins[_node.name] = {"subclass:hypothesis.settings"}
                    changed = True
            # BH24-6: subclass attributes inherit the base class's
            # slots (class D(C): D.e is C.e).
            for _node in ast.walk(tree):
                if isinstance(_node, ast.ClassDef):
                    for _base in _node.bases:
                        if isinstance(_base, ast.Name):
                            for _key, _found in list(origins.items()):
                                if _key.startswith(f"{_base.id}."):
                                    inherited = f"{_node.name}.{_key[len(_base.id) + 1 :]}"
                                    if not _found <= origins.setdefault(inherited, set()):
                                        origins[inherited] |= _found
                                        changed = True
            for name, value, _plain, kind in events:
                origin = _value_origin(value, bindings, kind, str_env)
                if origin is not None and origin not in origins.setdefault(name, set()):
                    origins[name].add(origin)
                    changed = True
                if kind == "assign" and value is not None:
                    slots = _container_slots(name, value, str_env)
                    for slot, element in slots:
                        slot_origin = _value_origin(element, bindings, "assign", str_env)
                        if slot_origin is not None and slot_origin not in origins.setdefault(
                            slot, set()
                        ):
                            origins[slot].add(slot_origin)
                            changed = True
        # A provisional unbound:<tracked> origin (alias written
        # before the tracked name's own binding settled) yields to
        # any settled origin for the same name.
        for found in origins.values():
            if len(found) > 1:
                found.difference_update(
                    {origin for origin in found if origin.startswith("unbound:")}
                )
        bindings = {
            name: next(iter(found))
            for name, found in origins.items()
            if len(found) == 1 and name not in poisoned
        }
        # Unknown is judged against settled bindings: an alias
        # written before its origin (h = g; g = given) is not
        # unknown merely because the first pass could not see it.
        unknown: set[str] = set()
        for name, value, _plain, kind in events:
            if _value_origin(value, bindings, kind, str_env) is None:
                unknown.add(name)
            if kind == "assign" and value is not None and "." not in name:
                for slot, element in _container_slots(name, value, str_env):
                    if _value_origin(element, bindings, "assign", str_env) is None:
                        unknown.add(slot)
        new_poisoned = {
            name
            for name, found in origins.items()
            if found & _TRACKED_ORIGINS and (name in unknown or len(found) > 1)
        }
        if new_poisoned == poisoned:
            break
        poisoned = new_poisoned
    bindings = {
        name: next(iter(found))
        for name, found in origins.items()
        if len(found) == 1 and name not in poisoned
    }
    for name in poisoned:
        bindings[name] = f"poisoned:{name}"
    return bindings, poisoned, events, str_env, int_env, origins


def _profile_call_violations(
    node: ast.Call,
    bindings: dict[str, str],
    str_env: dict[str, str],
    int_env: dict[str, int],
) -> list[str]:
    """BH21-12 floor/suppression violations for one profile call.

    ``node`` is a ``property_settings(...)`` call or a
    ``partial(property_settings, ...)`` binding. ``max_examples``
    must be a statically known int at or above the floor (the
    suite's present minimum is 10 at decorator/FUZZ sites; the
    floor is pinned at 5 so a deliberate small profile stays
    expressible but a 1-example void cannot hide behind the
    sanctioned spelling). ``suppress_health_check`` must be a
    literal list/tuple of ``HealthCheck.<member>`` and must not
    suppress every member; no other keyword is accepted.
    """
    violations: list[str] = []
    arguments = list(node.args)
    keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg is not None}
    if _resolve(node.func, bindings, str_env) == "functools.partial":
        # partial(property_settings, max_examples, ...)
        arguments = arguments[1:]
    max_node: ast.expr | None = None
    if arguments:
        max_node = arguments[0]
    if "max_examples" in keywords:
        if max_node is not None:
            violations.append("property_settings: max_examples given twice")
        max_node = keywords.pop("max_examples")
    for keyword in node.keywords:
        if keyword.arg is None and isinstance(keyword.value, ast.Dict):
            for key, value in zip(keyword.value.keys, keyword.value.values, strict=True):
                name = _const_str(key, str_env) if key is not None else None
                if name == "max_examples":
                    if max_node is not None:
                        violations.append("property_settings: max_examples given twice")
                    max_node = value
                elif name == "suppress_health_check":
                    keywords[name] = value
                else:
                    violations.append(f"property_settings: unexpected keyword {name!r}")
        elif keyword.arg is None:
            violations.append("property_settings: ** unpacking is not statically known")
    if max_node is None:
        violations.append("property_settings: max_examples is required")
    else:
        number = _const_int(max_node, int_env)
        if number is None:
            violations.append("property_settings: max_examples is not statically known")
        elif number < _PROFILE_FLOOR:
            violations.append(
                f"property_settings: max_examples {number} below floor {_PROFILE_FLOOR}"
            )
    suppress = keywords.pop("suppress_health_check", None)
    if suppress is None and len(arguments) > 1:
        suppress = arguments[1]
    if suppress is not None:
        if not isinstance(suppress, (ast.List, ast.Tuple)):
            violations.append(
                "property_settings: suppress_health_check must be a literal member list"
            )
        else:
            members = []
            for element in suppress.elts:
                if (
                    isinstance(element, ast.Attribute)
                    and isinstance(element.value, ast.Name)
                    and element.value.id == "HealthCheck"
                ):
                    members.append(element.attr)
                else:
                    violations.append(
                        "property_settings: suppress_health_check must list "
                        "HealthCheck members literally"
                    )
                    break
            if len(set(members)) >= 7:
                violations.append(
                    "property_settings: suppress_health_check suppresses every member"
                )
    for name in keywords:
        violations.append(f"property_settings: unexpected keyword {name!r}")
    return violations


def _dynamic_code_mentions(
    tree: ast.Module,
    bindings: dict[str, str] | None = None,
    str_env: dict[str, str] | None = None,
) -> list[str]:
    """Tracked names dynamic code could (re)bind (BH20-22/BH22-13).

    Identity-resolved: exec/eval/compile through any alias,
    container, class attribute or builtins selection; a
    ``FunctionType`` construction (its code object is dynamic by
    construction); and a call through an unresolvable dynamic
    selection (``dynamic.unknown``) fail closed. A constant string
    that mentions no tracked name and no registry name is clean;
    a non-constant string is a mention.
    """
    bindings = bindings or {}
    mentions: list[str] = []
    # BH24-6: stored methodcaller constructions, by bound name.
    methodcaller_defs: dict[str, ast.Call] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    methodcaller_defs[target.id] = node.value
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # BH24-6: methodcaller('exec', code)(builtins) executes
        # the code itself -- there is no outer call to resolve.
        construction: ast.Call | None = None
        if isinstance(node.func, ast.Call) and _callable_is(
            node.func.func, bindings, str_env, "operator.methodcaller"
        ):
            construction = node.func
        elif (
            isinstance(node.func, ast.Name)
            and _resolve(node.func, bindings, str_env) not in (None,)
            and str(_resolve(node.func, bindings, str_env)).startswith("selector:methodcaller:")
        ):
            construction = methodcaller_defs.get(node.func.id)
        if construction is not None and len(construction.args) >= 2:
            selected = _const_str(construction.args[0], str_env)
            if selected in ("exec", "eval"):
                text = _const_str(construction.args[1], str_env)
                if text is None:
                    mentions.append(f"{selected}: dynamic code with a non-constant string")
                else:
                    for name in sorted(_TRACKED | _PROFILE_REGISTRY):
                        if name in text:
                            mentions.append(f"{name}: {selected} may rebind it")
                continue
        origin = _resolve(node.func, bindings, str_env)
        if origin in ("builtin.exec", "builtin.eval"):
            kind = origin.rsplit(".", 1)[-1]
            arg = node.args[0] if node.args else None
            # exec(compile(src, ...)): judge the compiled source.
            # A bare compile() is a syntax check, not execution
            # (test_cycle46 compiles a script to validate it).
            if (
                isinstance(arg, ast.Call)
                and _resolve(arg.func, bindings, str_env) == "builtin.compile"
                and arg.args
            ):
                arg = arg.args[0]
            text = _const_str(arg, str_env) if arg is not None else None
            if text is None:
                mentions.append(f"{kind}: dynamic code with a non-constant string")
            else:
                for name in sorted(_TRACKED | _PROFILE_REGISTRY):
                    if name in text:
                        mentions.append(f"{name}: {kind} may rebind it")
        elif origin in ("types.FunctionType", "dynamic.function"):
            mentions.append("FunctionType: dynamic code construction")
        elif origin == "dynamic.unknown":
            mentions.append("dynamic: unresolvable dynamic execution")
    # BH23-8: f.__code__ = compile(...) swaps the code object
    # without naming exec/eval/FunctionType at the call site.
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Attribute) and target.attr == "__code__":
                mentions.append("__code__: code object replacement")
            if (
                isinstance(target, ast.Subscript)
                and _const_str(target.slice, str_env) == "__code__"
            ):
                mentions.append("__code__: code object replacement")
        if isinstance(node, ast.Call) and len(node.args) >= 2:
            func_origin = _resolve(node.func, bindings, str_env)
            if func_origin == "builtin.setattr" and _const_str(node.args[1], str_env) == "__code__":
                mentions.append("__code__: code object replacement")
    return sorted(set(mentions))


def _helper_import_violations(tree: ast.Module) -> list[str]:
    """Imports of non-allowlisted test helpers / conftest (BH22-13).

    Helper modules are censused themselves and the four present
    helpers are allowlisted; a new helper (or conftest, which
    pytest loads implicitly) must join deliberately, because its
    top level executes in every importing module.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            parts = name.split(".")
            helper = None
            if (
                len(parts) >= 2
                and parts[0] == "tests"
                and (parts[1].startswith("_") or parts[1] == "conftest")
            ):
                helper = parts[1]
            elif parts[0].startswith("_") and parts[0] != "__future__":
                helper = parts[0]
            elif parts[0] == "conftest":
                helper = "conftest"
            if helper is not None and helper not in _ALLOWED_HELPERS:
                found.append(f"{helper}: non-allowlisted helper import")
    return sorted(set(found))


def _sanctioned_fuzz_definitions(
    sources: dict[str, str],
) -> frozenset[tuple[str, str]]:
    """(module file, name) pairs whose FUZZ definition is sanctioned.

    Sanctioned means exactly one binding event for the name in the
    grammar-complete event model (BH21-11: match/globals-update/
    setattr/__dict__ rebinds all poison, where BH20-22's model
    missed them), of the form ``FUZZ = property_settings(...)``
    with the resolved conventions binding, at or above the
    max_examples floor (BH21-12), no shadow definition, no dynamic
    code mention, and no profile-registry reference in the home
    module. The substring prefilter is sound: a sanctioned
    definition's source necessarily contains the name it defines.
    """
    sanctioned: set[tuple[str, str]] = set()
    for filename, source in sources.items():
        if "FUZZ" not in source:
            continue
        tree = ast.parse(source)
        bindings, _poisoned, events, str_env, int_env, _origins = _census_bindings(tree)
        shadowed = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in ("FUZZ", "FILE_FUZZ")
        }
        dynamic = _dynamic_code_mentions(tree, _identity_bindings(tree, bindings), str_env)
        helper_imports = _helper_import_violations(tree)
        registry = bool(_registry_references(tree, _identity_bindings(tree, bindings), str_env))
        for name in ("FUZZ", "FILE_FUZZ"):
            mine = [event for event in events if event[0] == name]
            if (
                name not in shadowed
                and not registry
                and not helper_imports
                and not any(mention.startswith(f"{name}:") for mention in dynamic)
                and not any(event[0] == "*" for event in events)
                and len(mine) == 1
                and mine[0][2]
                and isinstance(mine[0][1], ast.Call)
                and _resolve(mine[0][1].func, bindings, str_env) == "conventions.property_settings"
                and not _profile_call_violations(mine[0][1], bindings, str_env, int_env)
            ):
                sanctioned.add((filename, name))
    return frozenset(sanctioned)


def _registry_references(
    tree: ast.Module, bindings: dict[str, str], str_env: dict[str, str]
) -> list[str]:
    """BH21-12/BH22-14: any reference to the profile registry.

    Selection off the settings class/subclass (attrgetter, vars,
    __dict__, methodcaller, getattr alias) resolves to the same
    origin as ``settings.register_profile``; every resolved or
    unbound registry reference is a violation.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.expr):
            continue
        origin = _resolve(node, bindings, str_env)
        if origin in {f"hypothesis.{name}" for name in _PROFILE_REGISTRY} or (
            origin is not None
            and origin.startswith("unbound:")
            and origin.removeprefix("unbound:") in _PROFILE_REGISTRY
        ):
            found.append(f"{origin}: profile registry reference is forbidden")
    return sorted(set(found))


def _identity_bindings(tree: ast.Module, bindings: dict[str, str]) -> dict[str, str]:
    """Bindings plus flow-insensitive identity aliases (BH22-13/23-8).

    A function-local ``e = exec`` never reaches the module binding
    events, so identity aliases are collected from every scope and
    every binding form: assignment/walrus/tuple, annotated
    assignment, parameter defaults (``def f(e=exec)``), ``for`` /
    comprehension / ``with`` targets, ``match`` captures, container
    slots (``D = {'e': exec}; D['e']``) and ``type()`` class
    attributes. Origins carried: builtin/operator/FunctionType,
    module origins (``b = importlib.import_module('builtins')``),
    hypothesis/conventions members, sanctioned/applied profiles.
    A name already bound to a different origin is left alone (the
    module accounting owns it).
    """
    merged = dict(bindings)

    def pairs_of(node: ast.AST) -> list[tuple[str, ast.expr]]:
        pairs: list[tuple[str, ast.expr]] = []
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    pairs.append((target.id, node.value))
                    pairs.extend(
                        (slot, element)
                        for slot, element in _container_slots(target.id, node.value, {})
                    )
                    if (
                        isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name)
                        and node.value.func.id == "type"
                        and len(node.value.args) >= 3
                        and isinstance(node.value.args[2], ast.Dict)
                    ):
                        for key, element in zip(
                            node.value.args[2].keys,
                            node.value.args[2].values,
                            strict=True,
                        ):
                            name = _const_str(key) if key is not None else None
                            if name is not None:
                                pairs.append((f"{target.id}.{name}", element))
                elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(
                    node.value, (ast.Tuple, ast.List)
                ):
                    for element, value in zip(target.elts, node.value.elts, strict=False):
                        if isinstance(element, ast.Name):
                            pairs.append((element.id, value))
                else:
                    path = _slot_path(target)
                    if path is not None:
                        pairs.append((path, node.value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name):
                pairs.append((node.target.id, node.value))
                pairs.extend(
                    (slot, element)
                    for slot, element in _container_slots(node.target.id, node.value, {})
                )
            else:
                path = _slot_path(node.target)
                if path is not None:
                    pairs.append((path, node.value))
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            pairs.append((node.target.id, node.value))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            arguments = node.args
            positional = [*arguments.posonlyargs, *arguments.args]
            defaults = [None] * (len(positional) - len(arguments.defaults)) + list(
                arguments.defaults
            )
            for argument, default in zip(positional, defaults, strict=True):
                if default is not None:
                    pairs.append((argument.arg, default))
            for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True):
                if default is not None:
                    pairs.append((argument.arg, default))
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            if isinstance(node.target, ast.Name):
                if isinstance(node.iter, (ast.List, ast.Tuple, ast.Set)):
                    pairs.extend((node.target.id, element) for element in node.iter.elts)
                else:
                    pairs.append((node.target.id, node.iter))
            elif isinstance(node.target, (ast.Tuple, ast.List)) and isinstance(
                node.iter, (ast.List, ast.Tuple)
            ):
                for element, value in zip(node.target.elts, node.iter.elts, strict=False):
                    if isinstance(element, ast.Name):
                        pairs.append((element.id, value))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda):
            # BH24-6: (lambda b: b.exec)(__builtins__) binds b.
            positional = [*node.func.args.posonlyargs, *node.func.args.args]
            for argument, value in zip(positional, node.args, strict=False):
                pairs.append((argument.arg, value))
        elif isinstance(node, ast.Match):
            for case in node.cases:
                pairs.extend((name, node.subject) for name in _capture_names(case.pattern))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None and isinstance(item.optional_vars, ast.Name):
                    pairs.append((item.optional_vars.id, item.context_expr))
        return pairs

    # Precompute once: re-walking the tree per fixpoint round is
    # quadratic on the suite's largest modules.
    _all_nodes = list(ast.walk(tree))
    _pairs = [pair for node in _all_nodes for pair in pairs_of(node)]
    _class_defs = [node for node in _all_nodes if isinstance(node, ast.ClassDef)]
    _returns: list[tuple[str, ast.expr]] = []
    for node in _all_nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, ast.Return) and child.value is not None:
                    _returns.append((node.name, child.value))
    for _ in range(6):
        changed = False
        for name, value in _pairs:
            origin = _module_origin(value, merged) or _resolve(value, merged)
            if origin is None and isinstance(value, (ast.IfExp, ast.BoolOp)):
                # BH23-15: ga = b['getattr'] if cond else b.getattr
                branches = (
                    [value.body, value.orelse]
                    if isinstance(value, ast.IfExp)
                    else list(value.values)
                )
                found = {
                    _module_origin(branch, merged) or _resolve(branch, merged)
                    for branch in branches
                }
                found.discard(None)
                if len(found) == 1:
                    origin = found.pop()
            if isinstance(value, ast.Call) and origin in (
                "hypothesis.given",
                "unbound:given",
            ):
                origin = f"applied:{origin}"
            if (
                origin is not None
                and (
                    origin.startswith(
                        (
                            "builtin.",
                            "operator.",
                            "types.FunctionType",
                            "module.",
                            "hypothesis.",
                            "conventions.",
                            "applied:",
                            "selector:",
                            "importlib.",
                        )
                    )
                    or origin == "sanctioned.fuzz"
                )
                and merged.get(name) != origin
                and name not in bindings
            ):
                merged[name] = origin
                changed = True
        # BH24-6: class-body slots, subclass inheritance, and
        # helper returns carry identity like plain assignments:
        # class C: e = field(default=exec) / class D(C): D.e /
        # def make(e=exec): return e; make() is exec.
        for node in _class_defs:
            for statement in node.body:
                targets: list[ast.expr] = []
                value: ast.expr | None = None
                if isinstance(statement, ast.Assign):
                    targets, value = list(statement.targets), statement.value
                elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                    targets, value = [statement.target], statement.value
                for target in targets:
                    if isinstance(target, ast.Name) and value is not None:
                        origin = _module_origin(value, merged) or _resolve(value, merged)
                        slot = f"{node.name}.{target.id}"
                        if origin is not None and merged.get(slot) != origin:
                            merged[slot] = origin
                            changed = True
            for base in node.bases:
                if isinstance(base, ast.Name):
                    for key, origin in list(merged.items()):
                        if key.startswith(f"{base.id}."):
                            slot = f"{node.name}.{key[len(base.id) + 1 :]}"
                            if merged.get(slot) != origin:
                                merged[slot] = origin
                                changed = True
        for _func_name, _return_value in _returns:
            origin = _module_origin(_return_value, merged) or _resolve(_return_value, merged)
            if (
                origin is not None
                and origin.startswith(
                    ("builtin.", "operator.", "module.", "hypothesis.", "selector:")
                )
                and merged.get(_func_name) != origin
                and _func_name not in bindings
            ):
                merged[_func_name] = origin
                changed = True
        if not changed:
            break
    return merged


def _third_order_violations(
    tree: ast.Module,
    bindings: dict[str, str],
    identity: dict[str, str],
    str_env: dict[str, str],
) -> tuple[list[str], int]:
    """BH25-6: third-order extraction/selector/return carriage.

    The BH24-6 closure bound the named extraction verbs; their
    sibling verbs one step further out (``[exec].pop()``,
    ``itemgetter(0)([exec])``, ``next(map(id, [exec]))``,
    selector-in-container, ``operator.call``, dict-access verbs,
    lambda/helper/property return carriage, dict-alias settings
    mutation) remained census-clean while running unprofiled.
    This layer is a closure rule, not a verb list: any callee
    expression that is not a plain name/attribute and whose
    subtree mentions a tracked origin -- by identity resolution,
    selector construction, tracked-name string selection through
    a dict-access verb, or a local callable whose return carries
    one -- is refused, because no extraction spelling can launder
    the identity it carries. Direct sanctioned forms (plain
    ``given(...)``, ``property_settings(...)`` and its partial)
    are judged by the main census and skipped here.
    """
    violations: list[str] = []
    applied_extra = 0
    tracked_strings = _TRACKED | _PROFILE_REGISTRY | _BUILTINS | {"__builtins__"}

    def origin_of(node: ast.expr) -> str | None:
        return _resolve(node, identity, str_env) or _resolve(node, bindings, str_env)

    def dangerous_origin(origin: str | None) -> bool:
        if origin is None:
            return False
        if origin.startswith("selector:"):
            payload = origin.split(":", 2)[2]
            return (
                payload in tracked_strings
                or payload == "*"
                or payload.startswith(
                    ("module.builtins", "module.hypothesis", "module.conventions")
                )
            )
        return (
            origin
            in (
                "hypothesis.given",
                "hypothesis.settings",
                "conventions.property_settings",
                "conventions.nonempty_glob",
                "conventions.nonempty_rglob",
            )
            or origin in ("builtin.exec", "builtin.eval", "builtin.compile")
            or origin.startswith(("applied:", "unbound:", "hypothesis.register", "hypothesis.load"))
        )

    # Local callable return carriage: defs, assigned lambdas,
    # properties, descriptors, metaclass __getattr__.
    func_returns: dict[str, list[ast.expr]] = {}
    func_params: dict[str, list[str]] = {}
    property_names: set[str] = set()
    descriptor_classes: set[str] = set()
    descriptor_attrs: set[str] = set()
    metaclass_classes: set[str] = set()

    def own_returns(definition: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.expr]:
        found: list[ast.expr] = []

        def visit(node: ast.AST) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
                ):
                    continue
                if isinstance(child, ast.Return) and child.value is not None:
                    found.append(child.value)
                visit(child)

        visit(definition)
        return found

    def params_of(args: ast.arguments) -> list[str]:
        return [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_returns.setdefault(node.name, []).extend(own_returns(node))
            func_params.setdefault(node.name, params_of(node.args))
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    func_returns.setdefault(target.id, []).append(node.value.body)
                    func_params.setdefault(target.id, params_of(node.value.args))
    # Second pass: class-shaped carriage needs mention checks,
    # defined below; collect candidates first.
    class_defs = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

    def mention(expr: ast.expr, depth: int = 0) -> str | None:
        """Tracked origin mentioned anywhere in an expression."""
        if depth > 6:
            return None
        for sub in ast.walk(expr):
            if isinstance(sub, ast.expr):
                origin = origin_of(sub)
                if dangerous_origin(origin):
                    return origin
                selector = _selector_origin(sub, identity, str_env) or _selector_origin(
                    sub, bindings, str_env
                )
                # itemgetter(0) is a plain extraction verb; it is
                # dangerous only through what it extracts, which
                # the walk sees separately.
                int_selector = (
                    isinstance(sub, ast.Call)
                    and bool(sub.args)
                    and isinstance(sub.args[0], ast.Constant)
                    and isinstance(sub.args[0].value, int)
                )
                if dangerous_origin(selector) and not int_selector:
                    return selector
            if isinstance(sub, ast.Attribute):
                if sub.attr in property_names or sub.attr in descriptor_attrs:
                    return f"attribute:{sub.attr}"
                if isinstance(sub.value, ast.Name) and sub.value.id in metaclass_classes:
                    return f"metaclass:{sub.value.id}.{sub.attr}"
                if (
                    sub.attr == "__get__"
                    and isinstance(sub.value, ast.Call)
                    and isinstance(sub.value.func, ast.Name)
                    and sub.value.func.id in descriptor_classes
                ):
                    return f"descriptor:{sub.value.func.id}"
            if isinstance(sub, ast.Subscript):
                key = _const_str(sub.slice, str_env)
                base = sub.value
                if key in tracked_strings and (
                    (isinstance(base, ast.Attribute) and base.attr in ("__globals__", "__dict__"))
                    or (
                        isinstance(base, ast.Call)
                        and isinstance(base.func, ast.Name)
                        and base.func.id in ("globals", "vars")
                    )
                    or (isinstance(base, ast.Name) and base.id == "__builtins__")
                    or any(
                        (
                            isinstance(inner, ast.Name)
                            and inner.id in ("globals", "vars", "__builtins__")
                        )
                        or (isinstance(inner, ast.Attribute) and inner.attr == "__globals__")
                        for inner in ast.walk(base)
                    )
                ):
                    return f"selection:{key}"
            if isinstance(sub, ast.Call):
                func = sub.func
                verb = None
                if isinstance(func, ast.Attribute):
                    verb = func.attr
                elif isinstance(func, ast.Name):
                    verb = func.id
                if verb in ("get", "__getitem__", "pop", "popitem", "getitem", "setitem", "call"):
                    for argument in sub.args:
                        key = _const_str(argument, str_env)
                        if key in tracked_strings:
                            return f"selection:{key}"
                    # dict.get(globals(), k) / getattr(globals(),
                    # 'get')(k): the dict-access verb itself is
                    # selected off a globals/vars dict.
                    if verb == "get" and isinstance(func, ast.Attribute):
                        base = func.value
                        if isinstance(base, ast.Name) and base.id == "dict":
                            for argument in sub.args:
                                key = _const_str(argument, str_env)
                                if key in tracked_strings:
                                    return f"selection:{key}"
                if verb in ("values", "items", "keys") and isinstance(func, ast.Attribute):
                    base = func.value
                    if isinstance(base, ast.Attribute) and base.attr == "modules":
                        return "selection:sys.modules"
                # Return carriage through a local callable.
                if isinstance(func, ast.Name) and func.id in func_returns:
                    params = func_params.get(func.id, [])
                    for returned in func_returns[func.id]:
                        if isinstance(returned, ast.Name) and returned.id in params:
                            index = params.index(returned.id)
                            if index < len(sub.args):
                                carried = mention(sub.args[index], depth + 1)
                                if carried is not None:
                                    return carried
                        else:
                            carried = mention(returned, depth + 1)
                            if carried is not None:
                                return carried
        return None

    for class_def in class_defs:
        for item in class_def.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decorators = {
                    decorator.id
                    for decorator in item.decorator_list
                    if isinstance(decorator, ast.Name)
                }
                returns = own_returns(item)
                if "property" in decorators and any(mention(ret) for ret in returns):
                    property_names.add(item.name)
                if item.name == "__get__" and any(mention(ret) for ret in returns):
                    descriptor_classes.add(class_def.name)
                if item.name == "__getattr__":
                    metaclass_candidate = any(mention(ret) for ret in returns)
                    if metaclass_candidate:
                        for other in class_defs:
                            for keyword in other.keywords:
                                if (
                                    keyword.arg == "metaclass"
                                    and isinstance(keyword.value, ast.Name)
                                    and keyword.value.id == class_def.name
                                ):
                                    metaclass_classes.add(other.name)
            elif (
                isinstance(item, ast.Assign)
                and isinstance(item.value, ast.Call)
                and isinstance(item.value.func, ast.Name)
                and item.value.func.id in descriptor_classes
            ):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        descriptor_attrs.add(target.id)

    def applied_given_mention(expr: ast.expr) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call) and origin_of(sub.func) in (
                "hypothesis.given",
                "unbound:given",
            ):
                return True
            if (
                isinstance(sub, ast.Call)
                and origin_of(sub.func) == "functools.partial"
                and sub.args
                and origin_of(sub.args[0]) in ("hypothesis.given", "unbound:given")
            ):
                return True
            if isinstance(sub, ast.expr) and (origin_of(sub) or "").startswith("applied:"):
                return True
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # operator.call(tracked, ...) / call(applied_given, f):
        # the tracked callable rides in the argument, not the
        # callee spelling.
        verb = (
            func.attr
            if isinstance(func, ast.Attribute)
            else func.id
            if isinstance(func, ast.Name)
            else None
        )
        if verb == "call" and node.args:
            carried = mention(node.args[0])
            if carried is not None:
                if applied_given_mention(node.args[0]):
                    applied_extra += 1
                    violations.append(
                        f"line {node.lineno}: applied given(...) without the shared profile"
                    )
                else:
                    violations.append(
                        f"line {node.lineno}: extraction of {carried} may rebind a tracked name"
                    )
                continue
        if isinstance(func, (ast.Name, ast.Attribute)):
            # Plain callee: judged by the main census, except
            # property/descriptor/metaclass attribute carriage.
            if isinstance(func, ast.Attribute) and (
                func.attr in property_names
                or func.attr in descriptor_attrs
                or (isinstance(func.value, ast.Name) and func.value.id in metaclass_classes)
            ):
                violations.append(
                    f"line {node.lineno}: extraction of attribute:{func.attr} "
                    "may rebind a tracked name"
                )
            elif isinstance(func, ast.Attribute) and (
                func.attr in ("__call__", "__get__") or func.attr in tracked_strings
            ):
                # given(x=1).__call__(f); extraction(...).exec(...)
                carried = mention(func.value)
                if carried is not None or applied_given_mention(func):
                    if applied_given_mention(func):
                        applied_extra += 1
                        violations.append(
                            f"line {node.lineno}: applied given(...) without the shared profile"
                        )
                    else:
                        violations.append(
                            f"line {node.lineno}: extraction of {carried} may rebind a tracked name"
                        )
            continue
        # Sanctioned profile construction/application, and the
        # direct applied-given form the main census counts and
        # profile-judges itself.
        if origin_of(func) == "conventions.property_settings":
            continue
        if isinstance(func, ast.Call) and origin_of(func.func) in (
            "hypothesis.given",
            "unbound:given",
        ):
            continue
        if any(
            isinstance(candidate, ast.Call)
            and origin_of(candidate.func) in ("hypothesis.given", "unbound:given")
            for candidate in (_extraction_elements(func) or [])
        ):
            continue
        if (
            isinstance(func, ast.Call)
            and origin_of(func.func) == "functools.partial"
            and func.args
            and origin_of(func.args[0]) == "conventions.property_settings"
        ):
            continue
        carried = mention(func)
        if carried is None:
            continue
        if applied_given_mention(func):
            applied_extra += 1
            violations.append(f"line {node.lineno}: applied given(...) without the shared profile")
        else:
            violations.append(
                f"line {node.lineno}: extraction of {carried} may rebind a tracked name"
            )

    # Settings mutation through a dict alias / operator verbs.
    def is_profile_expr(expr: ast.expr) -> bool:
        if isinstance(expr, ast.Name) and expr.id in ("FUZZ", "FILE_FUZZ"):
            return True
        return origin_of(expr) in (
            "sanctioned.fuzz",
            "conventions.property_settings",
            "hypothesis.settings",
            "subclass:hypothesis.settings",
        )

    def is_profile_dict(expr: ast.expr) -> bool:
        if isinstance(expr, ast.Call) and expr.args:
            return _callable_is(expr.func, identity, str_env, "builtin.vars") and is_profile_expr(
                expr.args[0]
            )
        if isinstance(expr, ast.Attribute) and expr.attr == "__dict__":
            return is_profile_expr(expr.value)
        if isinstance(expr, ast.Call) and len(expr.args) >= 2:
            return _const_str(expr.args[1], str_env) == "__dict__" and is_profile_expr(expr.args[0])
        return False

    dict_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and is_profile_dict(node.value):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    dict_aliases.add(target.id)
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.Delete)):
            targets = [node.target] if not isinstance(node, ast.Delete) else list(node.targets)
        for target in targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and (target.value.id in dict_aliases)
            ):
                violations.append(
                    "profile settings object mutated after construction through a dict alias"
                )
            if (
                isinstance(node, ast.AugAssign)
                and isinstance(target, ast.Name)
                and (target.id in dict_aliases)
            ):
                violations.append(
                    "profile settings object mutated after construction through a dict alias"
                )
        if isinstance(node, ast.Call):
            func = node.func
            verb = (
                func.attr
                if isinstance(func, ast.Attribute)
                else func.id
                if isinstance(func, ast.Name)
                else None
            )
            if (
                verb == "setitem"
                and node.args
                and (
                    is_profile_dict(node.args[0])
                    or (isinstance(node.args[0], ast.Name) and node.args[0].id in dict_aliases)
                )
            ):
                violations.append("setitem: profile settings object mutated after construction")
            if (
                verb == "update"
                and isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id in dict_aliases
            ):
                violations.append(
                    "profile settings object mutated after construction through a dict alias"
                )
            # methodcaller('update', {...})(vars(FUZZ))
            if (
                isinstance(func, ast.Call)
                and _callable_is(func.func, identity, str_env, "operator.methodcaller")
                and func.args
                and _const_str(func.args[0], str_env) == "update"
                and node.args
                and (
                    is_profile_dict(node.args[0])
                    or (isinstance(node.args[0], ast.Name) and node.args[0].id in dict_aliases)
                )
            ):
                violations.append(
                    "methodcaller update: profile settings object mutated after construction"
                )
    return violations, applied_extra


def _hypothesis_census(
    tree: ast.Module,
    sanctioned_fuzz: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[list[str], int]:
    """(violations, resolved @given count) for one parsed module."""
    bindings, poisoned, events, str_env, int_env, origins_map = _census_bindings(tree)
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
    identity = _identity_bindings(tree, bindings)
    _third, _applied_extra = _third_order_violations(tree, bindings, identity, str_env)
    violations.extend(_third)
    violations.extend(_dynamic_code_mentions(tree, identity, str_env))
    violations.extend(_helper_import_violations(tree))
    violations.extend(_registry_references(tree, identity, str_env))
    # Tracked-name rebinding and module-member writes.
    for name, _value, _plain, _kind in events:
        if name == "*":
            violations.append("dynamic write may rebind a tracked name")
        elif name.startswith("@"):
            member = name[1:]
            if member in _TRACKED or member in _PROFILE_REGISTRY:
                violations.append(f"{member}: rebound through a dynamic base")
        elif "." in name:
            base, _, member = name.partition(".")
            if member in _TRACKED and bindings.get(base, "").startswith("module."):
                violations.append(f"{member}: rebound on its home module")
        elif name in _TRACKED and name not in ("FUZZ", "FILE_FUZZ"):
            violations.append(f"{name}: rebound at module level")
    for name in ("FUZZ", "FILE_FUZZ"):
        mine = [event for event in events if event[0] == name]
        sanctioned = (
            len(mine) == 1
            and mine[0][2]
            and isinstance(mine[0][1], ast.Call)
            and _resolve(mine[0][1].func, bindings, str_env) == "conventions.property_settings"
            and not _profile_call_violations(mine[0][1], bindings, str_env, int_env)
        )
        if mine and not sanctioned:
            violations.append(f"{name}: redefined not via property_settings")
    # BH23-15: mutating a built settings object (or the profile
    # factory's defaults) after registration voids the profile
    # without touching any decorator: FUZZ.__dict__['_derandomize']
    # is live even though direct attribute assignment raises.
    _settings_slots = frozenset(
        {
            "_derandomize",
            "_max_examples",
            "_deadline",
            "derandomize",
            "max_examples",
            "deadline",
            "__defaults__",
            "__kwdefaults__",
        }
    )

    def _is_profile_base(expr: ast.expr) -> bool:
        if isinstance(expr, ast.Name) and expr.id in ("FUZZ", "FILE_FUZZ"):
            return True
        return _resolve(expr, identity, str_env) in (
            "sanctioned.fuzz",
            "conventions.property_settings",
            "hypothesis.settings",
            "subclass:hypothesis.settings",
        )

    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = list(node.targets)
        for target in targets:
            base: ast.expr | None = None
            slot: str | None = None
            if isinstance(target, ast.Attribute):
                base, slot = target.value, target.attr
                if isinstance(base, ast.Attribute) and base.attr == "__dict__":
                    base = base.value
            elif isinstance(target, ast.Subscript):
                slot = _const_str(target.slice, str_env)
                inner = target.value
                if isinstance(inner, ast.Attribute) and inner.attr == "__dict__":
                    base = inner.value
                elif (
                    isinstance(inner, ast.Call)
                    and _callable_is(inner.func, identity, str_env, "builtin.vars")
                    and inner.args
                ) or (
                    # BH24-6: getattr(FUZZ, '__dict__')['_derandomize']
                    # and object.__getattribute__(FUZZ, '__dict__')[...]
                    isinstance(inner, ast.Call)
                    and len(inner.args) >= 2
                    and _const_str(inner.args[1], str_env) == "__dict__"
                    and (
                        _callable_is(inner.func, identity, str_env, "builtin.getattr")
                        or (
                            isinstance(inner.func, ast.Attribute)
                            and inner.func.attr == "__getattribute__"
                        )
                    )
                ):
                    base = inner.args[0]
            if base is not None and slot in _settings_slots and _is_profile_base(base):
                violations.append(f"{slot}: profile settings object mutated after construction")
        if isinstance(node, ast.Call) and len(node.args) >= 3:
            if _resolve(node.func, identity, str_env) == "builtin.setattr" and (
                _const_str(node.args[1], str_env) in _settings_slots
                and _is_profile_base(node.args[0])
            ):
                violations.append("setattr: profile settings object mutated after construction")
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "__setattr__"
                and _const_str(node.args[1], str_env) in _settings_slots
                and _is_profile_base(node.args[0])
            ):
                violations.append("__setattr__: profile settings object mutated after construction")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and (
                (
                    isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "__dict__"
                    and _is_profile_base(node.func.value.value)
                )
                or (
                    # BH24-6: getattr(FUZZ, '__dict__').update(...)
                    isinstance(node.func.value, ast.Call)
                    and len(node.func.value.args) >= 2
                    and _const_str(node.func.value.args[1], str_env) == "__dict__"
                    and _is_profile_base(node.func.value.args[0])
                )
            )
        ):
            violations.append("__dict__.update: profile settings object mutated after construction")
    # Profile-call floor/suppression at every resolved call site,
    # including partial bindings (BH21-12).
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        origin = _resolve(node.func, bindings, str_env)
        # BH23-15: call-selected property_settings
        # (getattr(conv, 'property_settings')(1)) is judged by the
        # floor like the direct spelling; only an application of
        # an already-built profile (property_settings(50)(f),
        # partial(property_settings, 50)(f)) is exempt here, and
        # its inner call is judged on its own node.
        applied_profile = isinstance(node.func, ast.Call) and (
            _resolve(node.func.func, bindings, str_env) == "conventions.property_settings"
            or (
                _resolve(node.func.func, bindings, str_env) == "functools.partial"
                and bool(node.func.args)
                and _resolve(node.func.args[0], bindings, str_env)
                == "conventions.property_settings"
            )
        )
        direct = origin == "conventions.property_settings" and not applied_profile
        partial = (
            origin == "functools.partial"
            and bool(node.args)
            and _resolve(node.args[0], bindings, str_env) == "conventions.property_settings"
        )
        if direct or partial:
            violations.extend(_profile_call_violations(node, bindings, str_env, int_env))
        if origin is not None and origin.startswith("unbound:"):
            member = origin.removeprefix("unbound:")
            if member in _CONVENTIONS:
                violations.append(f"{member}: called through an unresolved binding")
        if origin is not None and origin.startswith("poisoned:"):
            violations.append(
                f"{origin.removeprefix('poisoned:')}: called through a poisoned binding"
            )
    given = 0
    decorator_ids: set[int] = set()
    scoped_functions: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, tuple[str, ...]]] = []

    def collect(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                collect(child, (*scope, ".".join((*scope, child.name)) if scope else child.name))
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scoped_functions.append((child, scope))
                collect(child, scope)
            else:
                collect(child, scope)

    collect(tree, ())
    for node, scope in scoped_functions:
        decorator_ids.update(id(decorator) for decorator in node.decorator_list)
        origins = [
            _resolve(decorator, bindings, str_env, scope) for decorator in node.decorator_list
        ]
        if "hypothesis.settings" in origins or "unbound:settings" in origins:
            violations.append(f"{node.name}: bare @settings decorator")
        if any(origin is not None and origin.startswith("poisoned:") for origin in origins):
            violations.append(f"{node.name}: decorator through a poisoned binding")
        if not any(
            origin
            in (
                "hypothesis.given",
                "unbound:given",
                "applied:hypothesis.given",
                "applied:unbound:given",
            )
            for origin in origins
        ):
            poisoned_given = any(
                origin is not None
                and origin.startswith("poisoned:")
                and origins_map.get(origin.removeprefix("poisoned:"), set())
                & {"hypothesis.given", "unbound:given"}
                for origin in origins
            )
            if not poisoned_given:
                continue
        given += 1
        profiled = "sanctioned.fuzz" in origins or any(
            isinstance(candidate, ast.Call)
            and _resolve(candidate, bindings, str_env, scope) == "conventions.property_settings"
            for decorator in node.decorator_list
            for candidate in [decorator, *(_extraction_elements(decorator) or [])]
        )
        if not profiled:
            for origin in origins:
                if origin is not None and origin.startswith("imported_fuzz:"):
                    home, _, name = origin.removeprefix("imported_fuzz:").rpartition(".")
                    if (f"{home}.py", name) in sanctioned_fuzz:
                        profiled = True
        if not profiled:
            violations.append(f"{node.name}: @given without the shared profile")
    # Applied form anywhere (BH21-11): ``given(...)(f)`` in a
    # return, list, dict, setattr argument or factory body creates
    # a property test with no decorator list to census; count and
    # judge it the same way. Decorator-position applied forms are
    # already counted above.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or id(node) in decorator_ids:
            continue
        # BH23-8: two-step applied given (g = given(x=1); g(f) and
        # p = partial(given, x=1); p(f)) counts like given(...)(f).
        # BH24-6: applied given through a container/conditional --
        # [given(x=1)][0](f), {'g': given(x=1)}['g'](f).
        candidates = [node.func, *(_extraction_elements(node.func) or [])]
        applied = _resolve(node.func, identity, str_env) in (
            "applied:hypothesis.given",
            "applied:unbound:given",
        ) or any(
            isinstance(candidate, ast.Call)
            and _resolve(candidate.func, bindings, str_env) in ("hypothesis.given", "unbound:given")
            for candidate in candidates
        )
        if not applied:
            continue
        given += 1
        inner = node.args[0] if node.args else None
        profiled = inner is not None and (
            _resolve(inner, bindings, str_env) == "sanctioned.fuzz"
            or (
                isinstance(inner, ast.Call)
                and _resolve(inner, bindings, str_env) == "conventions.property_settings"
            )
        )
        if not profiled:
            violations.append(f"line {node.lineno}: applied given(...) without the shared profile")
    return violations, given + _applied_extra


def _hypothesis_violations(
    source: str,
    sanctioned_fuzz: frozenset[tuple[str, str]] = frozenset(),
) -> list[str]:
    """Return convention violations in one module's source."""
    return _hypothesis_census(ast.parse(source), sanctioned_fuzz)[0]


def _direct_collections(source: str) -> list[tuple[str, str, str | None]]:
    """(kind, enclosing qualname, pattern) per direct collection call.

    Kinds as before, resolved through the BH21-11 binding-event
    model: match/tuple/for/walrus/with alias creation, container
    and class-attribute storage, ``partial``/``methodcaller``/
    ``attrgetter`` selection, ``__import__``/``importlib`` (any
    module-name expression) and ``sys.modules`` access, and
    non-constant ``getattr`` on a path-shaped base all resolve to
    the collection kind. A sanctioned ``nonempty_glob``/
    ``nonempty_rglob`` name rebound to anything else is poisoned
    and its calls flag; a local helper returning only an empty
    literal and iterated at the call site flags as
    ``empty-helper`` (the vacuous-loop shape the convention
    exists to refuse).
    """
    tree = ast.parse(source)
    # BH22-13: getattr/exec identity through simple aliases.
    _alias_names: dict[str, set[str]] = {
        "getattr": {"getattr"},
        "exec": {"exec", "eval"},
    }
    for _ in range(4):
        for _node in ast.walk(tree):
            if isinstance(_node, ast.Assign) and isinstance(_node.value, ast.Name):
                for _names in _alias_names.values():
                    if _node.value.id in _names:
                        for _target in _node.targets:
                            if isinstance(_target, ast.Name):
                                _names.add(_target.id)
    # BH23-8: identity aliases in every binding form (parameter
    # default ga=getattr, local container, match capture, ...)
    # join the alias sets, not only plain assignment.
    for _name, _origin in _identity_bindings(tree, {}).items():
        if "." in _name:
            continue
        if _origin == "builtin.getattr":
            _alias_names["getattr"].add(_name)
        elif _origin in ("builtin.exec", "builtin.eval"):
            _alias_names["exec"].add(_name)
    module_aliases: dict[str, str] = {}
    function_kinds: dict[str, str] = {}
    sanctioned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("os", "glob"):
                    module_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("os", "glob"):
                names = ("listdir", "scandir", "walk") if node.module == "os" else ("glob", "iglob")
                for alias in node.names:
                    if alias.name == "*":
                        for name in names:
                            function_kinds[name] = f"{node.module}.{name}"
                    elif alias.name in names:
                        function_kinds[alias.asname or alias.name] = f"{node.module}.{alias.name}"
            elif node.module in ("tests._test_conventions", "_test_conventions"):
                for alias in node.names:
                    if alias.name in ("nonempty_glob", "nonempty_rglob"):
                        sanctioned.add(alias.asname or alias.name)

    # BH24-6: stored selectors and importlib alias identity.
    _identity = _identity_bindings(tree, _module_bindings(tree))
    _selector_defs: dict[str, tuple[str, ast.expr | None]] = {}
    for _node in ast.walk(tree):
        if isinstance(_node, ast.Assign) and isinstance(_node.value, ast.Call):
            _value = _node.value
            for _target in _node.targets:
                if not isinstance(_target, ast.Name):
                    continue
                if (
                    isinstance(_value.func, ast.Name)
                    and _value.func.id in ("attrgetter", "itemgetter", "methodcaller")
                    and _value.args
                ):
                    _selector_defs[_target.id] = ("name", _value.args[0])
                elif (
                    isinstance(_value.func, ast.Name)
                    and _value.func.id == "partial"
                    and len(_value.args) == 2
                    and isinstance(_value.args[0], ast.Name)
                    and _value.args[0].id in _alias_names["getattr"]
                ):
                    _selector_defs[_target.id] = ("partial-getattr", _value.args[1])

    def module_of(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return module_aliases.get(node.id)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "modules"
        ):
            name = _const_str(node.slice)
            return name if name in ("os", "glob") else "unknown"
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if (
                isinstance(func, ast.Name)
                and (
                    func.id in ("import_module", "__import__")
                    or _identity.get(func.id) == "importlib.import_module"
                )
            ) or (isinstance(func, ast.Attribute) and func.attr == "import_module"):
                name = _const_str(node.args[0])
                return name if name in ("os", "glob") else "unknown"
            # BH24-6: sys.modules.get('os') / extraction of a module.
            if isinstance(func, ast.Attribute) and func.attr == "get":
                base = func.value
                if isinstance(base, ast.Attribute) and base.attr == "modules":
                    name = _const_str(node.args[0])
                    return name if name in ("os", "glob") else "unknown"
        elements = _extraction_elements(node)
        if elements:
            modules = {module_of(element) for element in elements}
            modules.discard(None)
            if len(modules) == 1:
                return modules.pop()
        return None

    def is_builtin_expr(node: ast.expr, name: str) -> bool:
        """BH23-8: __builtins__-selected builtin spellings."""
        if isinstance(node, ast.Name):
            return node.id in _alias_names.get(name, {name})
        if isinstance(node, ast.Attribute):
            return (
                node.attr == name
                and isinstance(node.value, ast.Name)
                and node.value.id == "__builtins__"
            )
        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "__builtins__"
                and _const_str(node.slice) == name
            ):
                return True
            # BH24-6: globals()['getattr'] / vars()['getattr']
            return (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in ("globals", "vars")
                and _const_str(node.slice) == name
            )
        if (
            isinstance(node, ast.Call)
            and len(node.args) >= 2
            and is_builtin_expr(node.func, "getattr")
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "__builtins__"
            and _const_str(node.args[1]) == name
        ):
            return True
        # BH24-6: globals().get('getattr'), extraction of a builtin.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
            and _const_str(node.args[0]) == name
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id in ("globals", "vars")
        ):
            return True
        elements = _extraction_elements(node)
        if elements:
            return any(is_builtin_expr(element, name) for element in elements)
        return False

    def kind_of(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return function_kinds.get(node.id)
        # BH24-6: extraction -- next(iter([ROOT.glob])), [ROOT.glob][0]
        # is handled by the subscript arm; a bare extraction call
        # yields its element's kind.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id
            in (
                "next",
                "min",
                "max",
            )
        ):
            elements = _extraction_elements(node)
            if elements:
                kinds = {kind_of(element) for element in elements}
                kinds.discard(None)
                if len(kinds) == 1:
                    return kinds.pop()
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                stored = function_kinds.get(f"{node.value.id}.{node.attr}")
                if stored is not None:
                    return stored
            module = module_of(node.value)
            if module == "glob" and node.attr in ("glob", "iglob"):
                return f"glob.{node.attr}"
            if module in ("os", "unknown") and node.attr in ("listdir", "scandir", "walk"):
                return f"os.{node.attr}"
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr in ("listdir", "scandir", "walk")
            ):
                return f"os.{node.attr}"
            if node.attr in ("glob", "rglob", "iterdir"):
                return node.attr
            return None
        if isinstance(node, ast.Call):
            func = node.func
            if is_builtin_expr(func, "getattr") and len(node.args) >= 2:
                name = _const_str(node.args[1])
                if name is None:
                    base = node.args[0]
                    base_name = (
                        base.id.lower()
                        if isinstance(base, ast.Name)
                        else base.attr.lower()
                        if isinstance(base, ast.Attribute)
                        else ""
                    )
                    if (
                        base_name in ("root", "repo", "path", "dir", "pkg")
                        or (base_name.endswith(("_root", "_repo", "_path", "_dir")))
                        or isinstance(base, ast.BinOp)
                    ):
                        return "dynamic-getattr"
                    return None
                module = module_of(node.args[0])
                if module in ("os", "glob", "unknown"):
                    return kind_of(ast.Attribute(value=node.args[0], attr=name, ctx=ast.Load()))
                return name if name in ("glob", "rglob", "iterdir") else None
            if isinstance(func, ast.Name) and func.id == "partial" and node.args:
                return kind_of(node.args[0])
            # BH24-6: partial(getattr, ROOT)('glob') and stored
            # selectors a = attrgetter('glob'); a(ROOT) /
            # p = partial(getattr, ROOT); p('glob').
            if isinstance(func, ast.Call) and node.args:
                inner = func
                if (
                    isinstance(inner.func, ast.Name)
                    and inner.func.id == "partial"
                    and len(inner.args) == 2
                    and isinstance(inner.args[0], ast.Name)
                    and inner.args[0].id in _alias_names["getattr"]
                ):
                    selected = _const_str(node.args[0])
                    if selected in ("glob", "rglob", "iterdir"):
                        return selected
                    if selected in ("listdir", "scandir", "walk"):
                        return f"os.{selected}"
                    return "dynamic-getattr" if selected is None else None
            if isinstance(func, ast.Name) and func.id in _selector_defs and node.args:
                selector_kind, payload = _selector_defs[func.id]
                if selector_kind == "name" and payload is not None:
                    selected = _const_str(payload)
                    if selected in ("glob", "rglob", "iterdir"):
                        return selected
                    if selected in ("listdir", "scandir", "walk"):
                        return f"os.{selected}"
                    return "dynamic-getattr" if selected is None else None
                if selector_kind == "partial-getattr":
                    selected = _const_str(node.args[0])
                    if selected in ("glob", "rglob", "iterdir"):
                        return selected
                    if selected in ("listdir", "scandir", "walk"):
                        return f"os.{selected}"
                    return "dynamic-getattr" if selected is None else None
            # BH24-6: dict .get selection -- vars(os).get('listdir'),
            # {'g': ROOT.glob}.get('g').
            if isinstance(func, ast.Attribute) and func.attr == "get" and node.args:
                selected = _const_str(node.args[0])
                base = func.value
                if isinstance(base, ast.Dict) and selected is not None:
                    for dict_key, value in zip(base.keys, base.values, strict=True):
                        if dict_key is not None and _const_str(dict_key) == selected:
                            return kind_of(value)
                dict_base: ast.expr | None = None
                if (
                    isinstance(base, ast.Call)
                    and isinstance(base.func, ast.Name)
                    and base.func.id == "vars"
                    and base.args
                ):
                    dict_base = base.args[0]
                elif isinstance(base, ast.Attribute) and base.attr == "__dict__":
                    dict_base = base.value
                if dict_base is not None and selected is not None:
                    return kind_of(ast.Attribute(value=dict_base, attr=selected, ctx=ast.Load()))
            if isinstance(func, ast.Name) and func.id == "methodcaller" and node.args:
                name = _const_str(node.args[0])
                if name in ("glob", "rglob", "iterdir"):
                    return name
                if name in ("listdir", "scandir", "walk"):
                    return f"os.{name}"
                return "dynamic-getattr" if name is None else None
            if isinstance(func, ast.Attribute) and func.attr == "partial" and node.args:
                return kind_of(node.args[0])
            if isinstance(func, ast.Call) and func.args:
                inner = func.func
                if isinstance(inner, ast.Name) and inner.id in (
                    "methodcaller",
                    "attrgetter",
                ):
                    name = _const_str(func.args[0])
                    if name in ("glob", "rglob", "iterdir", "listdir", "scandir", "walk"):
                        return name if name in ("glob", "rglob", "iterdir") else f"os.{name}"
                    if name is None:
                        return "dynamic-getattr"
            return None
        if isinstance(node, ast.Subscript):
            name = _const_str(node.slice)
            base = node.value
            if isinstance(base, ast.Name):
                key = name
                if (
                    key is None
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, int)
                ):
                    key = str(node.slice.value)
                if key is not None:
                    stored = function_kinds.get(f"{base.id}.{key}")
                    if stored is not None:
                        return stored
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
                if module in ("os", "glob", "unknown"):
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
            elements = _extraction_elements(base)
            if elements:
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                    index = node.slice.value
                    if -len(elements) <= index < len(elements):
                        return kind_of(elements[index])
                kinds = {kind_of(element) for element in elements}
                kinds.discard(None)
                if len(kinds) == 1:
                    return kinds.pop()
            return None
        return None

    events = _binding_events(tree)
    poisoned_sanctioned: set[str] = set()
    for name, _value, _plain, kind in events:
        if name in sanctioned and kind != "def":
            # Any rebind of a sanctioned helper name poisons it;
            # the import itself is not a binding event.
            poisoned_sanctioned.add(name)
    for _ in range(len(events) + 1):
        changed = False
        for name, value, _plain, kind in events:
            if value is None:
                continue
            module = module_of(value)
            if module is not None and module_aliases.get(name) != module:
                module_aliases[name] = module
                changed = True
            found_kind = kind_of(value)
            if found_kind is None and kind in ("for", "with", "match", "unpack"):
                subtree = {
                    kind_of(child) for child in ast.walk(value) if isinstance(child, ast.expr)
                }
                subtree.discard(None)
                if len(subtree) == 1:
                    found_kind = subtree.pop()
            if found_kind is not None and function_kinds.get(name) != found_kind:
                function_kinds[name] = found_kind
                changed = True
            if kind == "assign" and "." not in name:
                slots: list[tuple[str, ast.expr]] = []
                if isinstance(value, ast.Dict):
                    for key, element in zip(value.keys, value.values, strict=True):
                        key_text = _const_str(key) if key is not None else None
                        if key_text is not None:
                            slots.append((f"{name}.{key_text}", element))
                elif isinstance(value, (ast.List, ast.Tuple)):
                    slots = [
                        (f"{name}.{index}", element) for index, element in enumerate(value.elts)
                    ]
                for slot, element in slots:
                    slot_kind = kind_of(element)
                    if slot_kind is not None and function_kinds.get(slot) != slot_kind:
                        function_kinds[slot] = slot_kind
                        changed = True
        if not changed:
            break

    empty_helpers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            returns = [
                child.value
                for child in ast.walk(node)
                if isinstance(child, ast.Return) and child.value is not None
            ]
            if returns and all(
                isinstance(value, (ast.List, ast.Tuple, ast.Set, ast.Dict))
                and not getattr(value, "elts", getattr(value, "keys", []))
                for value in returns
            ):
                empty_helpers.add(node.name)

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
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                for violation in _helper_import_violations(
                    ast.Module(body=[child], type_ignores=[])
                ):
                    found.append(
                        ("helper-import", ".".join(child_qualname) or "<module>", violation)
                    )
            if isinstance(child, ast.Call):
                if is_builtin_expr(child.func, "exec") or is_builtin_expr(child.func, "eval"):
                    found.append(("dynamic-exec", ".".join(child_qualname) or "<module>", None))
                kind = kind_of(child.func)
                if kind is None:
                    # BH25-6: extraction of a bound collection
                    # method (itemgetter/map/pop/deque) and
                    # operator.call(ROOT.glob, ...) carry the
                    # same kind as the plain attribute call.
                    func = child.func
                    verb = (
                        func.attr
                        if isinstance(func, ast.Attribute)
                        else func.id
                        if isinstance(func, ast.Name)
                        else None
                    )
                    search = func
                    if verb == "call" and child.args:
                        search = child.args[0]
                    if not isinstance(func, ast.Attribute) or verb == "call":
                        for sub in ast.walk(search):
                            if isinstance(sub, ast.Attribute) and sub.attr in (
                                "glob",
                                "rglob",
                                "iterdir",
                            ):
                                kind = sub.attr
                                break
                if (
                    kind is None
                    and isinstance(child.func, ast.Name)
                    and child.func.id in poisoned_sanctioned
                ):
                    kind = "nonempty-rebound"
                if kind is not None:
                    pattern = (
                        pattern_of(child)
                        if kind in ("glob", "rglob", "glob.glob", "glob.iglob")
                        else None
                    )
                    found.append((kind, ".".join(child_qualname) or "<module>", pattern))
            if isinstance(child, (ast.For, ast.AsyncFor, ast.comprehension)):
                iterable = child.iter
                if (
                    isinstance(iterable, ast.Call)
                    and isinstance(iterable.func, ast.Name)
                    and iterable.func.id in empty_helpers
                ):
                    found.append(("empty-helper", ".".join(child_qualname) or "<module>", None))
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
        # BH22-13 scope: helpers and conftest are censused too;
        # _test_conventions is the definitions home (its shadow
        # definitions are the conventions themselves).
        paths = [
            *nonempty_glob(TESTS_DIR, "test_*.py"),
            *nonempty_glob(TESTS_DIR, "_*.py"),
        ]
        if (TESTS_DIR / "conftest.py").exists():
            paths.append(TESTS_DIR / "conftest.py")
        sources = {path.name: path.read_text(encoding="utf-8") for path in paths}
        sanctioned = _sanctioned_fuzz_definitions(sources)
        given = 0
        violations = []
        for filename, source in sorted(sources.items()):
            module_violations, module_given = _hypothesis_census(ast.parse(source), sanctioned)
            if filename == "_test_conventions.py":
                module_violations = [
                    v
                    for v in module_violations
                    if "shadow definition" not in v and "rebound at module level" not in v
                ]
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

    def test_census_wave22_identity_plants(self) -> None:
        """BH22-13/14/24: builtin identity, registry, env integrity."""
        base = (
            "from hypothesis import given, settings\n"
            "from tests._test_conventions import property_settings\n"
        )
        plants = {
            "exec alias": base + "e = exec\ne('g = given')\n@g(x=1)\ndef t(x): pass\n",
            "builtins exec": base + "import builtins\nbuiltins.exec('g = given')\n",
            "eval alias": base + "e = eval\ng = e('given')\n@g(x=1)\ndef t(x): pass\n",
            "compile FunctionType": base
            + "import types\ntypes.FunctionType(compile('g=given', '<s>', 'exec'), globals())()\n",
            "getattr alias": "import hypothesis\nga = getattr\n"
            "g = ga(hypothesis, 'given')\n@g(x=1)\ndef t(x): pass\n",
            "class body": base
            + "class T:\n    g = given\n    @g(x=1)\n    def test_a(self, x): pass\n",
            "nested class": base
            + "class A:\n    class B:\n        g = given\n@A.B.g(x=1)\ndef t(x): pass\n",
            "class alias": base + "class C:\n    g = given\nD = C\n@D.g(x=1)\ndef t(x): pass\n",
            "container chain": base
            + "D = {'a': {'g': given}}\n@D['a']['g'](x=1)\ndef t(x): pass\n",
            "helper import": base + "from tests._helper import g\n@g(x=1)\ndef t(x): pass\n",
            "registry attrgetter": base + "from operator import attrgetter\n"
            "attrgetter('register_profile')(settings)('default')\n",
            "registry vars": base + "vars(settings)['register_profile']('default')\n",
            "registry methodcaller": base + "from operator import methodcaller\n"
            "methodcaller('register_profile', 'default')(settings)\n",
            "registry subclass": base
            + "class Sub(settings): pass\nSub.register_profile('default')\n",
            "floor globals": base
            + "N = 5\nglobals()['N'] = 1\n@given(x=1)\n@property_settings(N)\ndef t(x): pass\n",
            "floor walrus": base
            + "N = 5\n(N := 1)\n@given(x=1)\n@property_settings(N)\ndef t(x): pass\n",
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                self.assertNotEqual(_hypothesis_violations(plant), [], label)
        control = base + "N = 5\n@given(x=1)\n@property_settings(N)\ndef t(x): pass\n"
        self.assertEqual(_hypothesis_violations(control), [])
        self.assertNotEqual(
            _direct_collections("ga = getattr\nlist(ga(ROOT, 'glob')('*.py'))\n"), []
        )
        self.assertNotEqual(_direct_collections("from tests._helper import collect\n"), [])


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
        # BH22-13 scope: helpers/conftest censused with the suite.
        paths = [
            *nonempty_glob(TESTS_DIR, "test_*.py"),
            *nonempty_glob(TESTS_DIR, "_*.py"),
        ]
        if (TESTS_DIR / "conftest.py").exists():
            paths.append(TESTS_DIR / "conftest.py")
        for path in paths:
            for kind, qualname, pattern in _direct_collections(path.read_text(encoding="utf-8")):
                key = (path.name, kind, qualname, pattern)
                found[key] = found.get(key, 0) + 1
        self.assertEqual(set(found), set(_DIRECT_COLLECTION_EXCEPTIONS))
        # Denominator re-derived for widened scope: 25 suite +
        # _mutation_gate glob + the two sanctioned-helper impls +
        # 11 wiring-pin census collections (cycles 308/315/322/328;
        # keys counted with multiplicity).
        self.assertEqual(sum(found.values()), 39)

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
