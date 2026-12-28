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
        "test_wave21_wiring_pins.py",
        "iterdir",
        "_config_content",
        None,
    ): "root dotfile census; emptiness is the measured state",
    (
        "test_wave21_wiring_pins.py",
        "rglob",
        "_config_content",
        "*",
    ): "clusterfuzzlite census; absence is the measured state",
    (
        "test_wave21_wiring_pins.py",
        "iterdir",
        "_entry_census",
        None,
    ): "entry census; empty root is a legitimate snapshot",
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
_PROFILE_REGISTRY = frozenset({"register_profile", "load_profile"})
_TRACKED_ORIGINS = frozenset(
    {
        "hypothesis.given",
        "hypothesis.settings",
        "conventions.property_settings",
        "conventions.nonempty_glob",
        "conventions.nonempty_rglob",
        "sanctioned.fuzz",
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
                if module == "hypothesis" and alias.name in (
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
                if module == "hypothesis" and alias.name in (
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


def _module_origin(
    node: ast.expr, bindings: dict[str, str], env: dict[str, str] | None = None
) -> str | None:
    """Origin of a module-valued expression, or None."""
    if isinstance(node, ast.Name):
        origin = bindings.get(node.id)
        return origin if origin is not None and origin.startswith("module.") else None
    if isinstance(node, ast.Attribute) and node.attr == "_test_conventions":
        if _module_origin(node.value, bindings, env) == "module.tests":
            return "module.conventions"
        return None
    if isinstance(node, ast.Subscript):
        # sys.modules['hypothesis'] / sys.modules[name]
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "modules":
            name = _const_str(node.slice, env)
            if name == "hypothesis":
                return "module.hypothesis"
            if name in ("tests._test_conventions", "_test_conventions"):
                return "module.conventions"
            if name == "tests":
                return "module.tests"
            if name is None:
                return "module.unknown"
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
            name = _const_str(node.args[0], env)
            if name == "hypothesis":
                return "module.hypothesis"
            if name in ("tests._test_conventions", "_test_conventions"):
                return "module.conventions"
            if name == "tests":
                return "module.tests"
            if name is None:
                return "module.unknown"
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
    return f"unbound:{name}" if name in _TRACKED else None


def _resolve(
    node: ast.expr, bindings: dict[str, str], env: dict[str, str] | None = None
) -> str | None:
    """Resolve a decorator/call target expression to its origin.

    BH20-14 one-hop indirection plus BH21-11 storage/dynamic forms:
    container-variable and class-attribute storage resolve through
    ``bindings`` keys ``<base>.<key>``; ``attrgetter`` selection and
    ``sys.modules``/``__import__`` module access resolve; a
    non-constant ``getattr``/``attrgetter`` name on a tracked module
    (or on ``settings``) fails closed as ``unbound:given`` /
    ``hypothesis.register_profile`` — the member could be the
    tracked one, so the use site must not read as unknown.
    """
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2:
            name = _const_str(node.args[1], env)
            if name is not None:
                origin = _member_origin(_module_origin(node.args[0], bindings, env), name)
                if origin is not None:
                    return origin
                if name in _TRACKED:
                    return f"unbound:{name}"
                if name in _PROFILE_REGISTRY and _resolve(node.args[0], bindings, env) in (
                    "hypothesis.settings",
                    "module.hypothesis",
                ):
                    return f"hypothesis.{name}"
                return None
            base_origin = _resolve(node.args[0], bindings, env)
            if _module_origin(node.args[0], bindings, env) in (
                "module.hypothesis",
                "module.conventions",
                "module.unknown",
            ):
                return "unbound:given"
            if base_origin == "hypothesis.settings":
                return "hypothesis.register_profile"
            return None
        if isinstance(func, ast.Call):
            # attrgetter('given')(hypothesis) / attrgetter(name)(module)
            inner = func
            if (
                isinstance(inner.func, ast.Name)
                and inner.func.id == "attrgetter"
                and inner.args
                and node.args
            ):
                name = _const_str(inner.args[0], env)
                if name is not None:
                    origin = _member_origin(_module_origin(node.args[0], bindings, env), name)
                    if origin is not None:
                        return origin
                    if name in _TRACKED:
                        return f"unbound:{name}"
                    return None
                if _module_origin(node.args[0], bindings, env) in (
                    "module.hypothesis",
                    "module.conventions",
                    "module.unknown",
                ):
                    return "unbound:given"
                return None
        if _resolve(func, bindings, env) == "functools.partial" and node.args:
            return _resolve(node.args[0], bindings, env)
        return _resolve(func, bindings, env)
    if isinstance(node, ast.Name):
        if node.id in bindings:
            return bindings[node.id]
        return f"unbound:{node.id}" if node.id in _TRACKED else None
    if isinstance(node, ast.Attribute):
        if node.attr == "__call__":
            return _resolve(node.value, bindings, env)
        if isinstance(node.value, ast.Name):
            stored = bindings.get(f"{node.value.id}.{node.attr}")
            if stored is not None:
                return stored
        origin = _member_origin(_module_origin(node.value, bindings, env), node.attr)
        if origin is not None:
            return origin
        return f"unbound:{node.attr}" if node.attr in _TRACKED else None
    if isinstance(node, ast.Subscript):
        name = _const_str(node.slice, env)
        base = node.value
        if isinstance(base, ast.Name):
            key = name
            if (
                key is None
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, int)
                and not isinstance(node.slice.value, bool)
            ):
                key = str(node.slice.value)
            if key is not None:
                stored = bindings.get(f"{base.id}.{key}")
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
            origin = _member_origin(_module_origin(module_node, bindings, env), name)
            if origin is not None:
                return origin
            return f"unbound:{name}" if name in _TRACKED else None
        if isinstance(base, (ast.List, ast.Tuple)) and isinstance(node.slice, ast.Constant):
            index = node.slice.value
            if isinstance(index, int) and -len(base.elts) <= index < len(base.elts):
                return _resolve(base.elts[index], bindings, env)
        if isinstance(base, ast.Dict) and name is not None:
            for key, value in zip(base.keys, base.values, strict=True):
                if key is not None and _const_str(key, env) == name:
                    return _resolve(value, bindings, env)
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
            if isinstance(target.value, ast.Name):
                emit(f"{target.value.id}.{target.attr}", value, False, "storage")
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
            elif isinstance(base, ast.Name) and key is not None:
                emit(f"{base.id}.{key}", value, False, "storage")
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
        if isinstance(func, ast.Name) and func.id == "setattr" and len(node.args) >= 3:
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
            visit_body(node.body, node.name)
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
    origin = _resolve(value, bindings, env)
    if origin is not None:
        if isinstance(value, ast.Call) and origin == "conventions.property_settings":
            return "sanctioned.fuzz"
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
    if kind in ("for", "with", "match", "except", "unpack"):
        found = set()
        for child in ast.walk(value):
            if isinstance(child, ast.expr):
                child_origin = _resolve(child, bindings, env)
                if child_origin in _TRACKED_ORIGINS:
                    found.add(child_origin)
        if len(found) == 1:
            return found.pop()
        return "mixed" if found else None
    return None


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
    # Constant envs: names bound exactly once to a constant.
    str_counts: dict[str, int] = {}
    int_counts: dict[str, int] = {}
    str_env: dict[str, str] = {}
    int_env: dict[str, int] = {}
    for name, value, _plain, kind in events:
        if kind != "assign" or value is None or "." in name or name.startswith("@"):
            continue
        text = _const_str(value)
        if text is not None:
            str_counts[name] = str_counts.get(name, 0) + 1
            str_env[name] = text
        number = _const_int(value)
        if number is not None:
            int_counts[name] = int_counts.get(name, 0) + 1
            int_env[name] = number
    str_env = {name: text for name, text in str_env.items() if str_counts[name] == 1}
    int_env = {name: number for name, number in int_env.items() if int_counts[name] == 1}

    poisoned: set[str] = set()
    origins: dict[str, set[str]] = {}
    while True:
        origins = {}
        for name, origin in _import_events(tree):
            origins.setdefault(name, set()).add(origin)
        changed = True
        while changed:
            changed = False
            bindings = {
                name: next(iter(found))
                for name, found in origins.items()
                if len(found) == 1 and name not in poisoned
            }
            for name, value, _plain, kind in events:
                origin = _value_origin(value, bindings, kind, str_env)
                if origin is not None and origin not in origins.setdefault(name, set()):
                    origins[name].add(origin)
                    changed = True
                if kind == "assign" and value is not None and "." not in name:
                    slots: list[tuple[str, ast.expr]] = []
                    if isinstance(value, ast.Dict):
                        for key, element in zip(value.keys, value.values, strict=True):
                            key_text = _const_str(key, str_env) if key is not None else None
                            if key_text is not None:
                                slots.append((f"{name}.{key_text}", element))
                    elif isinstance(value, (ast.List, ast.Tuple)):
                        slots = [
                            (f"{name}.{index}", element) for index, element in enumerate(value.elts)
                        ]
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
                if isinstance(value, ast.Dict):
                    for key, element in zip(value.keys, value.values, strict=True):
                        key_text = _const_str(key, str_env) if key is not None else None
                        if (
                            key_text is not None
                            and _value_origin(element, bindings, "assign", str_env) is None
                        ):
                            unknown.add(f"{name}.{key_text}")
                elif isinstance(value, (ast.List, ast.Tuple)):
                    for index, element in enumerate(value.elts):
                        if _value_origin(element, bindings, "assign", str_env) is None:
                            unknown.add(f"{name}.{index}")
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


def _dynamic_code_mentions(tree: ast.Module) -> list[str]:
    """Tracked names an exec/eval string could (re)bind (BH20-22)."""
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
        dynamic = _dynamic_code_mentions(tree)
        registry = bool(_registry_references(tree, bindings, str_env))
        for name in ("FUZZ", "FILE_FUZZ"):
            mine = [event for event in events if event[0] == name]
            if (
                name not in shadowed
                and not registry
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
    """BH21-12: any reference to the hypothesis profile registry.

    ``register_profile``/``load_profile`` void the shared profile
    through fields ``property_settings`` does not set (``phases``
    above all: ``phases=[Phase.explicit]`` makes a profiled test
    SkipTest while derandomize/max_examples/deadline stay
    explicit), and registering ``'default'`` alone replaces the
    default profile. No present-tense use exists, so every
    resolved reference — attribute, alias, getattr/attrgetter
    selection — is a violation.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        origin = None
        if isinstance(node, ast.Attribute) and node.attr in _PROFILE_REGISTRY:
            base_origin = _resolve(node.value, bindings, str_env)
            if base_origin in ("hypothesis.settings", "module.hypothesis") or (
                _module_origin(node.value, bindings, str_env) == "module.hypothesis"
            ):
                origin = f"hypothesis.{node.attr}"
        elif isinstance(node, ast.Name):
            origin = bindings.get(node.id)
        elif isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == "getattr")
            or isinstance(node.func, ast.Call)
        ):
            origin = _resolve(node, bindings, str_env)
        if origin in {f"hypothesis.{name}" for name in _PROFILE_REGISTRY}:
            found.append(f"{origin}: profile registry reference is forbidden")
    return sorted(set(found))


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
    violations.extend(_dynamic_code_mentions(tree))
    violations.extend(_registry_references(tree, bindings, str_env))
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
    # Profile-call floor/suppression at every resolved call site,
    # including partial bindings (BH21-12).
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        origin = _resolve(node.func, bindings, str_env)
        direct = origin == "conventions.property_settings" and not isinstance(node.func, ast.Call)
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
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decorator_ids.update(id(decorator) for decorator in node.decorator_list)
        origins = [_resolve(decorator, bindings, str_env) for decorator in node.decorator_list]
        if "hypothesis.settings" in origins or "unbound:settings" in origins:
            violations.append(f"{node.name}: bare @settings decorator")
        if any(origin is not None and origin.startswith("poisoned:") for origin in origins):
            violations.append(f"{node.name}: decorator through a poisoned binding")
        if "hypothesis.given" not in origins and "unbound:given" not in origins:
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
            isinstance(decorator, ast.Call)
            and _resolve(decorator, bindings, str_env) == "conventions.property_settings"
            for decorator in node.decorator_list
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
        if not isinstance(node.func, ast.Call):
            continue
        if _resolve(node.func, bindings, str_env) not in (
            "hypothesis.given",
            "unbound:given",
        ):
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
    return violations, given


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
            if (isinstance(func, ast.Name) and func.id in ("import_module", "__import__")) or (
                isinstance(func, ast.Attribute) and func.attr == "import_module"
            ):
                name = _const_str(node.args[0])
                return name if name in ("os", "glob") else "unknown"
        return None

    def kind_of(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return function_kinds.get(node.id)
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
            if isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2:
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
            if isinstance(child, ast.Call):
                kind = kind_of(child.func)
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
        # Denominator stated: 8 glob/rglob + 18 iterdir + 2 listdir.
        self.assertEqual(sum(found.values()), 28)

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
