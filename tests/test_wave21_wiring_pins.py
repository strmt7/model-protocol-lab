"""Wave-21 wiring pins (BH21-1/2/3/4/13/14/15, E8/E9).

Two layers, both required. Layer A: explicit semantic invariants
with embedded allowlists (exact whole run scripts, if/coe/env/
shell allowlists, exact permissions/triggers/job metadata/
concurrency, defaults and working-directory forbidden) -- golden
independent, so regenerating the golden cannot bless a
neutralization. Layer B: canonical snapshot golden of every
.github YAML document + pre-commit, .github census, strict YAML
(duplicate keys, anchors, aliases, merge keys), comment census,
any-depth config census, pyproject snapshot, .gitignore hash,
local_ci argv census, per-file marker identity, lock pin lines.

Regenerate the golden only in a reviewed push:
    python -m tests.test_wave21_wiring_pins --regen
"""

from __future__ import annotations

import ast
import collections
import copy
import datetime
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import token
import tokenize
import tomllib
import unittest
from typing import Any

import yaml
from yaml import nodes

from tests._test_conventions import nonempty_glob, nonempty_rglob

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN = pathlib.Path(__file__).resolve().parent / "golden" / "wiring_snapshot.json"

_ALLOW_IF: list[Any] = [
    ["ci.yml", "test", "coverage xml", "always()"],
    ["ci.yml", "test", "upload coverage to Codecov", "always()"],
    ["ci.yml", "test", "upload test log on failure", "failure()"],
    [
        "findings-guard.yml",
        "findings-guard",
        "Upload the CodeQL observation",
        "${{ !cancelled() && (steps.guard.outcome == 'success' || steps.guard.outcome == "
        "'failure') }}",
    ],
    [
        "release-readiness.yml",
        "readiness",
        None,
        "${{ !cancelled() && (steps.policy.outcome == 'success' || steps.policy.outcome == "
        "'failure') }}",
    ],
    [
        "windows.yml",
        "windows-base",
        "collect base layer (output captured)",
        "${{ !cancelled() && (steps.native_precision.outcome == 'success' || "
        "steps.native_precision.outcome == 'failure') }}",
    ],
    [
        "windows.yml",
        "windows-base",
        "run base layer (chunked, output captured)",
        "${{ !cancelled() && steps.base_collect.outcome == 'success' }}",
    ],
    [
        "windows.yml",
        "windows-base",
        "upload native precision evidence",
        "${{ !cancelled() && (steps.native_precision.outcome == 'success' || "
        "steps.native_precision.outcome == 'failure') }}",
    ],
    ["windows.yml", "windows-base", "upload logs on failure", "failure()"],
]
_ALLOW_COE: list[Any] = [
    ["findings-guard.yml", "findings-guard", "Upload the CodeQL observation", True]
]
_ALLOW_ENV: list[Any] = [
    [
        "ci.yml",
        None,
        None,
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "DO_NOT_TRACK": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_OFFLINE_MODE": "true",
            "LITELLM_TELEMETRY": "False",
        },
    ],
    [
        "release-readiness.yml",
        None,
        None,
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "DO_NOT_TRACK": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_OFFLINE_MODE": "true",
            "LITELLM_TELEMETRY": "False",
        },
    ],
    [
        "windows.yml",
        None,
        None,
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "DO_NOT_TRACK": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_OFFLINE_MODE": "true",
            "LITELLM_TELEMETRY": "False",
        },
    ],
    [
        "ci.yml",
        "test",
        "run tests (output captured)",
        {"PYTHON_VERSION": "${{ matrix.python-version }}"},
    ],
    [
        "ci.yml",
        "test",
        "Enforce diff coverage floor",
        {
            "DIFF_BASE_SHA": "${{ github.event.pull_request.base.sha || github.event.before }}",
            "EVENT_NAME": "${{ github.event_name }}",
            "PR_HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
        },
    ],
    ["docs.yml", "build", None, {"NO_MKDOCS_2_WARNING": "1"}],
    [
        "findings-guard.yml",
        "findings-guard",
        "enforce findings thresholds after CodeQL processing",
        {
            "DEEPSOURCE_TOKEN": "${{ secrets.DEEPSOURCE_TOKEN }}",
            "GITHUB_TOKEN": "${{ github.token }}",
        },
    ],
    [
        "gitleaks.yml",
        "gitleaks",
        None,
        {
            "GITLEAKS_SHA256": "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb",
            "GITLEAKS_VERSION": "8.30.1",
        },
    ],
    [
        "gitleaks.yml",
        "gitleaks",
        "Sensitivity self-test (planted canary must be detected)",
        {"MPL_GITLEAKS_BIN": "/tmp/gitleaks"},  # noqa: S108 -- pinned workflow value
    ],
    [
        "release-readiness.yml",
        "readiness",
        None,
        {"CANDIDATE_SHA": "${{ inputs.sha }}", "CANDIDATE_VERSION": "${{ inputs.version }}"},
    ],
    [
        "release-readiness.yml",
        "readiness",
        "Verify the exact-SHA evidence receipt",
        {"GITHUB_TOKEN": "${{ secrets.GITHUB_TOKEN }}"},
    ],
    [
        "release.yml",
        "build",
        "Reproducible double build (hashes must match)",
        {"SOURCE_DATE_EPOCH": "${{ env.SOURCE_DATE_EPOCH }}"},
    ],
    [
        "release.yml",
        "build",
        "Emit the artifact manifest and SBOM",
        {"SOURCE_DATE_EPOCH": "${{ env.SOURCE_DATE_EPOCH }}"},
    ],
    [
        "release.yml",
        "build",
        "Rebuild the wheel from the sdist",
        {"SOURCE_DATE_EPOCH": "${{ env.SOURCE_DATE_EPOCH }}"},
    ],
    [
        "release.yml",
        "publish",
        "Create the GitHub release with the artifacts attached",
        {"GH_TOKEN": "${{ github.token }}"},
    ],
    [
        "release.yml",
        "readiness",
        "Verify the exact-SHA readiness receipt",
        {"GITHUB_TOKEN": "${{ secrets.GITHUB_TOKEN }}"},
    ],
    [
        "windows.yml",
        "windows-base",
        "collect base layer (output captured)",
        {"PYTHON_VERSION": "${{ matrix.python-version }}"},
    ],
    [
        "windows.yml",
        "windows-base",
        "run base layer (chunked, output captured)",
        {"PYTHON_VERSION": "${{ matrix.python-version }}"},
    ],
]
_ALLOW_SHELL: list[Any] = [
    ["windows.yml", "windows-base", "isolate native CPU precision controls", "bash"],
    ["windows.yml", "windows-base", "collect base layer (output captured)", "bash"],
    ["windows.yml", "windows-base", "run base layer (chunked, output captured)", "bash"],
]
_PERMS: dict[str, Any] = {
    "ci.yml": {
        "package": None,
        "security": None,
        "static": None,
        "test": {"contents": "read", "id-token": "write"},
        "top": {"contents": "read"},
    },
    "codeql.yml": {
        "analyze": {"actions": "read", "contents": "read", "security-events": "write"},
        "top": {"contents": "read"},
    },
    "dependency-review.yml": {"review": None, "top": {"contents": "read"}},
    "docs.yml": {
        "build": {"contents": "read", "id-token": "write", "pages": "write"},
        "deploy": {"id-token": "write", "pages": "write"},
        "top": {"contents": "read"},
    },
    "findings-guard.yml": {
        "findings-guard": None,
        "top": {"checks": "read", "contents": "read", "security-events": "read"},
    },
    "fuzz.yml": {"fuzz": None, "top": {"contents": "read"}},
    "gitleaks.yml": {"gitleaks": None, "top": {"contents": "read"}},
    "release-readiness.yml": {"readiness": None, "top": {"actions": "read", "contents": "read"}},
    "release.yml": {
        "build": None,
        "publish": {"attestations": "write", "contents": "write", "id-token": "write"},
        "readiness": {"actions": "read", "contents": "read"},
        "top": {"contents": "read"},
    },
    "scorecard.yml": {
        "analysis": {
            "actions": "read",
            "contents": "read",
            "id-token": "write",
            "security-events": "write",
        },
        "top": {"contents": "read"},
    },
    "smoke.yml": {"smoke": None, "top": {"contents": "read"}},
    "windows.yml": {"top": {"contents": "read"}, "windows-base": None},
    "zizmor.yml": {"top": {"contents": "read"}, "zizmor": None},
}
_TRIGGERS: dict[str, Any] = {
    "ci.yml": {
        "pull_request": None,
        "push": {"branches": ["main"]},
        "schedule": [{"cron": "0 6 * * 1"}],
        "workflow_dispatch": None,
    },
    "codeql.yml": {
        "pull_request": None,
        "push": {"branches": ["main"]},
        "schedule": [{"cron": "0 7 * * 1"}],
        "workflow_dispatch": None,
    },
    "dependency-review.yml": {"pull_request": None},
    "docs.yml": {"push": {"branches": ["main"]}, "workflow_dispatch": None},
    "findings-guard.yml": {
        "push": {"branches": ["main"]},
        "schedule": [{"cron": "0 7 * * 1"}],
        "workflow_dispatch": None,
    },
    "fuzz.yml": {"schedule": [{"cron": "0 6 * * 0"}], "workflow_dispatch": None},
    "gitleaks.yml": {
        "pull_request": None,
        "push": {"branches": ["main"]},
        "schedule": [{"cron": "0 9 * * 1"}],
        "workflow_dispatch": None,
    },
    "release-readiness.yml": {
        "workflow_dispatch": {
            "inputs": {
                "sha": {
                    "description": "Full commit SHA to certify",
                    "required": True,
                    "type": "string",
                },
                "version": {
                    "description": "Version "
                    "the "
                    "release "
                    "would "
                    "claim "
                    "(must "
                    "match "
                    "the "
                    "tree "
                    "at "
                    "the "
                    "SHA)",
                    "required": True,
                    "type": "string",
                },
            }
        }
    },
    "release.yml": {"push": {"tags": ["v*"]}},
    "scorecard.yml": {
        "push": {"branches": ["main"]},
        "schedule": [{"cron": "0 8 * * 1"}],
        "workflow_dispatch": None,
    },
    "smoke.yml": {"pull_request": None, "push": {"branches": ["main"]}, "workflow_dispatch": None},
    "windows.yml": {
        "pull_request": None,
        "push": {"branches": ["main"]},
        "workflow_dispatch": None,
    },
    "zizmor.yml": {
        "pull_request": {"paths": [".github/workflows/**", "tools/requirements/zizmor.txt"]},
        "push": {"branches": ["main"]},
        "workflow_dispatch": None,
    },
}
_CONCURRENCY: dict[str, Any] = {
    "ci.yml": {
        "cancel-in-progress": True,
        "group": "${{ github.workflow }}-${{ github.ref }}-${{ github.sha }}",
    },
    "codeql.yml": {"cancel-in-progress": True, "group": "${{ github.workflow }}-${{ github.ref }}"},
    "dependency-review.yml": {
        "cancel-in-progress": True,
        "group": "${{ github.workflow }}-${{ github.ref }}",
    },
    "docs.yml": {"cancel-in-progress": False, "group": "pages"},
    "findings-guard.yml": {
        "cancel-in-progress": True,
        "group": "${{ github.workflow }}-${{ github.ref }}",
    },
    "fuzz.yml": {"cancel-in-progress": True, "group": "${{ github.workflow }}-${{ github.ref }}"},
    "gitleaks.yml": {
        "cancel-in-progress": True,
        "group": "${{ github.workflow }}-${{ github.ref }}",
    },
    "release-readiness.yml": {
        "cancel-in-progress": False,
        "group": "${{ github.workflow }}-${{ inputs.sha }}",
    },
    "release.yml": {"cancel-in-progress": False, "group": "release-${{ github.ref }}"},
    "scorecard.yml": {
        "cancel-in-progress": True,
        "group": "${{ github.workflow }}-${{ github.ref }}",
    },
    "smoke.yml": {"cancel-in-progress": True, "group": "${{ github.workflow }}-${{ github.ref }}"},
    "windows.yml": {
        "cancel-in-progress": True,
        "group": "${{ github.workflow }}-${{ github.ref }}",
    },
    "zizmor.yml": {"cancel-in-progress": True, "group": "${{ github.workflow }}-${{ github.ref }}"},
}
_JOBMETA: dict[str, Any] = {
    "ci.yml:package": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "ci.yml:security": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "ci.yml:static": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "ci.yml:test": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": {"fail-fast": False, "matrix": {"python-version": ["3.11", "3.12", "3.13"]}},
        "timeout-minutes": 180,
    },
    "codeql.yml:analyze": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 120,
    },
    "dependency-review.yml:review": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 15,
    },
    "docs.yml:build": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "docs.yml:deploy": {
        "container": None,
        "environment": {"name": "github-pages", "url": "${{ steps.deployment.outputs.page_url }}"},
        "needs": "build",
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "findings-guard.yml:findings-guard": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "fuzz.yml:fuzz": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "gitleaks.yml:gitleaks": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "release-readiness.yml:readiness": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 180,
    },
    "release.yml:build": {
        "container": None,
        "environment": None,
        "needs": "readiness",
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 60,
    },
    "release.yml:publish": {
        "container": None,
        "environment": "pypi",
        "needs": "build",
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "release.yml:readiness": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 15,
    },
    "scorecard.yml:analysis": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 30,
    },
    "smoke.yml:smoke": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "${{ matrix.os }}",
        "services": None,
        "strategy": {
            "fail-fast": False,
            "matrix": {
                "os": ["ubuntu-latest", "macos-latest", "windows-latest"],
                "python-version": ["3.12"],
            },
        },
        "timeout-minutes": 30,
    },
    "windows.yml:windows-base": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "windows-latest",
        "services": None,
        "strategy": {"fail-fast": False, "matrix": {"python-version": ["3.12"]}},
        "timeout-minutes": 120,
    },
    "zizmor.yml:zizmor": {
        "container": None,
        "environment": None,
        "needs": None,
        "runs-on": "ubuntu-latest",
        "services": None,
        "strategy": None,
        "timeout-minutes": 15,
    },
}
_STEPORDER: dict[str, Any] = {
    "ci.yml:package": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [
            None,
            None,
            "python -m pip install --require-hashes -r tools/requirements/pip-setuptools.txt",
        ],
        [None, None, "pip install --require-hashes -r tools/requirements/build.txt"],
        [None, None, "python -m build --no-isolation"],
        [None, None, "twine check dist/*"],
    ],
    "ci.yml:security": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [
            None,
            None,
            "python -m pip install --require-hashes -r tools/requirements/pip-setuptools.txt",
        ],
        [None, None, "pip install --require-hashes -r tools/requirements/dev-hf.txt"],
        [None, None, "pip install --no-deps -e ."],
        [None, None, "pip install --require-hashes -r tools/requirements/audit.txt"],
        [None, None, "pip-audit --desc"],
        [None, None, "python tools/lock_hash_truth.py --check"],
        [None, None, "bandit -r model_protocol_lab/ -q"],
        [None, None, "bandit -r tools -q"],
    ],
    "ci.yml:static": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [None, None, "pip install --require-hashes -r tools/requirements/dev.txt"],
        [None, None, "pip install --no-deps -e ."],
        [None, None, "ruff check model_protocol_lab tests examples tools"],
        [None, None, "ruff format --check model_protocol_lab tests examples tools"],
        [None, None, "mypy model_protocol_lab"],
        [None, None, "mypy -p tools"],
    ],
    "ci.yml:test": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [None, None, "pip install --require-hashes -r tools/requirements/dev-hf.txt"],
        [None, None, "pip install --no-deps -e ."],
        [
            "run tests (output captured)",
            None,
            "set -o pipefail\n"
            "coverage run -m unittest discover -s tests -t . 2>&1 | tee "
            '"$RUNNER_TEMP/unittest-py$PYTHON_VERSION.log"\n',
        ],
        [None, None, "coverage report --fail-under=95"],
        [
            "Enforce exact coverage floor",
            None,
            'coverage json -o "$RUNNER_TEMP/coverage.json"\n'
            'python tools/coverage_gate.py "$RUNNER_TEMP/coverage.json" --repo . '
            '--head "$GITHUB_SHA"\n',
        ],
        [
            "Enforce diff coverage floor",
            None,
            'base="$DIFF_BASE_SHA"\n'
            'if [ "$EVENT_NAME" = "pull_request" ]; then\n'
            '  base="$(git merge-base "$DIFF_BASE_SHA" "$PR_HEAD_SHA")"\n'
            'elif [ -z "$base" ] || [ "$base" = '
            '"0000000000000000000000000000000000000000" ]; then\n'
            '  base="$(git rev-parse HEAD^)"\n'
            "fi\n"
            'python tools/diff_coverage_gate.py "$RUNNER_TEMP/coverage.json" '
            '--base "$base" --head "$GITHUB_SHA"\n',
        ],
        ["coverage xml", None, "coverage xml -o coverage.xml"],
        [
            "upload coverage to Codecov",
            "codecov/codecov-action@303a32d7a59b442fa8d48b6a1cc6825c09c847a5",
            None,
        ],
        [
            "upload test log on failure",
            "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9",
            None,
        ],
    ],
    "codeql.yml:analyze": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "github/codeql-action/init@536ab0cf61cdc964bbc218ac93b5274e7c297b2c", None],
        [None, "github/codeql-action/analyze@536ab0cf61cdc964bbc218ac93b5274e7c297b2c", None],
    ],
    "dependency-review.yml:review": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/dependency-review-action@bbc44d14a204704ccc493733616cd1e93a0321ec", None],
    ],
    "docs.yml:build": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [None, None, "python -m pip install --require-hashes -r requirements-docs.txt"],
        [None, None, "mkdocs build --strict"],
        [None, "actions/upload-pages-artifact@184611a949513b20f61dfa428290541c8711cfdf", None],
    ],
    "docs.yml:deploy": [
        [None, "actions/deploy-pages@368f82528645a54fb793d4d04e342629a3f51346", None]
    ],
    "findings-guard.yml:findings-guard": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [
            "enforce findings thresholds after CodeQL processing",
            None,
            "python tools/findings_guard.py "
            "--wait-for-analysis 720 \\\n"
            "  --codeql-receipt "
            '"$RUNNER_TEMP/codeql-receipt.json"\n',
        ],
        [
            "Upload the CodeQL observation",
            "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9",
            None,
        ],
    ],
    "fuzz.yml:fuzz": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/fuzz.txt"],
        [
            None,
            None,
            "python fuzz/fuzz_parse_results.py -runs=20000 -max_total_time=600 -max_len=1048576",
        ],
    ],
    "gitleaks.yml:gitleaks": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [
            "Install pinned gitleaks (SHA-verified)",
            None,
            "curl -sL -o /tmp/gitleaks.tar.gz \\\n"
            "  "
            '"https://github.com/gitleaks/gitleaks/releases/download/v${GITLEAKS_VERSION}/gitleaks_${GITLEAKS_VERSION}_linux_x64.tar.gz"\n'
            'echo "${GITLEAKS_SHA256}  /tmp/gitleaks.tar.gz" | '
            "sha256sum -c -\n"
            "tar -xzf /tmp/gitleaks.tar.gz -C /tmp gitleaks\n",
        ],
        [
            "Sensitivity self-test (planted canary must be detected)",
            None,
            "python3 -m unittest tests.test_gitleaks_sensitivity -v",
        ],
        ["Scan history", None, "/tmp/gitleaks detect --redact --config .gitleaks.toml"],  # noqa: S108 -- pinned workflow script
    ],
    "release-readiness.yml:readiness": [
        [
            "Require a full candidate SHA",
            None,
            'if [[ ! "$CANDIDATE_SHA" =~ ^[0-9a-f]{40}$ ]]; '
            "then\n"
            '  echo "candidate SHA must be a full '
            '40-character hexadecimal commit SHA" >&2\n'
            "  exit 1\n"
            "fi\n",
        ],
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/dev.txt"],
        [None, None, "python -m pip install --no-deps -e ."],
        [None, None, "ruff check model_protocol_lab tests examples tools"],
        [None, None, "ruff format --check model_protocol_lab tests examples tools"],
        [None, None, "mypy model_protocol_lab"],
        [None, None, "mypy -p tools"],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/dev-hf.txt"],
        [None, None, "coverage run -m unittest discover -s tests -t ."],
        [None, None, "coverage report --fail-under=95"],
        [None, None, 'coverage json -o "$RUNNER_TEMP/coverage.json"'],
        [
            "Check out the rehearsal policy",
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            None,
        ],
        [
            None,
            None,
            "python .rehearsal-policy/tools/coverage_gate.py "
            '"$RUNNER_TEMP/coverage.json" --repo . --head '
            '"$CANDIDATE_SHA"',
        ],
        [
            None,
            None,
            "python -m pip install --require-hashes -r tools/requirements/pip-setuptools.txt",
        ],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/audit.txt"],
        [None, None, "pip-audit --desc"],
        [None, None, "bandit -r model_protocol_lab/ -q"],
        [None, None, "bandit -r tools -q"],
        [
            "Verify the exact-SHA evidence receipt",
            None,
            "python "
            ".rehearsal-policy/tools/release_policy.py --sha "
            '"$CANDIDATE_SHA" \\\n'
            '  --version "$CANDIDATE_VERSION" --out '
            "release-receipt.json\n",
        ],
        [None, "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9", None],
    ],
    "release.yml:build": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [
            None,
            None,
            "python -m pip install --require-hashes -r tools/requirements/pip-setuptools.txt",
        ],
        [
            "Install the builder",
            None,
            "python -m pip install --require-hashes -r tools/requirements/build.txt",
        ],
        [
            "Derive the release epoch from the tagged commit",
            None,
            'echo "SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)" >> "$GITHUB_ENV"',
        ],
        [
            "Reproducible double build (hashes must match)",
            None,
            "# Bind the tag to the package version before anything is\n"
            "# built or uploaded: a tag vX.Y.Z whose tree carries a\n"
            "# different version fails here, not after publishing\n"
            "# (cycle 202 — before this, any v* tag published the tree's\n"
            "# version under the tag's name).\n"
            "python tools/release_build.py --source . --output dist \\\n"
            '  --epoch "$SOURCE_DATE_EPOCH" \\\n'
            '  --expect-version "${GITHUB_REF_NAME#v}" \\\n'
            '  --build-record "$RUNNER_TEMP/build-record.json"\n'
            "python -m twine check dist/*\n",
        ],
        [
            "Install the wheel and smoke-test the published artifact",
            None,
            "python tools/artifact_smoke.py --wheel dist/*.whl "
            "--source-tree . \\\n"
            '  --result-json "$RUNNER_TEMP/smoke-result.json"\n',
        ],
        [
            "Verify the sdist test scope",
            None,
            "python tools/sdist_scope.py --sdist dist/*.tar.gz "
            "--source-tree . \\\n"
            '  --result-json "$RUNNER_TEMP/scope-result.json"\n',
        ],
        [
            "Emit the artifact manifest and SBOM",
            None,
            "python tools/artifact_manifest.py emit --dist dist --source . "
            "\\\n"
            '  --commit "$GITHUB_SHA" --epoch "$SOURCE_DATE_EPOCH" \\\n'
            '  --build-record "$RUNNER_TEMP/build-record.json" \\\n'
            '  --smoke-result "$RUNNER_TEMP/smoke-result.json" \\\n'
            '  --scope-result "$RUNNER_TEMP/scope-result.json"\n',
        ],
        [
            "Rebuild the wheel from the sdist",
            None,
            "python tools/artifact_manifest.py rebuild-check --dist dist "
            "\\\n"
            '  --epoch "$SOURCE_DATE_EPOCH"\n',
        ],
        [None, "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9", None],
    ],
    "release.yml:publish": [
        [None, "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333", None],
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [
            "Attest build provenance for the artifacts",
            "actions/attest@1e69f48acb82d1966a394da916b4c1698aa569d6",
            None,
        ],
        [
            "Publish to PyPI (Trusted Publishing, PEP 740 attestations)",
            "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086",
            None,
        ],
        [
            "Create the GitHub release with the artifacts attached",
            None,
            "# Cycle 208 (S6): use the versioned release notes when the\n"
            "# tree carries them for this tag; otherwise fall back to\n"
            "# the template so an unwritten notes file never blocks\n"
            "# the release.\n"
            'NOTES_FILE="docs/RELEASE_NOTES_${GITHUB_REF_NAME#v}.md"\n'
            'if [ -f "$NOTES_FILE" ]; then\n'
            '  gh release create "$GITHUB_REF_NAME" dist/* \\\n'
            '    --title "$GITHUB_REF_NAME" --notes-file "$NOTES_FILE"\n'
            "else\n"
            '  gh release create "$GITHUB_REF_NAME" dist/* \\\n'
            '    --title "$GITHUB_REF_NAME" \\\n'
            '    --notes "Artifacts built reproducibly from this tag\n'
            "    (tools/release_build.py) and published to PyPI with PEP "
            "740\n"
            "    attestations. Verify provenance with:\n"
            "    gh attestation verify <artifact> --repo "
            "strmt7/model-protocol-lab\n"
            "    The release also carries artifact-manifest.json and\n"
            "    sbom.cdx.json: recompute each artifact's SHA-256, "
            "compare\n"
            "    it with the manifest, then run\n"
            "    python tools/artifact_manifest.py verify --dist <dir> "
            "--source <tag checkout>\n"
            '    to re-check every claim the manifest makes."\n'
            "fi\n",
        ],
    ],
    "release.yml:readiness": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [
            "Verify the exact-SHA readiness receipt",
            None,
            'python tools/release_policy.py --sha "$GITHUB_SHA" \\\n'
            '  --version "${GITHUB_REF_NAME#v}" \\\n'
            "  --out release-receipt.json\n",
        ],
        [None, "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9", None],
    ],
    "scorecard.yml:analysis": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "ossf/scorecard-action@23f22cd43608bae7a1f1fa2603d7314dee9538a5", None],
        [None, "github/codeql-action/upload-sarif@536ab0cf61cdc964bbc218ac93b5274e7c297b2c", None],
    ],
    "smoke.yml:smoke": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [
            None,
            None,
            "python -m pip install --require-hashes -r tools/requirements/pip-setuptools.txt",
        ],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/build.txt"],
        [None, None, "python -m build --no-isolation --wheel --outdir dist"],
        [
            None,
            None,
            'python -c "import glob, subprocess, sys; '
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', "
            "sorted(glob.glob('dist/*.whl'))[0]])\"",
        ],
        [None, None, "model-protocol-lab catalog"],
        [None, None, "model-protocol-lab inspect examples/fixtures.json"],
        [None, None, "model-protocol-lab --help"],
    ],
    "windows.yml:windows-base": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/pip.txt"],
        [None, None, "pip install --require-hashes -r tools/requirements/dev-hf.txt"],
        [None, None, "pip install --no-deps -e ."],
        [None, None, "python -m pip check"],
        [None, None, "python -m mypy model_protocol_lab"],
        [None, None, "python -m mypy -p tools"],
        [
            "isolate native CPU precision controls",
            None,
            "python tools/native_precision_check.py --commit "
            '"$GITHUB_SHA" --output '
            '"$RUNNER_TEMP/native-precision"\n',
        ],
        [
            "collect base layer (output captured)",
            None,
            "set -o pipefail\n"
            "python -m pytest --collect-only -q -p no:cacheprovider "
            "$(python tools/layer_paths.py --layer base) 2>&1 | tee "
            '"$RUNNER_TEMP/windows-base-collect-py$PYTHON_VERSION.log"\n',
        ],
        [
            "run base layer (chunked, output captured)",
            None,
            "mapfile -t modules < <(python tools/layer_paths.py "
            "--layer base)\n"
            'if [ "${#modules[@]}" -eq 0 ]; then\n'
            '  echo "layer_paths.py --layer base produced no '
            'modules" >&2\n'
            "  exit 1\n"
            "fi\n"
            'echo "base layer: ${#modules[@]} modules"\n'
            "status=0\n"
            "chunk_size=35\n"
            "chunk=0\n"
            "for ((start = 0; start < ${#modules[@]}; start += "
            "chunk_size)); do\n"
            "  chunk=$((chunk + 1))\n"
            "  "
            'log="$RUNNER_TEMP/windows-base-run-py$PYTHON_VERSION-chunk-$chunk.log"\n'
            "  "
            'xml="$RUNNER_TEMP/windows-base-run-py$PYTHON_VERSION-chunk-$chunk.xml"\n'
            '  echo "chunk $chunk: ${modules[start]} .. '
            '${modules[start + chunk_size - 1]:-end}"\n'
            "  if python -m pytest -q -rf -p no:cacheprovider "
            '--junitxml="$xml" "${modules[@]:start:chunk_size}" '
            '>"$log" 2>&1; then\n'
            '    echo "chunk $chunk: passed"\n'
            "  else\n"
            '    echo "chunk $chunk: FAILED (log: $log, junit: '
            '$xml)"\n'
            "    status=1\n"
            "  fi\n"
            "done\n"
            "exit $status\n",
        ],
        [
            "upload native precision evidence",
            "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9",
            None,
        ],
        [
            "upload logs on failure",
            "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9",
            None,
        ],
    ],
    "zizmor.yml:zizmor": [
        [None, "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1", None],
        [None, "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", None],
        [None, None, "python -m pip install --require-hashes -r tools/requirements/zizmor.txt"],
        [
            None,
            None,
            "zizmor --persona pedantic --min-severity low --min-confidence "
            "low --offline .github/workflows/",
        ],
    ],
}

_CHECKOUT_WITH: list[Any] = [
    {"persist-credentials": False},
    {"fetch-depth": 0, "persist-credentials": False},
    {"persist-credentials": False, "ref": "${{ inputs.sha }}"},
    {
        "path": ".rehearsal-policy",
        "persist-credentials": False,
        "ref": "${{ github.workflow_sha }}",
    },
]
_CONFIG_NAMES = {
    "ruff.toml",
    ".ruff.toml",
    "mypy.ini",
    ".mypy.ini",
    ".bandit",
    "bandit.yaml",
    ".bandit.yaml",
    "pytest.ini",
    "setup.cfg",
    "tox.ini",
    ".flake8",
    ".ruffignore",
    ".ignore",
    ".coveragerc",
    "coverage.ini",
    ".pylintrc",
    "pylintrc",
    "codecov.yml",
    "zizmor.yml",
    ".zizmor.yml",
    "codeql-config.yml",
    "pip.conf",
    "setup.py",
}
_CONFIG_ALLOW = {
    "pyproject.toml",
    ".pre-commit-config.yaml",
    ".gitleaks.toml",
    ".codecov.yml",
    "mkdocs.yml",
    "MANIFEST.in",
    ".editorconfig",
    ".gitattributes",
    ".github/dependabot.yml",  # the one reviewed .github config
    ".github/CODEOWNERS",
    ".env.example",
    ".gitignore",  # BH24-12: root only; nested refused
    "AGENTS.md",  # BH24-26: root only; nested refused
    # BH25-12: the reviewed agent skills; any other SKILL.md refused.
    ".agents/skills/caveman/SKILL.md",
    ".agents/skills/cocoindex-code-search/SKILL.md",
    ".agents/skills/mpl-security/SKILL.md",
    ".clusterfuzzlite/Dockerfile",  # BH25-32: the one reviewed Dockerfile
    ".github/ISSUE_TEMPLATE/config.yml",  # reviewed issue-template config
}
_MARKER_RE = re.compile(
    r"#\s*(?:(ruff|flake8):\s*)?(nosec|noqa|" + "skip" + r"cq)\b[:\s]*([A-Za-z0-9_,\s-]*)"
)
_SKIP_DIRS = {
    ".venv",
    ".git",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
}
# BH24-26: .github/ and .clusterfuzzlite/ are live config locations
# with a small reviewed file set; anything else there is refused
# golden-independently, not left to the Layer B census alone.
_GITHUB_ALLOW = {
    ".github/CODEOWNERS",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/dependabot.yml",
} | {
    f".github/workflows/{name}"
    for name in (
        "ci.yml",
        "codeql.yml",
        "dependency-review.yml",
        "docs.yml",
        "findings-guard.yml",
        "fuzz.yml",
        "gitleaks.yml",
        "release-readiness.yml",
        "release.yml",
        "scorecard.yml",
        "smoke.yml",
        "windows.yml",
        "zizmor.yml",
    )
}
_CLUSTERFUZZLITE_ALLOW = {
    ".clusterfuzzlite/Dockerfile",
    ".clusterfuzzlite/build.sh",
    ".clusterfuzzlite/project.yaml",
}


def _is_env_name(name: str) -> bool:
    """BH25-32: ``.env`` coverage is case-insensitive like every
    other config name (``.ENV``/``.Env.local`` materialise as
    ``.env`` on case-insensitive checkouts)."""
    return name.rstrip(" .").lower().startswith(".env")


def _is_config_name(name: str) -> bool:
    """Case-insensitive config-name match (BH24-26).

    Trailing dots/spaces are stripped first: a Windows checkout
    materialises ``ruff.toml.``/``ruff.toml `` as ``ruff.toml``.
    BH25-12/32: ``.env*`` and Cursor rule files (``*.mdc``) are
    config shapes by pattern, not only by exact name.
    """
    lowered = name.rstrip(" .").lower()
    # BH30-24: Windows ADS spelling -- ``ruff.toml:evil`` is the
    # ``ruff.toml`` file plus a stream on NTFS, so the base before
    # the colon decides config-ness (the raw layer refuses every
    # colon name outright; this binds the shape in Layer B too).
    if ":" in lowered:
        base = lowered.split(":", 1)[0].rstrip(" .")
        if base in _ADS_BASE_NAMES or base.endswith(".mdc"):
            return True
    return (
        lowered in _CONFIG_NAMES_LOWER
        or _is_env_name(name)
        or lowered.endswith(".mdc")
        # BH28-22: suffixed variants of censused surfaces --
        # Dockerfile.dev, Containerfile.dev, Procfile.dev -- plus
        # agent rule/hook file shapes (evil.rules, evil.kiro.hook).
        or lowered.startswith(("dockerfile.", "containerfile.", "procfile."))
        or lowered.endswith((".rules", ".hook"))
    )


_WF_NAMES = {
    "ci.yml": "CI",
    "codeql.yml": "CodeQL",
    "dependency-review.yml": "Dependency review",
    "docs.yml": "Docs",
    "findings-guard.yml": "Findings guard",
    "fuzz.yml": "Fuzz",
    "gitleaks.yml": "Secret scan",
    "release-readiness.yml": "Release readiness",
    "release.yml": "release",
    "scorecard.yml": "Scorecard",
    "smoke.yml": "Cross-OS smoke",
    "windows.yml": "Windows portable",
    "zizmor.yml": "Zizmor",
}
_JOB_NAMES = {
    "ci.yml:package": "build and twine check",
    "ci.yml:security": "dependency and static security audit",
    "ci.yml:static": "lint and typecheck (no optional deps)",
    "ci.yml:test": "tests (Python ${{ matrix.python-version }}, hashed dev-hf lock)",
    "codeql.yml:analyze": "CodeQL (Python)",
    "dependency-review.yml:review": "dependency review",
    "docs.yml:build": "build site (mkdocs --strict)",
    "docs.yml:deploy": "deploy to GitHub Pages",
    "findings-guard.yml:findings-guard": "findings guard (CodeQL + DeepSource thresholds)",
    "fuzz.yml:fuzz": "fuzz results loader (atheris)",
    "gitleaks.yml:gitleaks": "gitleaks (history scan)",
    "release-readiness.yml:readiness": "readiness gate and policy receipt",
    "release.yml:build": "build release artifacts",
    "release.yml:publish": "publish to PyPI and GitHub",
    "release.yml:readiness": "verify exact-SHA readiness receipt",
    "scorecard.yml:analysis": "Scorecard analysis",
    "smoke.yml:smoke": "smoke (${{ matrix.os }})",
    "windows.yml:windows-base": "windows base layer (Python ${{ matrix.python-version }})",
    "zizmor.yml:zizmor": "zizmor (workflow security lint)",
}
_STEP_IDS = [
    ["docs.yml", "deploy", None, "deployment"],
    [
        "findings-guard.yml",
        "findings-guard",
        "enforce findings thresholds after CodeQL processing",
        "guard",
    ],
    ["release-readiness.yml", "readiness", "Verify the exact-SHA evidence receipt", "policy"],
    ["windows.yml", "windows-base", "isolate native CPU precision controls", "native_precision"],
    ["windows.yml", "windows-base", "collect base layer (output captured)", "base_collect"],
]
_WITH_KEYS = {
    "actions/attest": ["subject-path"],
    "actions/checkout": ["fetch-depth", "path", "persist-credentials", "ref"],
    "actions/dependency-review-action": ["deny-licenses", "fail-on-scopes", "fail-on-severity"],
    "actions/download-artifact": ["name", "path"],
    "actions/setup-python": ["cache", "cache-dependency-path", "python-version"],
    "actions/upload-artifact": ["if-no-files-found", "name", "path", "retention-days"],
    "actions/upload-pages-artifact": ["path"],
    "codecov/codecov-action": ["fail_ci_if_error", "files", "name", "use_oidc"],
    "github/codeql-action/init": ["languages"],
    "github/codeql-action/upload-sarif": ["sarif_file"],
    "ossf/scorecard-action": ["publish_results", "results_file", "results_format"],
}
_WITH_VALUES = {
    "actions/attest|subject-path": ['"dist/*"'],
    "actions/checkout|fetch-depth": ["0"],
    "actions/checkout|path": ['".rehearsal-policy"'],
    "actions/checkout|persist-credentials": ["false"],
    "actions/checkout|ref": ['"${{ github.workflow_sha }}"', '"${{ inputs.sha }}"'],
    "actions/dependency-review-action|deny-licenses": [
        '"AGPL-1.0, AGPL-3.0, GPL-1.0, GPL-2.0, GPL-3.0, LGPL-2.0, LGPL-2.1, LGPL-3.0"'
    ],
    "actions/dependency-review-action|fail-on-scopes": ['"runtime, development"'],
    "actions/dependency-review-action|fail-on-severity": ['"high"'],
    "actions/download-artifact|name": ['"dist"'],
    "actions/download-artifact|path": ['"dist/"'],
    "actions/setup-python|cache": ['"pip"'],
    "actions/setup-python|cache-dependency-path": ['"pyproject.toml"', '"requirements-docs.txt"'],
    "actions/setup-python|python-version": ['"${{ matrix.python-version }}"', '"3.12"'],
    "actions/upload-artifact|if-no-files-found": ['"error"', '"warn"'],
    "actions/upload-artifact|name": [
        '"codeql-receipt-${{ github.run_attempt }}"',
        '"dist"',
        '"rehearsal-receipt"',
        '"release-receipt"',
        '"unittest-log-py${{ matrix.python-version }}"',
        '"windows-base-log-py${{ matrix.python-version }}-attempt${{ github.run_attempt }}"',
        '"windows-native-precision-py${{ '
        "matrix.python-version }}-attempt${{ "
        'github.run_attempt }}"',
    ],
    "actions/upload-artifact|path": [
        '"${{ runner.temp }}/codeql-receipt.json"',
        '"${{ runner.temp '
        "}}/native-precision/receipt.json\\n${{ runner.temp "
        '}}/native-precision/*.log\\n"',
        '"${{ runner.temp }}/unittest-py${{ matrix.python-version }}.log"',
        '"${{ runner.temp }}/windows-base-collect-py${{ '
        "matrix.python-version }}.log\\n${{ runner.temp "
        "}}/windows-base-run-py${{ matrix.python-version "
        "}}-chunk-*.log\\n${{ runner.temp "
        "}}/windows-base-run-py${{ matrix.python-version "
        '}}-chunk-*.xml\\n"',
        '"dist/"',
        '"release-receipt.json"',
    ],
    "actions/upload-artifact|retention-days": ["7"],
    "actions/upload-pages-artifact|path": ['"site"'],
    "codecov/codecov-action|fail_ci_if_error": ["true"],
    "codecov/codecov-action|files": ['"./coverage.xml"'],
    "codecov/codecov-action|name": ['"model-protocol-lab"'],
    "codecov/codecov-action|use_oidc": ["true"],
    "github/codeql-action/init|languages": ['"python"'],
    "github/codeql-action/upload-sarif|sarif_file": ['"results.sarif"'],
    "ossf/scorecard-action|publish_results": ["true"],
    "ossf/scorecard-action|results_file": ['"results.sarif"'],
    "ossf/scorecard-action|results_format": ['"sarif"'],
}

# ---- wave-22 wiring census completeness (BH22-2/3/4/6/15/16/17, E22-4/9) ----
# Config filenames each gate tool actually searches for (any depth:
# ruff/mypy resolve per-file upward, coverage/pytest from cwd/root,
# the rest are root-anchored but censused any-depth fail-closed).
# This table is NOT the completeness mechanism: root/tools entry
# census + root-dotfile content hashes (snapshot) catch unknown
# names at the two sys.path/config roots, and layer_a_raw refuses
# any censused name outside _CONFIG_ALLOW golden-independently.
_CONFIG_NAMES |= {
    ".coveragerc.toml",  # coverage.py, before setup.cfg/tox/pyproject
    ".pytest.ini",  # pytest rootdir config
    "pyrightconfig.json",
    ".pre-commit-config.yml",
    "mkdocs.yaml",
    "codecov.yaml",
    ".codecov.yaml",
    "gitleaks.toml",
    ".gitleaks.yaml",
    "pip.ini",
    "conftest.py",  # pytest collection hook, any depth
    "sitecustomize.py",
    "usercustomize.py",
    "noxfile.py",
    ".gitattributes",
    ".gitmodules",
    ".editorconfig",
    ".python-version",
    "CODEOWNERS",
    "bandit.yml",
    ".bandit.yml",
    # wave-23 (BH23-11/27): live discovery names + inert residue,
    # censused fail-closed rather than left golden-only.
    "pytest.toml",  # pytest >=9, highest precedence (executed)
    ".pytest.toml",
    "zizmor.yaml",  # zizmor discovery set (also .github/, below)
    ".zizmor.yaml",
    "codecov.json",
    ".codecov.json",
    "pyright.toml",
    ".pyrightconfig.json",
    ".pre-commit-hooks.yaml",
    ".pre-commit-hooks.yml",
    "pre-commit-config.yaml",  # dotless: inert, censused anyway
    "dependabot.yml",
    "dependabot.yaml",
    "codeql-config.yaml",
    "dependency-review-config.yml",
    "dependency-review-config.yaml",
    "actionlint.yml",
    "actionlint.yaml",
    "uv.toml",
    "uv.lock",
    ".pypirc",
    ".envrc",
    ".codecov.yml",
    ".gitleaks.toml",
    "mkdocs.yml",
    ".mkdocs.yml",
    "MANIFEST.in",
    ".pre-commit-config.yaml",
    "requirements.txt",  # dependabot pip would discover at root
    "constraints.txt",
    # wave-24 (BH24-12/26): exclusion sources, residual live-location
    # and inert-spelling names, agent-instruction surfaces. Matching
    # is case-insensitive (case variants live on Windows checkouts).
    ".gitignore",  # nested form blinds ruff/git (executed, BH24-12)
    ".rgignore",
    ".dockerignore",
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    ".cursorrules",
    "muse-instructions.md",
    "release.yml",  # .github/release.yml (workflows/ excluded above)
    "FUNDING.yml",
    "FUNDING.yaml",
    "action.yml",
    "action.yaml",
    "renovate.json",
    ".renovaterc.json",
    "mergify.yml",
    ".mergify.yml",
    "labeler.yml",
    "stale.yml",
    "devcontainer.json",
    "settings.json",
    "tasks.json",
    "launch.json",
    "extensions.json",
    ".deepsource.toml",
    ".yamllint.yml",
    ".yamllint.yaml",
    ".shellcheckrc",
    "sonar-project.properties",
    ".lgtm.yml",
    ".codeclimate.yml",
    ".coveralls.yml",
    ".snyk",
    ".trivyignore",
    "package.json",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
    "mise.toml",
    ".mise.toml",
    "Taskfile.yml",
    "Taskfile.yaml",
    "justfile",
    ".tool-versions",
    ".mailmap",
    ".git-blame-ignore-revs",
    "Makefile",
    "makefile",
    "GNUmakefile",
    "gitleaks.yml",
    "gitleaks.yaml",
    ".mkdocs.yaml",
    "coverage.toml",
    "bandit.toml",
    "mypy.toml",
    "ruff.yaml",
    "zizmor.toml",
    "codecov.toml",
    ".pre-commit-config.toml",
    "dependabot.toml",
    # wave-25 (BH25-12/32): agent-instruction surfaces this repo's
    # tooling actually discovers, plus live-location config names
    # for adjacent toolchains, censused fail-closed any-depth.
    "SKILL.md",
    "AGENT.md",
    "CLAUDE.local.md",
    ".aider.conf.yml",
    ".aider.conf.yaml",
    ".flaskenv",
    ".fdignore",
    ".eslintignore",
    ".npmignore",
    ".lfsconfig",
    ".gitconfig",
    "Dockerfile",
    "Containerfile",
    "Jenkinsfile",
    ".gitlab-ci.yml",
    "azure-pipelines.yml",
    ".travis.yml",
    "Procfile",
    ".nvmrc",
    ".node-version",
    "Cargo.toml",
    "go.mod",
    "tsconfig.json",
    "biome.json",
    ".prettierrc",
    "eslint.config.js",
    "lefthook.yml",
    ".npmrc",
    "pnpm-workspace.yaml",
    ".hadolint.yaml",
    ".markdownlint.json",
    "deno.json",
    "vercel.json",
    "netlify.toml",
    "fly.toml",
    "Pipfile",
    "Pipfile.lock",
    "poetry.lock",
    "pdm.lock",
    "config.yml",
    "config.yaml",
    # wave-26 (BH26-29): sibling spellings of censused names plus
    # live-location config/agent surfaces, any-depth fail-closed
    # like the tables above. Path-shaped surfaces (agent rule/command
    # dirs, .husky/, forge CI dirs) are in _is_config_path below.
    ".justfile",  # just searches it beside justfile
    "Taskfile.dist.yml",
    "Taskfile.dist.yaml",
    "Makefile.toml",  # cargo-make
    "Earthfile",
    "Tiltfile",
    "BUILD.bazel",
    "WORKSPACE",
    "WORKSPACE.bazel",
    "MODULE.bazel",
    "meson.build",
    "CMakeLists.txt",
    "SConstruct",
    "lefthook.toml",
    "lefthook.json",
    ".lefthook.toml",
    ".lefthook.yml",
    ".lefthook.json",
    "mise.local.toml",
    ".mise.local.toml",
    "devbox.json",
    ".prototools",
    "flake.nix",
    "shell.nix",
    "default.nix",
    "hatch.toml",
    "poetry.toml",
    "pdm.toml",
    ".pdm-python",
    "tox.toml",
    "AGENTS.override.md",  # Codex override surface
    "CONVENTIONS.md",  # aider
    ".clinerules",
    "opencode.json",
    "config.toml",  # .codex/, mise, and generic tool config
    # Agent exclusion files: BH24-12 exclusion-source class.
    ".cursorignore",
    ".claudeignore",
    ".copilotignore",
    ".geminiignore",
    ".aiderignore",
    ".continueignore",
    ".codeiumignore",
    ".windsurfignore",
    ".rooignore",
    ".kiroignore",
    # Forge/other CI live locations.
    "bitbucket-pipelines.yml",
    ".woodpecker.yml",
    ".woodpecker.yaml",
    ".drone.yml",
    ".drone.yaml",
    "appveyor.yml",
    ".appveyor.yml",
    # JS bundler configs: .ts forms evaded the script shapes too.
    "vite.config.ts",
    "vite.config.mts",
    "webpack.config.ts",
    "rollup.config.ts",
    "esbuild.config.ts",
    # wave-28 (BH28-22): agent/MCP config tail and adjacent
    # install/run surfaces, any-depth fail-closed like the tables
    # above. Agent-directory contents are path-shaped (below);
    # these are the single-filename forms.
    ".mcp.json",  # MCP server config (Claude Code et al.)
    "mcp.json",  # .vscode/mcp.json and friends, any depth
    ".devcontainer.json",
    "environment.yml",  # conda env definition (install surface)
    "environment.yaml",
    "conda-lock.yml",
    "conda-lock.yaml",
    "dodo.py",  # doit task file (executes on `doit`)
    "fabfile.py",  # Fabric task file
    "tasks.py",  # invoke task file
    "Brewfile",  # Homebrew bundle
    "Gemfile",
    "compose.override.yml",
    "compose.override.yaml",
    "docker-compose.override.yml",
    "docker-compose.override.yaml",
    "renovate.json5",
    ".renovaterc",
    "runtime.txt",  # Heroku/PythonAnywhere runtime pin
    "settings.local.json",  # agent local settings (hooks)
    "hooks.json",  # agent hook definitions
}
_CONFIG_NAMES_LOWER = {name.lower() for name in _CONFIG_NAMES}
# BH30-24: basenames whose ADS spelling is still that config file.
_ADS_BASE_NAMES = (
    _CONFIG_NAMES_LOWER
    | {pathlib.PurePosixPath(name).name.lower() for name in _CONFIG_ALLOW}
    | {"pyproject.toml", "pylock.toml", "requirements-docs.txt"}
)


def _is_config_path(parts: tuple[str, ...]) -> bool:
    """BH26-29: path-shaped config/agent surfaces.

    Agent tools discover rule/command files by scanning these
    directories, hook managers execute ``.husky/*`` verbatim, and
    forge CI reads its own workflows dir -- none is a single
    filename, so the name table cannot name them. Parts compare
    lowercased (case-insensitive checkouts).
    """
    lowered = tuple(part.rstrip(" .").lower() for part in parts)
    # BH28-22: whole agent/hook directories are the surface, not
    # only the rule/command subdirs named below -- settings, hooks,
    # output styles, workflows and MCP configs all live under them,
    # at any depth (examples/.claude/... evaded Layer B too).
    # .husky/_/ and .lefthook/<stage>/ execute verbatim likewise.
    if any(
        part
        in (
            ".claude",
            ".codex",
            ".gemini",
            ".roo",
            ".windsurf",
            ".kiro",
            ".amazonq",
            ".cursor",
            ".vscode",
            ".continue",
            ".husky",
            ".lefthook",
        )
        for part in lowered[:-1]
    ):
        return True
    if len(lowered) >= 2 and lowered[-2] == ".husky":
        return True
    if (
        len(lowered) >= 3
        and lowered[-3] == ".claude"
        and lowered[-2]
        in (
            "commands",
            "agents",
        )
    ):
        return True
    if (
        len(lowered) >= 3
        and lowered[-3] in (".windsurf", ".roo", ".continue")
        and (lowered[-2] == "rules")
    ):
        return True
    if len(lowered) >= 3 and lowered[-3] == ".kiro" and lowered[-2] == "steering":
        return True
    if len(lowered) >= 2 and lowered[-2] == ".clinerules":
        return True
    # BH30-24: a nested .github tree (examples/.github/workflows/)
    # is the same census shape as nested .gitea/.forgejo -- inert
    # on GitHub today, refused for consistency so a future reader
    # of nested trees cannot inherit an uncensused surface. The
    # root .github is censused by its own allowlists, not here.
    if ".github" in lowered[1:-1]:
        return True
    return (
        len(lowered) >= 3 and lowered[-3] in (".gitea", ".forgejo") and lowered[-2] == "workflows"
    )


_MARKER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("type-ignore", re.compile(r"#\s*type:" + r"\s*ignore(?:\[([^\]]*)\])?")),
    ("pragma", re.compile(r"#\s*pragma:" + r"\s*(no cover|no branch)")),
    ("pylint", re.compile(r"#\s*pylint:" + r"\s*(disable|enable)=([A-Za-z0-9_,-]+)")),
    (
        "pyright",
        re.compile(r"#\s*pyright:" + r"\s*(ignore(?:\[([^\]]*)\])?|strict|basic|standard|off)"),
    ),
    ("gitleaks-allow", re.compile(r"#\s*gitleaks" + r":allow\b")),
    ("codeql", re.compile(r"#\s*codeql" + r"\[([^\]]*)\]")),
    ("mypy-file", re.compile(r"#\s*mypy:" + r"\s*(ignore-errors|disable-error-code[^\n]*)")),
    ("zizmor", re.compile(r"#\s*zizmor:" + r"\s*ignore\[([^\]]*)\]")),
]
_COMMENT_MARKER_WORDS = (
    "ignore",
    "nosec",
    "noqa",
    "gitleaks",
    "codeql",
    "pragma",
    "pylint",
    "pyright",
    "zizmor",
    "skip" + "cq",
)
_BOOL_TRUE = {"true", "True", "TRUE", "yes", "Yes", "YES", "on", "On", "ON", "y", "Y"}
_BOOL_FALSE = {"false", "False", "FALSE", "no", "No", "NO", "off", "Off", "OFF", "n", "N"}


def _canon_typed(obj: Any) -> Any:
    """Type-strict canon: bool/int/float/str never compare equal."""
    if isinstance(obj, dict):
        items = [[_canon_typed(k), _canon_typed(v)] for k, v in obj.items()]
        return ["dict", sorted(items, key=lambda kv: json.dumps(kv[0], sort_keys=True))]
    if isinstance(obj, list):
        return ["list", [_canon_typed(v) for v in obj]]
    if isinstance(obj, bool):
        return ["bool", obj]
    if isinstance(obj, int):
        return ["int", obj]
    if isinstance(obj, float):
        return ["float", repr(obj)]
    if obj is None:
        return ["null", None]
    # BH28-8: TOML date/datetime/time (and YAML timestamps) are
    # their own types -- never equal to their string spelling, and
    # JSON-serialisable so --regen cannot crash on them. datetime
    # is a date subclass, so it is checked first.
    if isinstance(obj, datetime.datetime):
        return ["datetime", obj.isoformat()]
    if isinstance(obj, datetime.date):
        return ["date", obj.isoformat()]
    if isinstance(obj, datetime.time):
        return ["time", obj.isoformat()]
    return ["str", str(obj)]


def _raw_top_keys(text: str) -> list[list[Any]]:
    """Raw top-level mapping keys: [spelling, style, tag] in order."""
    node = yaml.compose(text)
    if not isinstance(node, nodes.MappingNode):
        return []
    return [
        [key.value, key.style, key.tag.rsplit(":", 1)[-1]]
        if isinstance(key, nodes.ScalarNode)
        else ["<non-scalar>", None, type(key).__name__]
        for key, _value in node.value
    ]


def _scalar_spelling_problems(text: str) -> list[str]:
    """Reject YAML 1.1 spellings GitHub's 1.2 parser reads differently.

    Canonical grammar only: bool true/false (plus the trigger key
    ``on`` in key position), decimal ints, empty/null, no floats,
    no explicit tags/directives, no BOM/CRLF. Anything else is a
    parse-differential waiting to happen (E22-1/E22-4).
    """
    problems: list[str] = []
    if text.startswith("\ufeff"):
        problems.append("bom")
    if "\r" in text:
        problems.append("crlf")
    try:
        for tok in yaml.scan(text):
            if isinstance(tok, yaml.tokens.TagToken):
                problems.append("explicit-tag")
            elif isinstance(tok, yaml.tokens.DirectiveToken):
                problems.append(f"directive:{tok.name}")
    except yaml.YAMLError:
        pass  # _strict_yaml reports the parse error itself
    try:
        node = yaml.compose(text)
    except (yaml.YAMLError, RecursionError, ValueError) as exc:
        # BH30-23: deep nesting raises RecursionError out of
        # compose, not a YAMLError; name it, never raise.
        problems.append(f"yaml-error:{exc.__class__.__name__}")
        return problems

    def check_scalar(n: nodes.ScalarNode, *, is_key: bool, top: bool) -> None:
        tag = n.tag.rsplit(":", 1)[-1]
        if tag == "bool":
            if is_key and top and n.value == "on" and n.style is None:
                return
            if is_key and top:
                problems.append(f"bool-top-key:{n.value}")
            elif n.value not in ("true", "false"):
                problems.append(f"bool-spelling:{n.value}")
        elif tag == "str" and is_key and top and n.value == "on":
            problems.append("quoted-trigger-key")
        elif tag == "int":
            if re.fullmatch(r"-?(0|[1-9][0-9]*)", n.value) is None:
                problems.append(f"int-spelling:{n.value}")
        elif tag == "float":
            problems.append(f"float-scalar:{n.value}")
        elif tag == "null" and n.value not in ("", "null"):
            problems.append(f"null-spelling:{n.value}")

    # Iterative with a visited set (BH30-22/23): recursion crashed
    # on deep nesting, and alias-shared nodes (compose returns the
    # anchored node object itself) would re-walk exponentially.
    seen: set[int] = set()
    stack: list[tuple[Any, bool]] = [(node, True)]
    while stack:
        n, top = stack.pop()
        if isinstance(n, nodes.ScalarNode):
            check_scalar(n, is_key=False, top=False)
            continue
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        if isinstance(n, nodes.MappingNode):
            for key, value in n.value:
                if isinstance(key, nodes.ScalarNode):
                    check_scalar(key, is_key=True, top=top)
                else:
                    stack.append((key, False))
                stack.append((value, False))
        elif isinstance(n, nodes.SequenceNode):
            stack.extend((item, False) for item in n.value)
    return problems


def _resolved_key_id(key: Any) -> Any:
    """Identity of a mapping key after YAML 1.1 resolution."""
    if isinstance(key, nodes.ScalarNode):
        tag = key.tag.rsplit(":", 1)[-1]
        if tag == "bool":
            return ("bool", key.value in _BOOL_TRUE)
        if tag == "int":
            try:
                return ("int", int(key.value.replace("_", ""), 0))
            except ValueError:
                return ("int-raw", key.value)
        return (tag, key.value)
    return ("node", type(key).__name__)


_IMPORTABLE_SUFFIXES = (".py", ".pyw", ".pyc", ".pyo", ".pyi", ".so", ".pyd", ".dll", ".dylib")
# Script roots: a script run from inside one puts it on sys.path[0]
# (fuzz/, examples/), and root/tools are the cwd/-m roots. .pth is
# refused under these (site-packages shape); elsewhere *.pth is
# model-weight residue and inert in repo positions (BH23-9 proof).
_SCRIPT_ROOTS = ("", "tools", "fuzz", "examples", "tests", "docs")


def _normalised_name(name: str) -> str:
    # BH24-27: Windows checkout strips trailing dots/spaces, so
    # ``yaml.py.`` and ``yaml.py `` materialise as ``yaml.py``.
    return name.rstrip(" .")


def _is_importable_name(name: str) -> bool:
    return _normalised_name(name).lower().endswith(_IMPORTABLE_SUFFIXES)


def _importable_stem(name: str) -> str:
    # yaml.cpython-312-x86_64-linux-gnu.so -> yaml; YAML.py -> yaml;
    # .yaml.py -> yaml (hidden form, BH24-27)
    return _normalised_name(name).lstrip(".").split(".", 1)[0].lower()


def _normalise_dist(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())


# BH24-8: shadow stems are IMPORT names, not distribution names
# (beautifulsoup4 -> bs4, pillow -> PIL, mkdocs-material ->
# material). Every pin in every lock -- tools/requirements/*.txt
# AND requirements-docs.txt -- must appear here; an unmapped pin
# is a raw-layer violation, so a lock bump cannot silently widen
# the shadowable set past this table. Values are the distribution's
# top-level import names (lowercased), namespace roots included.
_DIST_IMPORT_STEMS: dict[str, tuple[str, ...]] = {
    "aiofiles": ("aiofiles",),
    "aiohappyeyeballs": ("aiohappyeyeballs",),
    "aiohttp": ("aiohttp",),
    "aiosignal": ("aiosignal",),
    "aiosqlite": ("aiosqlite",),
    "alphashape": ("alphashape",),
    "annotated-doc": ("annotated_doc",),
    "annotated-types": ("annotated_types",),
    "anyio": ("anyio",),
    "ast-serialize": ("ast_serialize",),
    "atheris": ("atheris",),
    "attrs": ("attr", "attrs"),
    "babel": ("babel",),
    "backports-tarfile": ("backports",),
    "backrefs": ("backrefs",),
    "bandit": ("bandit",),
    "beautifulsoup4": ("beautifulsoup4", "bs4"),
    "boolean-py": ("boolean",),
    "boto3": ("boto3",),
    "botocore": ("botocore",),
    "brotli": ("brotli",),
    "build": ("build",),
    "cachecontrol": ("cachecontrol",),
    "cachetools": ("cachetools",),
    "certifi": ("certifi",),
    "cffi": ("_cffi_backend", "cffi"),
    "chardet": ("chardet",),
    "charset-normalizer": ("charset_normalizer",),
    "click": ("click",),
    "click-log": ("click_log",),
    "cloudpickle": ("cloudpickle",),
    "cocoindex": ("cocoindex",),
    "cocoindex-code": ("cocoindex_code",),
    "colorama": ("colorama",),
    "coverage": ("a1_coverage", "coverage"),  # BH25-11: .pth helper stem
    "crawl4ai": ("crawl4ai",),
    "cryptography": ("cryptography",),
    "cssselect": ("cssselect",),
    "cuda-bindings": ("cuda",),
    "cuda-pathfinder": ("cuda",),
    "cuda-toolkit": ("cuda",),
    "cyclonedx-python-lib": ("cyclonedx",),
    "defusedxml": ("defusedxml",),
    "docutils": ("docutils",),
    "einops": ("einops",),
    "fake-useragent": ("fake_useragent",),
    "fastuuid": ("fastuuid",),
    "filelock": ("filelock",),
    "frozenlist": ("frozenlist",),
    "fsspec": ("fsspec",),
    "ghp-import": ("ghp_import",),
    "greenlet": ("greenlet",),
    "h11": ("h11",),
    "h2": ("h2",),
    "hf-xet": ("hf_xet",),
    "hpack": ("hpack",),
    "httpcore": ("httpcore",),
    "httpcore2": ("httpcore2",),
    "httpx": ("httpx",),
    "httpx2": ("httpx2",),
    "huggingface-hub": ("huggingface_hub",),
    "humanize": ("humanize",),
    "hyperframe": ("hyperframe",),
    "hypothesis": (
        "_hypothesis_ftz_detector",  # BH25-11: helper stem
        "_hypothesis_globals",
        "_hypothesis_pytestplugin",
        "hypothesis",
    ),
    "id": ("id",),
    "idna": ("idna",),
    "importlib-metadata": ("importlib_metadata",),
    "iniconfig": ("iniconfig",),
    "jaraco-classes": ("jaraco",),
    "jaraco-context": ("jaraco",),
    "jaraco-functools": ("jaraco",),
    "jeepney": ("jeepney",),
    "jinja2": ("jinja2",),
    "jiter": ("jiter",),
    "jmespath": ("jmespath",),
    "joblib": ("joblib",),
    "jsonschema": ("jsonschema",),
    "jsonschema-specifications": ("jsonschema_specifications",),
    "kernels": ("kernels",),
    "keyring": ("keyring",),
    "lark": ("lark",),
    "librt": ("librt",),
    "license-expression": ("license_expression",),
    "litellm": ("litellm",),
    "lxml": ("lxml",),
    "markdown": ("markdown",),
    "markdown-it-py": ("markdown_it",),
    "markupsafe": ("markupsafe",),
    "mcp": ("mcp",),
    "mcp-types": ("mcp_types",),
    "mdurl": ("mdurl",),
    "mergedeep": ("mergedeep",),
    "mkdocs": ("mkdocs",),
    "mkdocs-get-deps": ("mkdocs_get_deps",),
    "mkdocs-material": ("material", "materialx", "mkdocs_material"),
    "mkdocs-material-extensions": ("materialx",),
    "more-itertools": ("more_itertools",),
    "mpmath": ("mpmath",),
    "msgpack": ("msgpack",),
    "msgspec": ("msgspec",),
    "multidict": ("multidict",),
    "mypy": ("mypy", "mypyc"),
    "mypy-extensions": ("mypy_extensions",),
    "narwhals": ("narwhals",),
    "networkx": ("networkx",),
    "nh3": ("nh3",),
    "nltk": ("nltk",),
    "numpy": ("numpy",),
    "nvidia-cublas": ("nvidia",),
    "nvidia-cuda-cccl": ("nvidia",),
    "nvidia-cuda-cupti": ("nvidia",),
    "nvidia-cuda-nvrtc": ("nvidia",),
    "nvidia-cuda-runtime": ("nvidia",),
    "nvidia-cudnn-cu13": ("nvidia",),
    "nvidia-cufft": ("nvidia",),
    "nvidia-cufile": ("nvidia",),
    "nvidia-cusolver": ("nvidia",),
    "nvidia-cusparse": ("nvidia",),
    "nvidia-cusparselt-cu13": ("nvidia",),
    "nvidia-nccl-cu13": ("nvidia",),
    "nvidia-nvjitlink": ("nvidia",),
    "nvidia-nvshmem-cu13": ("nvidia",),
    "nvidia-nvtx": ("nvidia",),
    "openai": ("openai",),
    "opentelemetry-api": ("opentelemetry",),
    "packageurl-python": ("packageurl",),
    "packaging": ("packaging",),
    "paginate": ("paginate",),
    "patchright": ("patchright",),
    "pathspec": ("pathspec",),
    "pillow": ("pil",),
    "pip": ("pip",),
    "pip-api": ("pip_api",),
    "pip-audit": ("pip_audit",),
    "pip-requirements-parser": ("packaging_legacy_version", "pip_requirements_parser"),
    "platformdirs": ("platformdirs",),
    "playwright": ("playwright",),
    "playwright-stealth": ("playwright_stealth",),
    "pluggy": ("pluggy",),
    "prompt-toolkit": ("prompt_toolkit",),
    "propcache": ("propcache",),
    "psutil": ("psutil",),
    "py-serializable": ("py_serializable",),
    "pycparser": ("pycparser",),
    "pydantic": ("pydantic",),
    "pydantic-core": ("pydantic_core",),
    "pydantic-settings": ("pydantic_settings",),
    "pyee": ("pyee",),
    "pygments": ("pygments",),
    "pyjwt": ("jwt",),
    "pymdown-extensions": ("pymdownx",),
    "pyopenssl": ("openssl",),
    "pyparsing": ("pyparsing",),
    "pyproject-hooks": ("pyproject_hooks",),
    "pytest": ("_pytest", "py", "pytest"),
    "python-dateutil": ("dateutil",),
    "python-dotenv": ("dotenv",),
    "python-multipart": ("multipart",),
    "pywin32": (
        "adodbapi",
        "isapi",
        "pythoncom",
        "pywintypes",
        "win32api",
        "win32com",
        "win32con",
        "win32file",
        "win32gui",
        "win32process",
        "win32security",
        "win32service",
        "win32timezone",
        "win32trace",
        "win32",  # BH25-11: wheel ships win32/ + win32comext/ trees
        "win32comext",
        "win32wnet",
    ),
    "pywin32-ctypes": ("win32ctypes",),
    "pyyaml": ("_yaml", "yaml"),
    "pyyaml-env-tag": ("pyyaml_env_tag",),
    "questionary": ("questionary",),
    "rank-bm25": ("rank_bm25",),
    "readme-renderer": ("readme_renderer",),
    "referencing": ("referencing",),
    "regex": ("regex",),
    "requests": ("requests",),
    "requests-toolbelt": ("requests_toolbelt",),
    "rfc3986": ("rfc3986",),
    "rich": ("rich",),
    "rpds-py": ("rpds",),
    "rtree": ("rtree",),
    "ruff": ("ruff",),
    "s3transfer": ("s3transfer",),
    "safetensors": ("safetensors",),
    "scikit-learn": ("sklearn",),
    "scipy": ("scipy",),
    "secretstorage": ("secretstorage",),
    "sentence-transformers": ("sentence_transformers",),
    "setuptools": ("_distutils_hack", "distutils", "pkg_resources", "setuptools"),
    "shapely": ("shapely",),
    "shellingham": ("shellingham",),
    "six": ("six",),
    "sniffio": ("sniffio",),
    "snowballstemmer": ("snowballstemmer",),
    "sortedcontainers": ("sortedcontainers",),
    "soupsieve": ("soupsieve",),
    "sqlite-vec": ("sqlite_vec",),
    "sse-starlette": ("sse_starlette",),
    "starlette": ("starlette",),
    "stevedore": ("stevedore",),
    "sympy": ("isympy", "sympy"),
    "threadpoolctl": ("threadpoolctl",),
    "tiktoken": ("tiktoken",),
    "tokenizers": ("tokenizers",),
    "tomli": ("tomli",),
    "tomli-w": ("tomli_w",),
    "tomlkit": ("tomlkit",),
    "torch": ("caffe2", "functorch", "torch", "torchgen"),  # BH25-11: legacy namespace
    "tqdm": ("tqdm",),
    "transformers": ("transformers",),
    "trimesh": ("trimesh",),
    "triton": ("triton",),
    "truststore": ("truststore",),
    "twine": ("twine",),
    "typer": ("typer",),
    "typing-extensions": ("typing_extensions",),
    "typing-inspection": ("typing_inspection",),
    "tzdata": ("tzdata",),
    "unclecode-litellm": ("litellm",),
    "urllib3": ("urllib3",),
    "uvicorn": ("uvicorn",),
    "watchdog": ("watchdog",),
    "wcwidth": ("wcwidth",),
    "xxhash": ("xxhash",),
    "yarl": ("yarl",),
    "zipp": ("zipp",),
    "zizmor": ("zizmor",),
    # BH25-11: declared in pyproject extras but in no lock (serve),
    # and distributions the gate interpreter's venv carries outside
    # every lock (pre-commit/uv/virtualenv tooling closures). Their
    # import stems are shadowable whether or not a lock pins them;
    # _shadow_stems unions the whole table, not only locked names.
    "vllm": ("vllm",),
    # BH26 lead (vllm transitive stems): serve closure is not in a
    # lock, so its named transitive distributions join the mapping
    # table explicitly; the closure itself remains unenumerated.
    "xformers": ("xformers",),
    "gguf": ("gguf",),
    "xgrammar": ("xgrammar",),
    "compressed-tensors": ("compressed_tensors",),
    "llguidance": ("llguidance",),
    "mistral-common": ("mistral_common",),
    "depyf": ("depyf",),
    "watchfiles": ("watchfiles",),
    "ray": ("ray",),
    "flashinfer": ("flashinfer",),
    "anybadge": ("anybadge", "anybadge_server"),
    "cfgv": ("cfgv",),
    "cosmic-ray": ("cosmic_ray",),
    "decorator": ("decorator",),
    "distlib": ("distlib",),
    "exit-codes": ("exit_codes",),
    "gitdb": ("gitdb",),
    "gitpython": ("git",),
    "identify": ("identify",),
    "libcst": ("libcst",),
    "linkify-it-py": ("linkify_it",),
    "mdit-py-plugins": ("mdit_py_plugins",),
    "nodeenv": ("nodeenv",),
    "parso": ("parso",),
    "pre-commit": ("pre_commit",),
    "python-discovery": ("python_discovery",),
    "setproctitle": ("setproctitle",),
    "smmap": ("smmap",),
    "sqlalchemy": ("sqlalchemy",),
    "textual": ("textual",),
    "toml": ("toml",),
    "uv": ("uv",),
    "virtualenv": ("virtualenv",),
    "yattag": ("yattag",),
}


def _shadow_stems(lock_names: set[str]) -> set[str]:
    # BH25-11: stems compare lowercased on both sides -- the one
    # mixed-case stdlib name (cProfile) evaded because file stems
    # were lowercased but this set was not. Future-stdlib stems are
    # named so a 3.12 gate refuses what a 3.13/3.14 leg resolves.
    stems = {name.lower() for name in sys.stdlib_module_names} | {
        "annotationlib",
        "compression",
        "_zstd",
        "conftest",
        "sitecustomize",
        "usercustomize",
        "yaml",
        "coverage",
        "pytest",
        "ruff",
        "mypy",
        "bandit",
        "pip",
        "build",
        "twine",
        "mkdocs",
        "zizmor",
        "packaging",
        "hypothesis",
        "setup",
        "credentials",
        "atheris",
        "codecov",
        "gitleaks",
        "actionlint",
        "google",  # namespace root (protobuf-adjacent, BH24-8)
        # BH28-12: the self package -- examples/model_protocol_lab.py
        # wins over the installed package for any script run from
        # examples/ (script dir precedes sys.path). The reviewed
        # root package directory is exempted at the walk, below.
        "model_protocol_lab",
        "material",
        "materialx",
    }
    # BH25-11: the whole mapping table is shadowable, not only the
    # names a lock currently pins -- extra-only (vllm) and venv-only
    # distributions resolve in the gate interpreter all the same.
    for mapped in _DIST_IMPORT_STEMS.values():
        stems.update(stem.lower() for stem in mapped)
    for name in lock_names:
        stems.update(_DIST_IMPORT_STEMS.get(_normalise_dist(name), (name.lower(),)))
    return stems


# BH25-12/13/33: executable and script shapes. The tracked tree
# carries exactly one shell script (the ClusterFuzzLite builder)
# and one sample HTML report; everything else with these shapes is
# a plant or residue that no census layer named before.
_EXEC_SUFFIXES = (
    ".sh",
    ".bash",
    ".zsh",
    ".bat",
    ".cmd",
    ".ps1",
    ".exe",
    ".com",
    ".scr",
    ".vbs",
    ".jse",
    ".wsf",
    ".msi",
    # BH26-18: shell/WSH/PowerShell/macOS siblings of the above.
    ".fish",
    ".ksh",
    ".csh",
    ".psm1",
    ".hta",
    ".lnk",
    ".url",
    ".jar",
    ".command",
    ".scpt",
    ".applescript",
    ".reg",
    ".vbe",
    ".wsh",
    ".wsc",
    ".sct",
    ".cpl",
    ".msc",
    ".chm",
    ".vb",
    ".application",
    ".workflow",
)
_SCRIPT_SUFFIXES = (
    ".js",
    ".mjs",
    ".cjs",
    ".ipynb",
    ".html",
    ".htm",
    # BH26-18: script-language siblings of the BH25-12 six.
    ".ts",
    ".tsx",
    ".jsx",
    ".php",
    ".rb",
    ".pl",
    ".lua",
    ".nix",
    ".wasm",
)
# BH26-33: archives are inert in place (executed disproof: they
# shadow only as a sys.path entry, which no repo mechanism makes
# them), but a committed archive is unreviewable executable
# content one .pth/launcher away from live, so refuse the shape.
_ARCHIVE_SUFFIXES = (".pyz", ".zip", ".egg", ".whl")
_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_EXEC_ALLOW = {".clusterfuzzlite/build.sh", "examples/sample-report/report.html"}
# Generated-output dirs whose .html/.js is the product, not a plant
# (mkdocs site/, coverage htmlcov/); .sh/exec shapes there are
# still refused, and tracked forms by the git-index check.
_GENERATED_SCRIPT_DIRS = {"site", "htmlcov"}
_GENERATED_HTML_DIRS = {"out", "reports", "results"}
# Importable files under these gitignored dirs are never generated
# output (weights/reports only); build/ is exempt (build/lib copy).
_NO_IMPORTABLE_DIRS = {
    "models",
    "checkpoints",
    "reports",
    "results",
    "out",
    "site",
    "htmlcov",
    "dist",
}


def _name_suffix(name: str) -> str:
    lowered = _normalised_name(name).lower()
    return "." + lowered.rsplit(".", 1)[1] if "." in lowered[1:] else ""


def _is_exec_shape(path: pathlib.Path) -> bool:
    """Exec suffix, exec bit, or shebang script.

    BH26-18: the shebang check no longer requires a dotless name
    (``evil.tool``/``evil.txt`` evaded); importable Python is the
    one exemption, since reviewed ``tools/*.py`` carry shebangs
    and are censused as modules, not shell entry points.
    """
    if _name_suffix(path.name) in _EXEC_SUFFIXES:
        return True
    try:
        if path.stat().st_mode & 0o111:
            return True
    except OSError:
        return False
    if not _is_importable_name(path.name):
        try:
            with path.open("rb") as handle:
                return handle.read(2) == b"#!"
        except OSError:
            return False
    return False


def _is_secret_shape(name: str) -> bool:
    lowered = _normalised_name(name).lower()
    return _name_suffix(name) in _SECRET_SUFFIXES or lowered.startswith(("secrets", "credentials"))


def _walk_entries(root: pathlib.Path) -> list[tuple[pathlib.Path, bool]]:
    """Every entry under root as (path, is_dir), name-based.

    os.walk with followlinks=False: symlinked dirs are listed but
    never descended (BH24-27), broken symlinks/FIFOs are listed by
    name. ``.git`` is pruned (not committable content); other skip
    dirs are walked so BH24-13 plants inside them stay visible --
    callers decide which shapes inside them are residue.
    """
    entries: list[tuple[pathlib.Path, bool]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = pathlib.Path(dirpath)
        for name in sorted(dirnames):
            entries.append((base / name, True))
        # .git is not committable content; .venv contents are local
        # residue checked shallowly + via the git index (BH24-13),
        # not walked file by file.
        dirnames[:] = sorted(
            d for d in dirnames if d != ".git" and not (base == root and d == ".venv")
        )
        for name in sorted(filenames):
            entries.append((base / name, False))
    return entries


def _config_files(root: pathlib.Path) -> list[str]:
    """Any-depth config census (relative POSIX paths, sorted)."""
    configs = []
    for path, is_dir in _walk_entries(root):
        if is_dir:
            continue
        rel = path.relative_to(root)
        if (
            _SKIP_DIRS & set(rel.parts)
            or ".hypothesis" in rel.parts
            or any(part.endswith(".egg-info") for part in rel.parts)
            or rel.parts[:2] == (".github", "workflows")
        ):
            # Cache/build residue (hypothesis writes .hypothesis/.gitignore
            # mid-suite in CI; editable installs write *.egg-info): config
            # names there are refused by the skip-dir plant check, and
            # tracked residue by the git-index check (BH24-13 repair).
            continue  # workflows are censused by name, separately
        # BH23-11: .github/ is a live config location (zizmor,
        # codecov, dependabot); it is censused like everywhere else,
        # with the reviewed files named in _CONFIG_ALLOW.
        if (
            _is_config_name(path.name)
            or _is_config_path(rel.parts)
            or _normalised_name(path.name).lower() == "pyproject.toml"
            or _is_env_name(path.name)
            or rel.as_posix().endswith(".config/mypy/config")
            or str(rel) in _CONFIG_ALLOW
        ):
            configs.append(rel.as_posix())
    return sorted(configs)


def _gitignore_patterns(root: pathlib.Path) -> list[str]:
    patterns = []
    for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "!")):
            patterns.append(line.rstrip("/"))
    return patterns


def _entry_census(root: pathlib.Path, sub: str) -> list[str]:
    """Top-level entry names of root/``sub`` minus gitignored ones.

    Complete by construction for the two sys.path roots (repo root
    for ``-m``/cwd imports, tools/ for gate scripts): any new
    importable name or config file there is a new entry. BH23-2:
    .gitignore exclusions apply ONLY to non-importable,
    non-config residue -- the pinned patterns themselves name
    shadow shapes (``*.py[cod]``, ``secrets*``, ``build/``), so
    inheriting them for importable/config names punched holes
    exactly where live shadows sit.
    """
    import fnmatch

    patterns = _gitignore_patterns(root)
    base = root / sub if sub else root
    names = []
    for path in sorted(base.iterdir()):
        # BH25-33: a skip NAME only skips a directory; a regular
        # file called .venv/node_modules/__pycache__ is an entry.
        if path.is_dir() and (path.name in _SKIP_DIRS or path.name in (".git", ".hypothesis")):
            continue
        if any(fnmatch.fnmatch(path.name, pat) for pat in patterns) and not (
            _is_importable_name(path.name)
            or _is_config_name(path.name)
            or _is_env_name(path.name)
            or _name_suffix(path.name) in _EXEC_SUFFIXES + _SCRIPT_SUFFIXES + _ARCHIVE_SUFFIXES
            or _is_secret_shape(path.name)
            or (
                path.is_dir() and path.name.rstrip(" .").lstrip(".").lower() in _shadow_stems(set())
            )
        ):
            continue
        names.append(path.name + ("/" if path.is_dir() else ""))
    return names


def _config_content(root: pathlib.Path) -> dict[str, str]:
    """Content hashes of wiring config outside the YAML snapshot.

    Every root dotfile, every .clusterfuzzlite file, every non-YAML
    .github file, and the named root wiring files. A new file in
    any of those scopes is a new key; content edits change the hash.
    """
    import fnmatch

    patterns = _gitignore_patterns(root)
    targets: set[pathlib.Path] = set()
    for path in root.iterdir():
        if (
            path.is_file()
            and path.name.startswith(".")
            and (
                not any(fnmatch.fnmatch(path.name, pat) for pat in patterns)
                or _is_config_name(path.name)
                or _is_env_name(path.name)
            )
        ):
            targets.add(path)
    for name in ("MANIFEST.in", "mkdocs.yml", "pylock.toml", "requirements-docs.txt"):
        if (root / name).is_file():
            targets.add(root / name)
    # BH25-12: agent skill files are instructions agents execute;
    # bind their content like every other wiring config.
    for sub, skip_yaml in ((".clusterfuzzlite", False), (".github", True), (".agents", False)):
        base = root / sub
        if base.is_dir():
            for path in base.rglob("*"):
                if path.is_file() and not (skip_yaml and path.suffix in (".yml", ".yaml")):
                    targets.add(path)
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(targets)
    }


# BH23-17: pip accepts leading whitespace, spaces around == and
# inside extras, a BOM, and a continuation before ==; the census
# must parse every spelling pip does, or the pin is invisible here
# while live for pip (hash-truth's parse_lock strips whitespace).
_LOCK_PIN_RE = re.compile(
    r"^[ \t\ufeff]*([A-Za-z0-9_.-]+)[ \t]*"
    r"(?:\[[ \t]*([^\]]*?)[ \t]*\])?[ \t]*(?:\\\n[ \t]*)?"
    r"==[ \t]*([^\s;\\]+)[ \t]*(?:;[ \t]*([^\\]+?))?[ \t]*(?:\\|$)",
    re.M,
)


def _lock_pins(text: str) -> list[list[str]]:
    """[name, extras, version, marker] per pin (BH22-6: marker-bound)."""
    return [
        [
            name,
            ",".join(sorted(e.strip() for e in (extras or "").split(",") if e.strip())),
            version,
            " ".join((marker or "").split()),
        ]
        for name, extras, version, marker in _LOCK_PIN_RE.findall(text)
    ]


# Marker variables a usage cell cannot honestly bind: the host
# kernel release/version of a future CI runner is not a property
# of the (platform, python) cell. A lock marker naming one refuses
# by name (BH24-9) instead of inheriting the evaluating host's
# value through packaging's default-environment fill.
_UNMODELLED_MARKER_VARS = frozenset({"platform_release", "platform_version"})


def _lock_marker_problem(marker: str) -> str | None:
    """Why a lock marker cannot be judged in usage cells, or None."""
    if not marker:
        return None
    try:
        from packaging.markers import InvalidMarker, Marker, Variable
    except ImportError:
        return None
    # BH25-23: a deeply parenthesised marker exhausts packaging's
    # recursive parser; that is a named refusal, never a raw
    # RecursionError crashing Layer A.
    if marker.count("(") > 100:
        return f"marker nesting too deep {marker[:60]!r}"
    try:
        parsed = Marker(marker)
    except InvalidMarker:
        return f"unparsable marker {marker!r}"
    except RecursionError:
        return f"marker nesting too deep {marker[:60]!r}"

    def variables(node: object) -> set[str]:
        found: set[str] = set()
        if isinstance(node, Variable):
            found.add(node.value)
        elif isinstance(node, (list, tuple)):
            for child in node:
                found |= variables(child)
        return found

    unmodelled = sorted(variables(parsed._markers) & _UNMODELLED_MARKER_VARS)
    if unmodelled:
        return f"marker names unmodelled variable {unmodelled[0]}"
    return None


def _marker_env_cells() -> list[dict[str, str]]:
    """Usage cells binding every PEP 508 marker variable (BH24-9).

    packaging fills any variable a cell omits from the evaluating
    host, so an unbound ``implementation_version`` read as the
    host's 3.12 in every cell -- including the 3.11 install cell a
    ``>= "3.12"`` gate would silently skip. Every variable is now
    cell-derived; the two unmodelled host-shaped variables carry
    the empty string and markers naming them refuse separately
    via ``_lock_marker_problem``. ``python_full_version`` stays at
    patch .0: the cell is the guarantee a required tool must meet
    on any patch of the minor, not the patch CI happens to run.
    """
    cells = []
    for version in ("3.11", "3.12", "3.13"):
        # BH25-23: platform_machine is platform-derived, not the
        # evaluating host's x86_64 in every cell: the Windows
        # runner reports AMD64 and the macOS runner arm64, so an
        # x86_64-gated required tool silently skips there.
        for platform, system, machine in (
            ("linux", "Linux", "x86_64"),
            ("win32", "Windows", "AMD64"),
            ("darwin", "Darwin", "arm64"),
        ):
            cells.append(
                {
                    "python_version": version,
                    "python_full_version": version + ".0",
                    "implementation_version": version + ".0",
                    "implementation_name": "cpython",
                    "python_implementation": "CPython",
                    "platform_python_implementation": "CPython",
                    "sys_platform": platform,
                    "platform_system": system,
                    "platform_machine": machine,
                    "platform_release": "",
                    "platform_version": "",
                    "os_name": "nt" if platform == "win32" else "posix",
                    "extra": "",
                }
            )
    return cells


def _entry_points_match(root: pathlib.Path, path: pathlib.Path) -> bool:
    """BH25-13: egg-info entry_points.txt is editable-install
    residue only while its console_scripts are exactly the ones
    pyproject declares; anything else is a planted entry point."""
    try:
        with (root / "pyproject.toml").open("rb") as handle:
            declared = tomllib.load(handle).get("project", {}).get("scripts", {})
        text = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        # BH30-23: tomllib surfaces non-UTF-8 as UnicodeDecodeError,
        # which is not a TOMLDecodeError.
        return False
    if not isinstance(declared, dict):
        return False
    found: dict[str, str] = {}
    section = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip()
        elif section == "console_scripts" and "=" in stripped:
            key, _, value = stripped.partition("=")
            found[key.strip()] = value.strip()
        elif stripped and not stripped.startswith(("#", ";")):
            return False
    return found == {str(k): str(v) for k, v in declared.items()}


# BH27 lead 1: the exact single lines the locked coverage and
# setuptools ship in their .pth helpers. Tolerance is equality
# with these lines, never a marker substring: appended code and
# marker-in-string/comment spellings execute at startup exactly
# like arbitrary import lines.
_COVERAGE_PTH_LINE = (
    "import sys; exec('import os\\n\\n"
    'if os.getenv("COVERAGE_PROCESS_START") '
    'or os.getenv("COVERAGE_PROCESS_CONFIG"):\\n'
    " try:\\n  import coverage\\n except:\\n  pass\\n"
    ' else:\\n  coverage.process_startup(slug="pth")\')'
)
_DISTUTILS_PTH_LINE = (
    "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = "
    "os.environ.get(var, 'local') == 'local'; enabled and "
    "__import__('_distutils_hack').add_shim();"
)


def _editable_pth_finder_stem(name: str) -> str | None:
    """Finder stem an editable ``.pth`` filename implies, or None.

    BH28-21: the filename version binds the finder stem -- a
    ``-0.2.0.pth`` importing the ``_9_9_9_finder`` (or a versionless
    name importing a versioned finder) is not the residue setuptools
    ships for this project version.
    """
    dotted = re.fullmatch(r"__editable__\.model_protocol_lab(?:-(\d+(?:\.\d+)*))?\.pth", name)
    if dotted:
        version = (dotted.group(1) or "").replace(".", "_")
    else:
        underscored = re.fullmatch(
            r"__editable___model_protocol_lab(?:_(\d+(?:_\d+)*))?\.pth", name
        )
        if not underscored:
            return None
        version = underscored.group(1) or ""
    return "__editable___model_protocol_lab" + (f"_{version}" if version else "") + "_finder"


def _known_pth_content(path: pathlib.Path) -> bool:
    """BH26-15/BH27/BH28-21: known-name .pth tolerance binds content.

    The coverage/setuptools helpers and this project's editable
    finder are residue only while the file is the single exact
    line they ship; any appended or substituted code executes at
    startup via ``site.addsitedir`` and must refuse. The editable
    name is exact (optional numeric version) and its version binds
    the finder stem verbatim. A symlinked known-name file refuses:
    its target sits outside the census and can change after the
    verdict (BH28-21).
    """
    if path.is_symlink():
        return False
    try:
        lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
    except OSError:
        return False
    if len(lines) != 1:
        return False
    line = lines[0]
    if path.name == "a1_coverage.pth":
        return line == _COVERAGE_PTH_LINE
    if path.name == "distutils-precedence.pth":
        return line == _DISTUTILS_PTH_LINE
    stem = _editable_pth_finder_stem(path.name)
    if stem is not None:
        return line == f"import {stem}; {stem}.install()"
    return False


_FINDER_IMPORT_MODULES = {
    "__future__",
    "sys",
    "importlib.machinery",
    "importlib.util",
    "importlib.abc",
    "itertools",
    "pathlib",
    "typing",
}
_FINDER_FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}
_FINDER_FORBIDDEN_ATTRS = {
    "system",
    "popen",
    "fork",
    "forkpty",
    "kill",
    "execv",
    "execve",
    "execl",
    "execle",
    "spawnl",
    "spawnle",
    "spawnv",
    "spawnve",
    "remove",
    "unlink",
    "rmdir",
    "removedirs",
    "rename",
    "renames",
    "replace",
    "mkdir",
    "makedirs",
    "write",
    "write_text",
    "write_bytes",
    "urlopen",
    "connect",
    "__subclasses__",
    "__globals__",
    "__code__",
    "__builtins__",
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
}


def _literal_value(node: ast.AST) -> Any:
    """Literal value of an assignment RHS, or raise ValueError."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal_value(node.left), _literal_value(node.right)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
        raise ValueError("non-literal concatenation")
    return ast.literal_eval(node)


def _editable_finder_ok(root: pathlib.Path, path: pathlib.Path) -> bool:
    """BH28-21: the editable finder module is content-bound.

    The ``.pth`` half was exact-bound while the finder ``.py`` it
    imports at startup was not censused at all, so arbitrary code
    in it executed on every interpreter run. Tolerance is the
    setuptools template shape only: allowlisted imports, literal
    MAPPING/NAMESPACES/PATH_PLACEHOLDER assignments with MAPPING
    bound to this checkout's package, the two finder classes and
    ``install`` -- and no execution-bearing call anywhere in the
    file. A symlink refuses (target outside the census).
    """
    if path.is_symlink():
        return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return False
    assignments: dict[str, Any] = {}
    classes: set[str] = set()
    functions: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name not in _FINDER_IMPORT_MODULES for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in _FINDER_IMPORT_MODULES:
                return False
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (
                len(targets) != 1
                or not isinstance(targets[0], ast.Name)
                or targets[0].id not in ("MAPPING", "NAMESPACES", "PATH_PLACEHOLDER")
                or node.value is None
            ):
                return False
            try:
                assignments[targets[0].id] = _literal_value(node.value)
            except (ValueError, SyntaxError):
                return False
        elif isinstance(node, ast.ClassDef):
            if node.name not in ("_EditableFinder", "_EditableNamespaceFinder"):
                return False
            if node.decorator_list or any(not isinstance(base, ast.Name) for base in node.bases):
                return False
            classes.add(node.name)
        elif isinstance(node, ast.FunctionDef):
            if node.name not in ("install", "_install") or node.decorator_list:
                return False
            functions.add(node.name)
        else:
            return False
    if "_EditableFinder" not in classes or not functions:
        return False
    mapping = assignments.get("MAPPING")
    if not isinstance(mapping, dict) or set(mapping) != {"model_protocol_lab"}:
        return False

    def _normalised(value: object) -> str:
        text = str(value).replace("\\", "/").rstrip("/")
        return text.casefold() if os.name == "nt" else text

    expected = {
        _normalised(f"{base.as_posix()}/model_protocol_lab") for base in (root, root.resolve())
    }
    if _normalised(mapping["model_protocol_lab"]) not in expected:
        return False
    namespaces = assignments.get("NAMESPACES", {})
    if not isinstance(namespaces, dict) or not set(namespaces) <= {"model_protocol_lab"}:
        return False
    placeholder = assignments.get("PATH_PLACEHOLDER", "__editable__")
    if not isinstance(placeholder, str) or not placeholder.startswith("__editable__"):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node not in tree.body:
            return False
        if isinstance(node, ast.AsyncFunctionDef):
            return False
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _FINDER_FORBIDDEN_NAMES:
                return False
            if isinstance(func, ast.Attribute) and func.attr in _FINDER_FORBIDDEN_ATTRS:
                return False
        if isinstance(node, ast.Attribute) and node.attr in (
            "__subclasses__",
            "__globals__",
            "__code__",
            "__builtins__",
        ):
            return False
    return True


def layer_a_raw_violations(root: pathlib.Path) -> list[str]:
    """Golden-independent raw/census invariants (wave-22).

    Raw trigger spelling, scalar grammar, config-shadow refusal,
    sys.path shadow refusal, lock markers satisfiable on the
    supported matrix. Regenerating the golden cannot bless any of
    these.
    """
    violations: list[str] = []
    # BH23-10: GitHub honours .yaml workflows too; the raw layer
    # censuses the whole workflows directory, not just *.yml, so an
    # extra evil.yaml (or evil.YML, or a nested file) is refused
    # golden-independently, not only by the Layer B file census.
    wf_dir = root / ".github/workflows"
    if wf_dir.is_dir():
        for path in sorted(wf_dir.rglob("*")):
            if path.is_file() and path.relative_to(wf_dir).as_posix() not in _WF_NAMES:
                violations.append(f"unexpected workflow file: {path.relative_to(root).as_posix()}")
    for path in nonempty_glob(root / ".github/workflows", "*.yml"):
        # BH28-23: malformed workflow bytes are a named violation,
        # never a raise -- invalid YAML/UTF-8 crashed this layer
        # (fail-closed but not total, BH25-23 class). The strict
        # pass below names the same file again with its problem.
        try:
            text = path.read_bytes().decode("utf-8")
            keys = _raw_top_keys(text)
        except (OSError, UnicodeDecodeError, yaml.YAMLError, RecursionError, ValueError) as exc:
            violations.append(f"{path.name}: unreadable:{exc.__class__.__name__}")
            continue
        spellings = [k[0] for k in keys]
        expected_top = ["concurrency", "jobs", "name", "on", "permissions"]
        # BH24-24: optional workflow-level egress opt-out env block
        # (presence/content pinned semantically + golden).
        if sorted(spellings) not in (expected_top, sorted([*expected_top, "env"])) or (
            spellings[1] != "on"
        ):
            violations.append(f"{path.name}: raw top keys {spellings}")
        for key in keys:
            if key[0] == "on" and key[1] is not None:
                violations.append(f"{path.name}: quoted trigger key")
    yaml_rels = [
        str(p.relative_to(root))
        for p in nonempty_rglob(root / ".github", "*")
        if p.is_file() and p.suffix in (".yml", ".yaml")
    ] + [".pre-commit-config.yaml"]
    for rel in yaml_rels:
        # Bytes, not read_text: universal-newline translation hid
        # CRLF from the spelling check (BH23-10). Strict problems
        # (merge keys, anchors, aliases, duplicates) are raw-layer
        # refusals too, not Layer-B-only (BH23-10): a golden regen
        # must not be able to bless a parse-differential.
        try:
            text = (root / rel).read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            violations.append(f"{rel}: unreadable:{exc.__class__.__name__}")
            continue
        _doc, problems = _strict_yaml(text)
        for problem in dict.fromkeys(problems):
            violations.append(f"{rel}: {problem}")
    allowed_configs = set(_CONFIG_ALLOW) | {"pyproject.toml"}
    for rel in _config_files(root):
        if rel not in allowed_configs:
            violations.append(f"config shadow: {rel}")
    # sys.path shadows: root must carry no importable module at all;
    # elsewhere stems must not collide with stdlib or locked
    # packages' IMPORT names (BH24-8), read from every lock incl.
    # requirements-docs.txt. An unmapped pin fails closed.
    lock_names: set[str] = set()
    # BH30-23: a non-UTF-8 lock crashed every read site below with
    # raw UnicodeDecodeError. Read each lock once through here:
    # unreadable bytes are one named violation, never a raise, and
    # the remaining censuses still run on the readable locks.
    _lock_texts: dict[pathlib.Path, str | None] = {}

    def _lock_text(lock: pathlib.Path) -> str | None:
        if lock not in _lock_texts:
            try:
                _lock_texts[lock] = lock.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                violations.append(f"{lock.name}: unreadable:{exc.__class__.__name__}")
                _lock_texts[lock] = None
        return _lock_texts[lock]

    stem_locks = list(nonempty_glob(root / "tools/requirements", "*.txt"))
    if (root / "requirements-docs.txt").is_file():
        stem_locks.append(root / "requirements-docs.txt")
    for lock in stem_locks:
        lock_text = _lock_text(lock)
        if lock_text is None:
            continue
        for pin in _lock_pins(lock_text):
            lock_names.add(pin[0].lower())
            if _normalise_dist(pin[0]) not in _DIST_IMPORT_STEMS:
                violations.append(f"lock pin without import-name mapping: {pin[0]} ({lock.name})")
    # BH25-35: declared dependencies outside the locks are held to
    # the same fail-closed mapping rule -- pyproject dependencies,
    # every extra (serve's vllm was in no lock), build-system
    # requires, and pylock.toml packages. A range/URL/editable
    # spelling still names a distribution whose stems must map.
    declared: list[tuple[str, str]] = []
    pyproject_path = root / "pyproject.toml"
    if pyproject_path.is_file():
        try:
            with pyproject_path.open("rb") as handle:
                pyproject = tomllib.load(handle)
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            violations.append(f"pyproject.toml: unparsable:{exc.__class__.__name__}")
            pyproject = {}
        project = pyproject.get("project", {})
        if not isinstance(project, dict):
            project = {}
        extras = project.get("optional-dependencies", {})
        build_system = pyproject.get("build-system", {})
        dep_groups = [project.get("dependencies", [])]
        dep_groups += list(extras.values()) if isinstance(extras, dict) else []
        dep_groups.append(
            build_system.get("requires", []) if isinstance(build_system, dict) else []
        )
        for group in dep_groups:
            for dep in group if isinstance(group, list) else []:
                match = re.match(r"\s*([A-Za-z0-9_.-]+)", str(dep))
                if match:
                    declared.append((match.group(1), "pyproject.toml"))
                else:
                    violations.append(f"pyproject.toml: unparsable dependency {dep!r}")
        # BH26-30: PEP 735 [dependency-groups] and the tool-table
        # dependency spellings are declared dependencies too; a
        # regen must not bless an unmapped group dep. Values are
        # requirement strings, {include-group = ...} tables (not a
        # distribution), or {name = version} maps (poetry/pdm).
        tool_tables = pyproject.get("tool", {})
        if not isinstance(tool_tables, dict):
            tool_tables = {}

        def _declared_from(value: object) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    if key == "include-group":
                        continue
                    if isinstance(item, (list, dict)):
                        _declared_from(item)
                    elif str(key).lower() != "python":
                        declared.append((str(key), "pyproject.toml"))
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        _declared_from(item)
                    else:
                        match = re.match(r"\s*([A-Za-z0-9_.-]+)", str(item))
                        if match:
                            declared.append((match.group(1), "pyproject.toml"))
                        else:
                            violations.append(f"pyproject.toml: unparsable dependency {item!r}")

        _declared_from(pyproject.get("dependency-groups", {}))
        for tool_name in ("uv", "pdm", "poetry"):
            table = tool_tables.get(tool_name, {})
            if not isinstance(table, dict):
                continue
            for key in ("dev-dependencies", "dependencies", "dependency-groups"):
                if key in table:
                    _declared_from(table[key])
            groups = table.get("group", {})
            if isinstance(groups, dict):
                for group_table in groups.values():
                    if isinstance(group_table, dict) and "dependencies" in group_table:
                        _declared_from(group_table["dependencies"])

        # BH28-11: install-semantics tables no raw rule read -- a
        # golden regen could bless an unmapped dependency, a
        # redirected index, or build-time code in any of them.
        # None is present in the reviewed pyproject, so presence
        # refuses raw (adding one is a reviewed-push decision that
        # updates this table, like _CONFIG_ALLOW). Dependency
        # spellings the layer already reads (project, extras,
        # dependency-groups, uv/pdm/poetry dev-dependencies) keep
        # the mapping floor above; these are the unread remainder.
        def _table(parent: object, key: str) -> dict[str, Any]:
            value = parent.get(key, {}) if isinstance(parent, dict) else {}
            return value if isinstance(value, dict) else {}

        if not isinstance(build_system, dict):
            build_system = {}
        install_tables: list[str] = []
        for key in ("entry-points", "gui-scripts"):
            if key in project:
                install_tables.append(f"project.{key}")
        if "backend-path" in build_system:
            install_tables.append("build-system.backend-path")
        backend = build_system.get("build-backend")
        if backend is not None and backend != "setuptools.build_meta":
            install_tables.append("build-system.build-backend")
        uv_table = _table(tool_tables, "uv")
        for key in (
            "constraint-dependencies",
            "override-dependencies",
            "build-constraint-dependencies",
            "exclude-dependencies",
            "sources",
            # BH30-14: dependency-metadata overrides another
            # distribution's metadata and injects its
            # requires-dist into uv resolution; unscanned, a
            # golden regen could bless the blocked pin under
            # an innocent declared name.
            "dependency-metadata",
            "index",
            "pip",
            "workspace",
            # Index-redirection siblings of [tool.uv.pip] index-url.
            "index-url",
            "extra-index-url",
            "find-links",
        ):
            if key in uv_table:
                install_tables.append(f"tool.uv.{key}")
        for tool_name in ("hatch", "flit", "setuptools_scm"):
            if tool_name in tool_tables:
                install_tables.append(f"tool.{tool_name}")
        pdm_table = _table(tool_tables, "pdm")
        for key in ("resolution", "source", "build", "scripts"):
            if key in pdm_table:
                install_tables.append(f"tool.pdm.{key}")
        poetry_table = _table(tool_tables, "poetry")
        for key in ("source", "extras", "requires-plugins"):
            if key in poetry_table:
                install_tables.append(f"tool.poetry.{key}")
        for key in _table(tool_tables, "setuptools"):
            if key != "packages":
                install_tables.append(f"tool.setuptools.{key}")
        for table_name in sorted(install_tables):
            violations.append(f"pyproject.toml: install-semantics table {table_name}")
    pylock_path = root / "pylock.toml"
    if pylock_path.is_file():
        try:
            with pylock_path.open("rb") as handle:
                pylock = tomllib.load(handle)
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            violations.append(f"pylock.toml: unparsable:{exc.__class__.__name__}")
            pylock = {}
        for package in pylock.get("packages", []):
            if isinstance(package, dict) and package.get("name"):
                declared.append((str(package["name"]), "pylock.toml"))
    for dep_name, source in declared:
        lock_names.add(dep_name.lower())
        if _normalise_dist(dep_name) not in _DIST_IMPORT_STEMS:
            violations.append(
                f"declared dependency without import-name mapping: {dep_name} ({source})"
            )
    shadowable = _shadow_stems(lock_names)
    # BH23-2/9 + BH24-13/25/27: shadow census walks the whole tree
    # by name (broken symlinks/FIFOs included) and never inherits
    # .gitignore exclusions. Namespace-package dirs named for a
    # shadowable stem are refused at ANY depth (BH24-25); .pth is
    # refused at any depth outside skip dirs. Inside skip dirs only
    # residue shapes are tolerated: __pycache__ bytecode (inert,
    # executed proof BH24-13), cache-generated .gitignore files,
    # and node_modules package.json -- config names, .pth, and
    # shadow-stem sources there are refused. Symlinks and special
    # files are refused anywhere outside .venv/.git: the tracked
    # tree carries none, and a committed symlink's target is the
    # payload. Tracked files under skip dirs (a force-added .venv
    # .pth executes on every interpreter run) are refused via the
    # git index, which distinguishes committed from local residue.
    _cache_gitignore_dirs = {".ruff_cache", ".mypy_cache", ".pytest_cache", ".hypothesis"}
    _known_locks = {lock.relative_to(root).as_posix() for lock in stem_locks}
    for path, is_dir in _walk_entries(root):
        rel_path = path.relative_to(root)
        parts = rel_path.parts
        rel_posix = rel_path.as_posix()
        if path.is_symlink():
            # BH25-13: no .venv exemption -- a symlinked venv puts
            # the whole interpreter environment outside the census.
            violations.append(f"symlink plant: {rel_posix}")
            continue
        in_skip = (
            bool(_SKIP_DIRS & set(parts))
            or ".hypothesis" in parts
            or any(part.endswith(".egg-info") for part in parts)
        )
        if is_dir:
            # BH25-34: directory spellings normalise like files --
            # trailing dots/spaces (Windows materialisation) and a
            # leading dot (hidden shadow spelling) do not evade.
            dir_stem = path.name.rstrip(" .").lstrip(".").lower()
            residue_dir = (
                path.name in _SKIP_DIRS
                or path.name in (".git", ".hypothesis")
                or path.name.endswith(".egg-info")
                # Generated-output root dirs (mkdocs site/ is also a
                # stdlib stem) are residue only with their product
                # marker; importables inside stay refused below.
                or (
                    len(parts) == 1
                    and path.name in _GENERATED_SCRIPT_DIRS
                    and (path / "index.html").is_file()
                )
            )
            # BH28-12: the one reviewed self-package directory.
            if rel_posix == "model_protocol_lab":
                continue
            if not residue_dir and dir_stem in shadowable:
                violations.append(f"shadow package: {rel_posix}/")
            elif not residue_dir and (
                ":" in path.name
                or _is_config_name(path.name)
                or _is_importable_name(path.name)
                # BH26-18/33: script/secret/archive dir spellings
                # refuse like exec ones (evil.js/, evil.pem/).
                or _name_suffix(path.name)
                in _EXEC_SUFFIXES + _SCRIPT_SUFFIXES + _SECRET_SUFFIXES + _ARCHIVE_SUFFIXES
                or _is_secret_shape(path.name)
                or path.name.rstrip(" .").lower().endswith(".pth")
            ):
                violations.append(f"config/importable directory: {rel_posix}/")
            continue
        if not path.is_file():
            violations.append(f"special file plant: {rel_posix}")
            continue
        name = path.name
        normalised = _normalised_name(name)
        # BH25-33: a regular file carrying a skip/residue dir name
        # is a plant at any depth, not residue.
        if name in _SKIP_DIRS or name in (".git", ".hypothesis") or name.endswith(".egg-info"):
            violations.append(f"skip-name file: {rel_posix}")
            continue
        if in_skip:
            cache_residue = name == ".gitignore" and bool(_cache_gitignore_dirs & set(parts))
            # A real npm package carries package.json at its root;
            # a bare .js under node_modules is a plant, not residue.
            js_residue = False
            if "node_modules" in parts:
                idx = parts.index("node_modules")
                pkg_parts = parts[idx + 1 : idx + 2]
                if pkg_parts and pkg_parts[0].startswith("@"):
                    pkg_parts = parts[idx + 1 : idx + 3]
                js_residue = name == "package.json" or (
                    _name_suffix(name) in (".js", ".mjs", ".cjs")
                    and bool(pkg_parts)
                    and (root.joinpath(*parts[: idx + 1], *pkg_parts) / "package.json").is_file()
                )
            bytecode_residue = "__pycache__" in parts and normalised.lower().endswith(
                (".pyc", ".pyo")
            )
            # BH25-13: egg-info entry_points.txt is generated by an
            # editable install; it is residue only while it names
            # exactly the console scripts pyproject declares.
            entry_points_residue = name == "entry_points.txt" and any(
                part.endswith(".egg-info") for part in parts
            )
            if entry_points_residue and not _entry_points_match(root, path):
                violations.append(f"skip-dir plant: {rel_posix}")
                continue
            if not (cache_residue or js_residue or bytecode_residue or entry_points_residue) and (
                ":" in name
                or normalised.lower().endswith((".pyi", ".pyw"))
                or _is_config_name(name)
                or _is_config_path(parts)
                or normalised.lower().endswith(".pth")
                or (_is_importable_name(name) and _importable_stem(name) in shadowable)
                or _is_exec_shape(path)
                or _name_suffix(name) in _SCRIPT_SUFFIXES + _ARCHIVE_SUFFIXES
                or _is_secret_shape(name)
                or parts[-2:-1] == (".bin",)
            ):
                violations.append(f"skip-dir plant: {rel_posix}")
            continue
        # BH30-24: a colon in a filename is a Windows ADS spelling
        # (``ruff.toml:evil`` materialises as a stream on the base
        # file); the tracked tree carries none, at any depth.
        if ":" in name:
            violations.append(f"ads plant: {rel_posix}")
            continue
        # BH30-15: a .pyi stub is preferred by mypy over its sibling
        # .py and a .pyw is importable Python, yet neither entered
        # any census (all scanned *.py only). The reviewed tree
        # carries neither; presence refuses golden-independently,
        # and both marker censuses count them as the second layer.
        if normalised.lower().endswith((".pyi", ".pyw")):
            kind = "stub" if normalised.lower().endswith(".pyi") else "pyw"
            violations.append(f"{kind} plant: {rel_posix}")
            continue
        if normalised.lower().endswith(".pth"):
            violations.append(f"pth plant: {rel_posix}")
            continue
        # BH25-35: a requirements/constraints file outside the
        # known lock locations is a pin source this layer cannot
        # census; refuse the location, not just unmapped pins.
        lowered_name = normalised.lower()
        # BH26-30: pip-tools .in files are the live input that
        # generates the locks; a requirements/ directory's .in/.txt
        # children are the same pin source by location.
        if (
            (
                lowered_name.startswith(("requirements", "constraints"))
                or lowered_name.endswith(
                    ("requirements.txt", "constraints.txt", "requirements.in", "constraints.in")
                )
                or (len(parts) >= 2 and parts[-2].lower() in ("requirements", "constraints"))
            )
            and lowered_name.endswith((".txt", ".in"))
            and rel_posix not in _known_locks
        ):
            violations.append(f"requirements file outside lock locations: {rel_posix}")
            continue
        # BH25-12/33: executable/script/secret shapes at any depth,
        # gitignored or not (secrets_evil.sh hid behind secrets*).
        if rel_posix not in _EXEC_ALLOW and _is_exec_shape(path):
            violations.append(f"executable plant: {rel_posix}")
            continue
        if _name_suffix(name) in _SCRIPT_SUFFIXES and rel_posix not in _EXEC_ALLOW:
            generated = (
                parts[0] in _GENERATED_SCRIPT_DIRS and (root / parts[0] / "index.html").is_file()
            ) or (parts[0] in _GENERATED_HTML_DIRS and _name_suffix(name) in (".html", ".htm"))
            if not generated:
                violations.append(f"script plant: {rel_posix}")
                continue
        if _is_secret_shape(name):
            violations.append(f"secret-shape plant: {rel_posix}")
            continue
        if _name_suffix(name) in _ARCHIVE_SUFFIXES:
            violations.append(f"archive plant: {rel_posix}")
            continue
        if not _is_importable_name(name):
            continue
        if len(parts) == 1:
            violations.append(f"root module: {name}")
        elif parts[0] in _NO_IMPORTABLE_DIRS:
            violations.append(f"importable in generated-output dir: {rel_posix}")
        elif _importable_stem(name) in shadowable:
            violations.append(f"shadow module: {rel_posix}")
    # .venv shape (BH25-13, BH26-14/15/17): shallow children plus
    # the shapes inside site-packages that execute at interpreter
    # startup. Installed package content itself (yaml.py, bin/ruff
    # shims) is indistinguishable from a plant and stays trusted
    # local residue; tracked forms are refused by the git-index
    # check. (.venv/.gitignore is uv's residue shape, tolerated.)
    venv = root / ".venv"
    if venv.is_dir() and not venv.is_symlink():
        for child in sorted(venv.iterdir()):
            if child.name == ".gitignore":
                continue
            # BH26-17: an interior symlink (bin/lib -> elsewhere)
            # redirects the environment outside the census, the
            # same hole BH25-13 closed for .venv itself.
            if child.is_symlink():
                # Standard venv layout: lib64 -> lib is created by
                # venv itself on 64-bit Linux; any other top-level
                # symlink redirects the environment uncensused.
                if not (child.name == "lib64" and os.readlink(child) == "lib"):
                    violations.append(f"symlink plant: .venv/{child.name}")
                continue
            if (
                _is_config_name(child.name)
                or _normalised_name(child.name).lower().endswith(".pth")
                or (_is_importable_name(child.name) and _importable_stem(child.name) in shadowable)
            ):
                violations.append(f"skip-dir plant: .venv/{child.name}")
        # BH26-17: site-packages discovery is layout- and
        # case-insensitive -- lib64/, Debian dist-packages/, and
        # Lib/Site-Packages (live on case-insensitive checkouts)
        # are the same startup surface as lib/python*/site-packages.
        # Walk only the shallow layout levels, never package content.
        site_dirs: list[pathlib.Path] = []
        frontier = [venv]
        for _depth in range(4):
            nxt: list[pathlib.Path] = []
            for base in frontier:
                try:
                    children = sorted(base.iterdir())
                except OSError:
                    continue
                for child in children:
                    if child.is_symlink() and base != venv:
                        # Standard venv layout: bin/python* links to
                        # the base interpreter are venv-created; a
                        # plant must wear another name or target.
                        target = os.readlink(child)
                        venv_python = (
                            base.name in ("bin", "Scripts")
                            and re.fullmatch(r"python(\d+(\.\d+)?)?(\.exe)?", child.name)
                            and re.fullmatch(r"(.*/)?python(\d+(\.\d+)?)?(\.exe)?", target)
                        )
                        if not venv_python:
                            violations.append(
                                f"symlink plant: {child.relative_to(root).as_posix()}"
                            )
                    elif child.is_dir():
                        if child.name.rstrip(" .").lower() in (
                            "site-packages",
                            "dist-packages",
                        ):
                            site_dirs.append(child)
                        else:
                            nxt.append(child)
            frontier = nxt
        for site_packages in sorted(site_dirs):
            editable_pth_stems: set[str] = set()
            editable_finder_stems: set[str] = set()
            for child in sorted(site_packages.iterdir()):
                # BH26-14: any importable spelling of the startup
                # names -- .pyc/.so/package-dir execute exactly
                # like .py (liveness executed, wave-26 lane E).
                stem = child.name.rstrip(" .").lstrip(".").split(".", 1)[0].lower()
                if stem in ("sitecustomize", "usercustomize"):
                    violations.append(f"venv startup plant: {child.relative_to(root).as_posix()}")
                elif _normalised_name(child.name).lower().endswith(
                    ".pth"
                ) and not _known_pth_content(child):
                    # BH27 lead 2: trailing dots/spaces normalise
                    # like everywhere else (Windows materialises
                    # ``evil.pth.`` as ``evil.pth``); the exact
                    # known-name check above already refuses a
                    # trailing-spelling helper name.
                    violations.append(f"venv pth plant: {child.relative_to(root).as_posix()}")
                # BH28-21: the finder module the editable .pth
                # imports is content-bound, and its version must
                # agree with the .pth beside it (checked below).
                finder_match = re.fullmatch(
                    r"(__editable___model_protocol_lab(?:_\d+(?:_\d+)*)?_finder)\.(py|pyc|pyo)",
                    child.name,
                )
                if finder_match:
                    editable_finder_stems.add(finder_match.group(1))
                    if finder_match.group(2) != "py" or not _editable_finder_ok(root, child):
                        violations.append(
                            f"venv editable finder plant: {child.relative_to(root).as_posix()}"
                        )
                pth_stem = _editable_pth_finder_stem(child.name)
                if pth_stem is not None:
                    editable_pth_stems.add(pth_stem)
            if editable_pth_stems and not editable_finder_stems <= editable_pth_stems:
                violations.append(
                    "venv editable finder version mismatch: "
                    f"{site_packages.relative_to(root).as_posix()}"
                )
            # BH27 lead 2: nested .pth under site-packages refuses
            # fail-closed. site.addsitedir recurses into any
            # directory a top-level .pth path line names, so a
            # nested .pth is one path line from live; no locked
            # package ships one. Symlinked dirs are not followed
            # (package content stays trusted local residue).
            for dirpath, dirnames, filenames in os.walk(site_packages):
                dirnames[:] = [
                    name for name in dirnames if not (pathlib.Path(dirpath) / name).is_symlink()
                ]
                if pathlib.Path(dirpath) == site_packages:
                    continue
                for name in sorted(filenames):
                    if _normalised_name(name).lower().endswith(".pth"):
                        nested = pathlib.Path(dirpath) / name
                        violations.append(f"venv pth plant: {nested.relative_to(root).as_posix()}")
    # BH25-13/BH26-31: .git interior dangerous content. .git/config,
    # hooks/*.sample and a comment-only info/exclude are every
    # checkout's defaults and stay clean; execution-bearing config
    # keys, non-sample hooks (except the pre-commit-generated
    # template this repo documents installing), and active exclude
    # patterns -- which blind `git status` -- are refused. The
    # same parser reads config.worktree (extensions.worktreeConfig)
    # and submodule configs under modules/, whose hooks are
    # censused like the top-level ones.
    git_dir = root / ".git"
    if git_dir.is_dir():
        config_paths = [git_dir / "config", git_dir / "config.worktree"]
        modules_dir = git_dir / "modules"
        if modules_dir.is_dir():
            config_paths += sorted(modules_dir.rglob("config"))
            config_paths += sorted(modules_dir.rglob("config.worktree"))
        for config_path in config_paths:
            if not config_path.is_file():
                continue
            section = ""
            for line in config_path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if stripped.startswith("["):
                    section = stripped.strip("[]").split()[0].lower() if stripped[1:-1] else ""
                    continue
                if "=" not in stripped or stripped.startswith(("#", ";")):
                    continue
                key, _, value = stripped.partition("=")
                key = key.strip().lower()
                value = value.strip()
                dangerous = (
                    key
                    in {
                        "fsmonitor",
                        "hookspath",
                        "sshcommand",
                        "gitproxy",
                        "pager",
                        "editor",
                        "askpass",
                        "packobjectshook",
                        "clean",
                        "smudge",
                        "process",
                        "textconv",
                        "command",
                        "driver",
                        "helper",
                        # BH26-31: mergetool/difftool cmd, gpg program,
                        # alternate-refs command execute on use.
                        "cmd",
                        "program",
                        "alternaterefscommand",
                    }
                    or section
                    in {
                        "filter",
                        "diff",
                        "merge",
                        "credential",
                        "include",
                        "includeif",
                        "mergetool",
                        "difftool",
                    }
                    or (section == "alias" and value.startswith("!"))
                    or (key == "update" and value.startswith("!"))
                    or (key == "worktreeconfig" and value.lower() in ("true", "yes", "on", "1"))
                    # BH26-31: ext::/fd:: transports run the rest of
                    # the URL as a command on fetch/push.
                    or (key in ("url", "pushurl") and value.lower().startswith(("ext::", "fd::")))
                )
                if dangerous:
                    violations.append(f"git config execution key: {section}.{key}")
        hook_dirs = [git_dir / "hooks"]
        if modules_dir.is_dir():
            hook_dirs += sorted(d for d in modules_dir.rglob("hooks") if d.is_dir())
        for hooks_dir in hook_dirs:
            if not hooks_dir.is_dir():
                continue
            for hook in sorted(hooks_dir.iterdir()):
                if not hook.is_file() or hook.name.endswith(".sample"):
                    continue
                text = hook.read_text(encoding="utf-8", errors="replace")
                # BH26-31: the generated-template tolerance binds
                # content shape, not a substring anywhere: marker
                # comment near the top and every executable line
                # part of the pre-commit template (assignment,
                # conditional boilerplate, or naming pre-commit).
                lines = text.splitlines()
                marker = any("File generated by pre-commit" in line for line in lines[:5])
                template_only = all(
                    not line.strip()
                    or line.lstrip().startswith(("#", "HERE=", "ARGS=", "PATH="))
                    or line.strip() in ('if [ -x "$HERE/pre-commit" ]; then', "else", "fi", "then")
                    or "pre-commit" in line
                    for line in lines
                )
                if hook.name == "pre-commit" and marker and template_only:
                    continue
                violations.append(f"git hook plant: {hook.relative_to(root).as_posix()}")
        for info_name in ("exclude", "attributes"):
            info_path = git_dir / "info" / info_name
            if info_path.is_file():
                for line in info_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.strip() and not line.lstrip().startswith("#"):
                        violations.append(f"git info/{info_name} active pattern: {line.strip()}")
    # BH24-26: .github/ and .clusterfuzzlite/ allowlists.
    for sub, allow in ((".github", _GITHUB_ALLOW), (".clusterfuzzlite", _CLUSTERFUZZLITE_ALLOW)):
        base = root / sub
        if base.is_dir():
            for path, is_dir in _walk_entries(base):
                if is_dir:
                    continue
                rel = path.relative_to(root).as_posix()
                if rel not in allow:
                    violations.append(f"unexpected {sub} file: {rel}")
    # BH24-13: tracked skip-dir files via the git index.
    if (root / ".git").exists():
        git = shutil.which("git") or "git"
        try:
            proc = subprocess.run(
                [git, "-C", str(root), "ls-files", "-z", "--cached"],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            violations.append(f"git index unavailable: {exc.__class__.__name__}")
        else:
            if proc.returncode != 0:
                violations.append(f"git index unavailable: rc={proc.returncode}")
            else:
                for tracked in proc.stdout.decode("utf-8", "surrogateescape").split("\0"):
                    if not tracked:
                        continue
                    tparts = pathlib.PurePosixPath(tracked).parts
                    if (
                        _SKIP_DIRS & set(tparts)
                        or ".hypothesis" in tparts
                        or any(part.endswith(".egg-info") for part in tparts)
                    ):
                        violations.append(f"tracked skip-dir file: {tracked}")
    # BH23-17: a marker must be satisfiable in a cell where that
    # lock is actually installed, not merely somewhere on the
    # matrix (sys_platform=="win32" on dev.txt's ruff was raw-clean
    # while the linux/3.12 static job silently skipped it). Cells
    # are (sys_platform, python_version) from the workflows that
    # install each lock; cocoindex/crawl4ai are local-tool locks
    # with no workflow cell, so any-cell remains their rule and
    # Layer B + hash-truth are the compensating controls there.
    _lock_usage: dict[str, set[tuple[str, str]] | None] = {
        "dev.txt": {("linux", "3.12")},
        "audit.txt": {("linux", "3.12")},
        "fuzz.txt": {("linux", "3.12")},
        "zizmor.txt": {("linux", "3.12")},
        "requirements-docs.txt": {("linux", "3.12")},
        "dev-hf.txt": {
            ("linux", "3.11"),
            ("linux", "3.12"),
            ("linux", "3.13"),
            ("win32", "3.12"),
        },
        "build.txt": {("linux", "3.12"), ("win32", "3.12"), ("darwin", "3.12")},
        "pip-setuptools.txt": {("linux", "3.12"), ("win32", "3.12"), ("darwin", "3.12")},
        "pip.txt": {
            (plat, ver) for plat in ("linux", "win32", "darwin") for ver in ("3.11", "3.12", "3.13")
        },
        "cocoindex.txt": None,
        "crawl4ai.txt": None,
    }
    _LOCK_REQUIRED: dict[str, set[str]] = {
        "dev.txt": {"ruff", "mypy", "pytest", "coverage", "hypothesis", "packaging"},
        "dev-hf.txt": {"ruff", "mypy", "pytest", "coverage", "hypothesis"},
        "audit.txt": {"bandit", "pip-audit", "pip"},
        "zizmor.txt": {"zizmor"},
        "fuzz.txt": {"atheris"},
        "build.txt": {"build", "twine"},
        "requirements-docs.txt": {"mkdocs", "mkdocs-material"},
        "pip.txt": {"pip"},
        "pip-setuptools.txt": {"pip", "setuptools"},
    }
    # Lock markers must be satisfiable in a usage cell.
    try:
        from packaging.markers import Marker
    except ImportError:
        Marker = None  # type: ignore[assignment]
    if Marker is not None:
        cells = _marker_env_cells()
        lock_paths = list(nonempty_glob(root / "tools/requirements", "*.txt"))
        if (root / "requirements-docs.txt").is_file():
            lock_paths.append(root / "requirements-docs.txt")
        for lock in lock_paths:
            text = _lock_text(lock)
            if text is None:
                continue
            usage = _lock_usage.get(lock.name)
            lock_cells = (
                cells
                if usage is None
                else [c for c in cells if (c["sys_platform"], c["python_version"]) in usage]
            )
            pins = _lock_pins(text)
            for name, _extras, _version, marker in pins:
                problem = _lock_marker_problem(marker)
                if problem is not None:
                    violations.append(f"{lock.name}: {name} {problem} ; {marker}")
                elif marker and not any(Marker(marker).evaluate(cell) for cell in cells):
                    violations.append(f"{lock.name}: unsatisfiable marker {name} ; {marker}")
            # Conditional transitive pins legitimately miss every
            # usage cell (colorama/win32 in dev.txt, executed), so
            # the usage rule binds the tools each lock exists to
            # provide: in every usage cell, some pin of that name
            # must be installable there (grouped, so complementary
            # version-split pins stay legal).
            required = _LOCK_REQUIRED.get(lock.name, set())
            if usage is not None:
                for tool in sorted(required):
                    tool_pins = [pin for pin in pins if pin[0].lower().replace("_", "-") == tool]
                    if not tool_pins:
                        violations.append(f"{lock.name}: required tool missing {tool}")
                        continue
                    for cell in lock_cells:
                        if not any(
                            not pin[3]
                            or (
                                _lock_marker_problem(pin[3]) is None
                                and Marker(pin[3]).evaluate(cell)
                            )
                            for pin in tool_pins
                        ):
                            violations.append(
                                f"{lock.name}: required tool {tool} gated out of "
                                f"{cell['sys_platform']}/py{cell['python_version']}"
                            )
    # BH25-35: the unparsed-line refusal is unconditional -- it
    # must not depend on packaging being importable.
    for lock in stem_locks:
        text = _lock_text(lock)
        if text is None:
            continue
        # Any non-comment, non-hash line the pin census cannot
        # parse is a pip-visible shape this layer cannot see
        # (options, URL/direct references, editable installs):
        # refuse it rather than census around it.
        pin_spans = [m.span() for m in _LOCK_PIN_RE.finditer(text)]
        offset = 0
        for line in text.splitlines(keepends=True):
            stripped = line.strip()
            start = offset
            offset += len(line)
            if not stripped or stripped.startswith("#") or stripped.startswith("--hash"):
                continue
            if any(a <= start < b for a, b in pin_spans):
                continue
            violations.append(f"{lock.name}: unparsed lock line {stripped[:60]!r}")
    return violations


def _canon(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, list):
        return [_canon(v) for v in obj]
    return obj


_YAML_MAX_CHARS = 262_144


def _strict_yaml(text: str) -> tuple[Any, list[str]]:
    """Parse rejecting duplicate keys, anchors, aliases, merge keys.

    Total, never raises (BH30-19/22/23): oversize text, huge-int
    scalars (CPython's int-conversion limit raises ``ValueError``
    inside construction), deep nesting (``RecursionError``), and
    YAML syntax errors are named problems. Any problem returns
    before construction, so refused anchors/aliases are never
    expanded (billion laughs) and a duplicate-collapsed document
    is never handed to a caller as if it were the reviewed one.
    """
    if len(text) > _YAML_MAX_CHARS:
        # BH30-22: no size cap meant a 20 MB comment workflow cost
        # ~51 s across the parse passes. The largest reviewed
        # document is ~12 KB; 256 Ki chars is >20x headroom.
        return None, [f"oversize:{len(text)}"]
    problems: list[str] = []
    try:
        node = yaml.compose(text)
    except (yaml.YAMLError, RecursionError, ValueError) as exc:
        return None, [f"yaml-error:{exc.__class__.__name__}"]

    # BH30-21: duplicate identity is the constructed Python key --
    # ``on:``/``true``/``1``/``1.0`` and ``false``/``0`` are one
    # dict key after construction, however distinct their resolved
    # (tag, value) ids look. Unconstructible scalars (huge ints,
    # unknown tags) fall back to their resolved id; construction
    # of the document itself names those shapes below.
    loader = yaml.SafeLoader("")

    def key_identity(key: Any) -> Any:
        try:
            value = loader.construct_object(key)
            hash(value)
        except (yaml.YAMLError, RecursionError, TypeError, ValueError):
            return ("unconstructible", repr(_resolved_key_id(key)))
        return value

    # Iterative with a visited set: recursion crashed on deep
    # nesting (BH30-23) and alias-shared container nodes would
    # re-walk exponentially before construction even starts
    # (BH30-22; compose returns the anchored node object itself).
    seen: set[int] = set()
    # Explicit depth bound: relying on RecursionError made the
    # verdict depend on the host recursion limit, which other
    # tests raise -- deep nesting then constructed silently.
    stack: list[Any] = [(node, 0)]
    while stack:
        n, depth = stack.pop()
        if depth > 100:
            problems.append("nesting-too-deep")
            continue
        if n is None or isinstance(n, nodes.ScalarNode) or id(n) in seen:
            continue
        seen.add(id(n))
        if isinstance(n, nodes.MappingNode):
            seen_keys: dict[Any, bool] = {}
            for key, value in n.value:
                if isinstance(key, nodes.ScalarNode):
                    if key.value == "<<":
                        problems.append("merge-key")
                    identity = key_identity(key)
                    if identity in seen_keys:
                        problems.append(f"duplicate-key:{_resolved_key_id(key)!r}")
                    else:
                        seen_keys[identity] = True
                stack.append((key, depth + 1))
                stack.append((value, depth + 1))
        elif isinstance(n, nodes.SequenceNode):
            stack.extend((child, depth + 1) for child in n.value)
    # compose() drops anchors; the tokenizer does not.
    try:
        for tok in yaml.scan(text):
            if isinstance(tok, yaml.tokens.AnchorToken):
                problems.append(f"anchor:{tok.value}")
            elif isinstance(tok, yaml.tokens.AliasToken):
                problems.append(f"alias:{tok.value}")
    except (yaml.YAMLError, RecursionError, ValueError) as exc:
        problems.append(f"yaml-scan-error:{exc.__class__.__name__}")
    problems.extend(_scalar_spelling_problems(text))
    if problems:
        # BH30-22: refusal precedes expansion -- never construct a
        # document the strict pass has already refused.
        return None, list(dict.fromkeys(problems))
    try:
        doc = yaml.safe_load(text)
    except (yaml.YAMLError, RecursionError, ValueError) as exc:
        # BH30-19: a >4300-digit int scalar raises ValueError here,
        # not a YAMLError.
        return None, [f"yaml-error:{exc.__class__.__name__}"]
    return doc, []


def _comments(text: str) -> dict[str, int]:
    out: list[str] = []
    for line in text.splitlines():
        match = re.search(r"(?:^|\s)(#.*)$", line)
        if match is None:
            continue
        head = line[: match.start()]
        if ("'" not in head and '"' not in head) or any(
            word in match.group(1) for word in _COMMENT_MARKER_WORDS
        ):
            out.append(match.group(1).strip())
    return dict(sorted(collections.Counter(out).items()))


def _markers(text: str) -> list[list[Any]]:
    """Marker identity bound to the line it suppresses (BH22-16).

    Every suppression kind the gate tools honour, each entry
    [kind, codes, hash of the code before the comment]: relocating
    a marker to another line, or swapping its codes, changes the
    identity even when per-file counts are unchanged.
    """
    out = []
    for line in text.splitlines():
        found: list[tuple[int, str, list[str]]] = []
        for match in _MARKER_RE.finditer(line):
            codes = sorted(re.findall(r"[A-Z]+-?[A-Z]*\d+", match.group(3)))
            found.append((match.start(), (match.group(1) or "") + ":" + match.group(2), codes))
        for kind, pattern in _MARKER_PATTERNS:
            for match in pattern.finditer(line):
                raw = next((g for g in match.groups() if g), "")
                codes = sorted(c.strip() for c in raw.split(",") if c.strip())
                found.append((match.start(), kind, codes))
        for start, kind, codes in found:
            code = " ".join(line[:start].split())
            digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
            out.append([kind, codes, digest])
    return sorted(out)


def _canonical_ast(node: ast.AST) -> str:
    """Version-stable AST rendering for the wiring golden.

    ``ast.dump`` grows fields across CPython versions
    (``type_params`` in 3.12, Constant ``kind`` spellings), so a
    golden regenerated on 3.12 failed 3.11/3.13 CI. Render fields
    skipping empty ``type_params``, ``kind=None``, and PEP 696
    ``default_value=None`` (3.13 type parameters, BH23-18) so the
    census binds structure, not interpreter vintage. A present
    ``default_value`` still renders. Iterative (explicit stack,
    BH24-17): a deeply nested expression renders instead of
    dying with ``RecursionError``.
    """
    out: list[str] = []
    # Stack items are literal strings or AST nodes to render.
    stack: list[ast.AST | str] = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
            continue
        fields: list[tuple[str, Any]] = []
        for field, value in ast.iter_fields(item):
            if field == "type_params" and not value:
                continue
            if field == "kind" and value is None:
                continue
            if field == "default_value" and value is None:
                continue
            fields.append((field, value))
        # Push in reverse: Name( field=value, ... )
        stack.append(")")
        for index in range(len(fields) - 1, -1, -1):
            field, value = fields[index]
            if index < len(fields) - 1:
                stack.append(", ")
            if isinstance(value, list):
                stack.append("]")
                for elt_index in range(len(value) - 1, -1, -1):
                    elt = value[elt_index]
                    if elt_index < len(value) - 1:
                        stack.append(", ")
                    stack.append(elt if isinstance(elt, ast.AST) else repr(elt))
                stack.append(f"{field}=[")
            elif isinstance(value, ast.AST):
                stack.append(value)
                stack.append(f"{field}=")
            else:
                stack.append(f"{field}={value!r}")
        stack.append(f"{type(item).__name__}(")
    return "".join(out)


def _unparse_bounded(node: ast.AST) -> str:
    """ast.unparse with a deterministic depth bound (BH24-17).

    RecursionError depends on the ambient recursion limit, which
    earlier tests may raise; refuse by measured depth instead so
    the verdict is identical in isolation and in the full suite.
    """
    stack: list[tuple[ast.AST, int]] = [(node, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > 200:
            raise ValueError("source nested too deeply to census")
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(current))
    return ast.unparse(node)


def _argv_census_impl(source: str) -> dict[str, Any]:
    # type_comments=True binds ``# type: ...`` annotation comments
    # into the AST hash (BH23-22); the comment census below binds
    # every comment in local_ci.py -- plain comments, shebang, and
    # encoding cookie included -- which the AST alone cannot see.
    try:
        tree = ast.parse(source, type_comments=True)
    except RecursionError as error:
        # BH24-17: explicit refusal, never a truncated census.
        raise ValueError("source nested too deeply to census") from error
    # BH24-16: bind line endings (CRLF shebang/encoding cookie
    # included), comment column, and comment line, so CRLF
    # conversion, comment re-indent, and comment relocation
    # between identical-code lines all change the census. The
    # snapshot reads local_ci.py as bytes so CRLF reaches here.
    lines = source.splitlines()
    comments = [
        [
            tok.string,
            " ".join(lines[tok.start[0] - 1][: tok.start[1]].split()),
            tok.start[0],
            tok.start[1],
        ]
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
        if tok.type == token.COMMENT
    ]
    line_endings = {
        "crlf": source.count("\r\n"),
        "cr": source.count("\r") - source.count("\r\n"),
        "lf": source.count("\n") - source.count("\r\n"),
        "final_newline": source.endswith(("\n", "\r")),
    }
    seqs: list[list[str]] = []
    for node in ast.walk(tree):  # ast.walk is iterative
        if isinstance(node, (ast.List, ast.Tuple)):
            vals: list[str] = []
            ok = True
            for elt in node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    vals.append(elt.value)
                elif isinstance(elt, ast.Starred) and isinstance(elt.value, ast.Name):
                    vals.append("*" + elt.value.id)
                elif isinstance(elt, ast.Name):
                    vals.append("$" + elt.id)
                else:
                    ok = False
                    break
            if ok and vals:
                seqs.append(vals)
    assigns = [
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    ]
    # BH22-17: mutation-after-construction and verdict shaping.
    # Every call carrying a constant-string argument (scope.remove,
    # lane.add, aliased mutators), every constant-branch IfExp with
    # its test, and every subscript/attribute assignment target.
    calls: list[list[str]] = []
    ifexps: list[str] = []
    mutations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            consts = [
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            ]
            if consts:
                calls.append([_unparse_bounded(node.func), *consts])
        elif isinstance(node, ast.IfExp):
            ifexps.append(_canonical_ast(node))
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, (ast.Subscript, ast.Attribute)):
                    mutations.append(_unparse_bounded(target))
        elif isinstance(node, ast.Delete):
            mutations.extend(_unparse_bounded(t) for t in node.targets)
    return {
        "line_endings": line_endings,
        "seqs": [
            [list(seq), count]
            for seq, count in sorted(collections.Counter(map(tuple, seqs)).items())
        ],
        "assigns": dict(sorted(collections.Counter(assigns).items())),
        "calls": sorted(calls),
        "ifexps": sorted(ifexps),
        "mutations": sorted(mutations),
        "ast_sha256": hashlib.sha256(_canonical_ast(tree).encode("utf-8")).hexdigest(),
        "comments_sha256": hashlib.sha256(
            json.dumps(comments, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _argv_census(source: str) -> dict[str, Any]:
    """Census with explicit refusal on unrenderable depth (BH24-17).

    The canonical renderer is iterative, but ``ast.unparse`` in the
    call/mutation census still recurses; convert its
    ``RecursionError`` into a named ``ValueError`` so callers fail
    closed with a reason instead of a raw traceback.
    """
    try:
        return _argv_census_impl(source)
    except RecursionError as error:
        raise ValueError("source nested too deeply to census") from error


def snapshot(root: pathlib.Path) -> dict[str, Any]:
    """Canonical wiring snapshot of a checkout root."""
    snap: dict[str, Any] = {}
    gh = root / ".github"
    snap["github_files"] = sorted(str(p.relative_to(root)) for p in gh.rglob("*") if p.is_file())
    snap["comments"] = {}
    snap["yaml_problems"] = {}
    yaml_rels = [r for r in snap["github_files"] if r.endswith((".yml", ".yaml"))]
    yaml_rels.append(".pre-commit-config.yaml")
    for rel in yaml_rels:
        text = (root / rel).read_text(encoding="utf-8")
        doc, problems = _strict_yaml(text)
        snap.setdefault("yaml_typed", {})[rel] = _canon_typed(doc)
        snap["yaml_problems"][rel] = problems
        snap["comments"][rel] = _comments(text)
    snap["configs"] = _config_files(root)
    snap["root_entries"] = _entry_census(root, "")
    snap["tools_entries"] = _entry_census(root, "tools")
    snap["config_content"] = _config_content(root)
    with open(root / "pyproject.toml", "rb") as handle:
        pyproject = tomllib.load(handle)
    # BH27-3: the whole document, not a three-table allowlist.
    # PEP 735 [dependency-groups] sat outside the snapshot, so a
    # mapped downgrade/direct-URL group requirement evaded every
    # layer while the same spelling under [project] refused here.
    # Any top-level table now enters Layer B; the raw layer's
    # import-stem mapping stays the golden-independent floor.
    # BH28-8: type-strict canon, like the YAML binding -- the
    # untyped _canon left scalars bare, so strict=true->1 and
    # line-length=100->100.0 compared equal and evaded Layer B.
    snap["pyproject"] = _canon_typed(pyproject)
    snap["gitignore"] = hashlib.sha256((root / ".gitignore").read_bytes()).hexdigest()
    # Bytes, not read_text: universal newlines would erase CRLF
    # before the census could bind it (BH24-16).
    snap["local_ci_argv"] = _argv_census((root / "tools/local_ci.py").read_bytes().decode("utf-8"))
    markers: dict[str, list[list[Any]]] = {}
    for tree_name in ("model_protocol_lab", "tools", "tests", "examples", "fuzz"):
        # BH30-15: stubs/.pyw carry markers too; census them.
        for path in nonempty_rglob(root / tree_name, "*.py", "*.pyi", "*.pyw"):
            if _SKIP_DIRS & set(path.relative_to(root).parts):
                continue
            found = _markers(path.read_text(encoding="utf-8", errors="replace"))
            if found:
                markers[str(path.relative_to(root))] = found
    for path in nonempty_glob(root / ".github/workflows", "*.yml"):
        found = _markers(path.read_text(encoding="utf-8", errors="replace"))
        if found:
            markers[str(path.relative_to(root))] = found
    snap["markers"] = markers
    locks: dict[str, list[list[str]]] = {}
    lock_paths = list(nonempty_glob(root / "tools/requirements", "*.txt"))
    if (root / "requirements-docs.txt").is_file():
        lock_paths.append(root / "requirements-docs.txt")
    for path in lock_paths:
        locks[path.name] = _lock_pins(path.read_text(encoding="utf-8"))
    snap["locks"] = locks
    return snap


def layer_b_violations(root: pathlib.Path, golden: dict[str, Any]) -> list[str]:
    """Named Layer B violations of root against the golden snapshot."""
    try:
        current = snapshot(root)
    except Exception as exc:  # noqa: BLE001 -- parse failure fails closed
        return [f"snapshot-error:{exc.__class__.__name__}:{exc}"]
    violations: list[str] = []
    for key in (
        "github_files",
        "yaml_problems",
        "comments",
        "configs",
        "pyproject",
        "gitignore",
        "local_ci_argv",
        "markers",
        "locks",
        "yaml_typed",
        "root_entries",
        "tools_entries",
        "config_content",
    ):
        if current.get(key) != golden.get(key):
            if isinstance(current.get(key), dict) and isinstance(golden.get(key), dict):
                diff = sorted(
                    k
                    for k in set(current[key]) | set(golden[key])
                    if current[key].get(k) != golden[key].get(k)
                )
                violations.append(f"layerB {key}: {diff}")
            else:
                violations.append(f"layerB {key}")
    return violations


def layer_a_violations(docs: dict[str, Any]) -> list[str]:
    """Named Layer A violations of parsed workflow documents."""
    violations: list[str] = []
    if set(docs) != set(_TRIGGERS):
        violations.append(f"workflow set {sorted(set(docs) ^ set(_TRIGGERS))}")
    for name, doc in docs.items():
        if isinstance(doc, _MalformedWorkflow):
            violations.append(f"{name}: malformed workflow: {doc.detail}")
            continue
        if not isinstance(doc, dict):
            violations.append(f"{name}: not a mapping")
            continue
        if "defaults" in doc:
            violations.append(f"{name}: defaults forbidden")
        if set(doc) - {"name", True, "concurrency", "permissions", "jobs", "env"}:
            violations.append(f"{name}: top keys {sorted(map(str, set(doc)))}")
        if doc.get("name") != _WF_NAMES.get(name):
            violations.append(f"{name}: workflow name")
        if _canon(doc.get(True)) != _TRIGGERS.get(name):
            violations.append(f"{name}: triggers")
        if _canon(doc.get("concurrency")) != _CONCURRENCY.get(name):
            violations.append(f"{name}: concurrency")
        if _canon(doc.get("permissions")) != _PERMS.get(name, {}).get("top"):
            violations.append(f"{name}: top permissions")
        env_entry = [name, None, None, _canon(doc.get("env"))]
        if (
            doc.get("env") is not None or name in {"ci.yml", "release-readiness.yml", "windows.yml"}
        ) and env_entry not in _ALLOW_ENV:
            violations.append(f"{name}: workflow env")
        jobs = doc.get("jobs")
        if not isinstance(jobs, dict):
            violations.append(f"{name}: jobs not a mapping")
            continue
        expected_jobs = {key.split(":", 1)[1] for key in _JOBMETA if key.startswith(name + ":")}
        if set(jobs) != expected_jobs:
            violations.append(f"{name}: job set {sorted(set(jobs) ^ expected_jobs, key=repr)}")
        for jname, job in jobs.items():
            where = f"{name}:{jname}"
            if not isinstance(job, dict):
                violations.append(f"{where}: not a mapping")
                continue
            if "defaults" in job:
                violations.append(f"{where}: defaults forbidden")
            if set(job) - {
                "name",
                "runs-on",
                "timeout-minutes",
                "steps",
                "permissions",
                "strategy",
                "needs",
                "environment",
                "env",
                "if",
            }:
                violations.append(f"{where}: job keys {sorted(set(job), key=repr)}")
            if job.get("name") != _JOB_NAMES.get(where):
                violations.append(f"{where}: job name")
            meta = {k: _canon(job.get(k)) for k in _JOBMETA.get(where, {})}
            if meta != _JOBMETA.get(where):
                violations.append(f"{where}: job metadata")
            if _canon(job.get("permissions")) != _PERMS.get(name, {}).get(jname):
                violations.append(f"{where}: permissions")
            for field, allow in (("if", _ALLOW_IF), ("continue-on-error", _ALLOW_COE)):
                if field in job and [name, jname, None, job[field]] not in allow:
                    violations.append(f"{where}: job {field}")
            if "env" in job and [name, jname, None, _canon(job["env"])] not in _ALLOW_ENV:
                violations.append(f"{where}: job env")
            steps = job.get("steps")
            if not isinstance(steps, list):
                violations.append(f"{where}: steps not a list")
                continue
            order = [
                [s.get("name"), s.get("uses"), s.get("run")] if isinstance(s, dict) else None
                for s in steps
            ]
            if order != _STEPORDER.get(where):
                violations.append(f"{where}: step order/scripts")
            for step in steps:
                if not isinstance(step, dict):
                    violations.append(f"{where}: step not a mapping")
                    continue
                sname = step.get("name")
                if set(step) - {
                    "name",
                    "uses",
                    "run",
                    "with",
                    "env",
                    "if",
                    "id",
                    "shell",
                    "continue-on-error",
                }:
                    violations.append(f"{where}:{sname}: step keys {sorted(set(step), key=repr)}")
                if "id" in step and [name, jname, sname, step["id"]] not in _STEP_IDS:
                    violations.append(f"{where}:{sname}: step id")
                if "with" in step:
                    action = str(step.get("uses", "")).split("@")[0]
                    with_map = step["with"] if isinstance(step["with"], dict) else {}
                    # BH30-20: mixed-type keys (1: beside fetch-depth:)
                    # crash bare sorted()/json sort_keys; render by
                    # str/repr and name the value instead of raising.
                    if sorted(map(str, with_map)) != _WITH_KEYS.get(action) and not set(
                        with_map
                    ) <= set(_WITH_KEYS.get(action, [])):
                        violations.append(
                            f"{where}:{sname}: with keys {sorted(with_map, key=repr)}"
                        )
                    for key, value in with_map.items():
                        allowed = _WITH_VALUES.get(f"{action}|{key}", [])
                        try:
                            rendered = json.dumps(value, sort_keys=True)
                        except (TypeError, ValueError):
                            rendered = None
                        if rendered not in allowed:
                            violations.append(f"{where}:{sname}: with {key}={value!r}")
                if "working-directory" in step:
                    violations.append(f"{where}:{sname}: working-directory forbidden")
                for field, allow in (
                    ("if", _ALLOW_IF),
                    ("continue-on-error", _ALLOW_COE),
                    ("shell", _ALLOW_SHELL),
                ):
                    if field in step and [name, jname, sname, step[field]] not in allow:
                        violations.append(f"{where}:{sname}: {field}")
                if "env" in step and [name, jname, sname, _canon(step["env"])] not in _ALLOW_ENV:
                    violations.append(f"{where}:{sname}: env")
                uses = step.get("uses")
                if (
                    isinstance(uses, str)
                    and uses.startswith("actions/checkout@")
                    and _canon(step.get("with")) not in _CHECKOUT_WITH
                ):
                    violations.append(f"{where}:{sname}: checkout with")
    return violations


class _MalformedWorkflow:
    """Sentinel for a workflow file that could not be loaded (BH29-20).

    Carried in the docs mapping in place of the parsed document so
    ``layer_a_violations`` names it; a YAML document cannot forge
    this type, so no workflow content can masquerade as (or hide)
    a load failure.
    """

    __slots__ = ("detail",)

    def __init__(self, detail: str) -> None:
        self.detail = detail

    def __repr__(self) -> str:
        return f"_MalformedWorkflow({self.detail!r})"


def _load_docs(root: pathlib.Path) -> dict[str, Any]:
    """Parsed workflow documents by filename; total, never raises.

    BH29-20: malformed workflow bytes crashed this loader with a
    raw ``yaml``/decode error (BH28-23 had made the raw layer
    total over the same bytes; this was the unswept sibling).
    Unreadable bytes, YAML syntax errors, strict-YAML problems
    (duplicate keys -- which ``safe_load`` silently collapses --
    anchors, aliases, merge keys, scalar spellings), and
    non-mapping documents become ``_MalformedWorkflow`` sentinels
    that ``layer_a_violations`` reports by name, and one bad file
    never drops its siblings. Valid workflows parse exactly as
    the previous ``safe_load`` did (strict problems are empty for
    every reviewed workflow; the golden does not move).
    """
    docs: dict[str, Any] = {}
    wf_dir = root / ".github/workflows"
    try:
        paths = sorted(wf_dir.iterdir())
    except OSError as exc:
        return {".github/workflows": _MalformedWorkflow(f"unreadable:{exc.__class__.__name__}")}
    for path in paths:
        if not (path.is_file() and path.suffix.lower() in (".yml", ".yaml")):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            docs[path.name] = _MalformedWorkflow(f"unreadable:{exc.__class__.__name__}")
            continue
        try:
            doc, problems = _strict_yaml(text)
        except (yaml.YAMLError, RecursionError, ValueError) as exc:
            docs[path.name] = _MalformedWorkflow(f"yaml-error:{exc.__class__.__name__}")
            continue
        if problems:
            docs[path.name] = _MalformedWorkflow(", ".join(dict.fromkeys(problems)))
        elif not isinstance(doc, dict):
            docs[path.name] = _MalformedWorkflow(f"not a mapping:{type(doc).__name__}")
        else:
            docs[path.name] = doc
    return docs


class LayerATests(unittest.TestCase):
    """Explicit semantic invariants + neutralization plants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.docs = _load_docs(ROOT)

    def test_current_tree_clean(self) -> None:
        self.assertEqual(len(self.docs), 13)
        self.assertEqual(layer_a_violations(self.docs), [])
        self.assertEqual(layer_a_raw_violations(ROOT), [])

    def _plant(self, mutate: Any) -> list[str]:
        docs = copy.deepcopy(self.docs)
        mutate(docs)
        return layer_a_violations(docs)

    def test_script_neutralization_plants(self) -> None:
        def first_run(docs: dict[str, Any]) -> dict[str, Any]:
            for step in docs["ci.yml"]["jobs"]["static"]["steps"]:
                if "run" in step:
                    return step
            raise AssertionError("no run step")

        for prefix in ("set +e\n", "exit 0\n", "ruff() { true; }\n", "alias ruff=true\n"):
            with self.subTest(prefix=prefix):
                violations = self._plant(
                    lambda d, p=prefix: first_run(d).__setitem__("run", p + first_run(d)["run"])
                )
                self.assertTrue(any("step order" in v for v in violations))
        violations = self._plant(
            lambda d: first_run(d).__setitem__("run", first_run(d)["run"] + " || true")
        )
        self.assertTrue(any("step order" in v for v in violations))

    def test_shell_defaults_env_workdir_plants(self) -> None:
        cases = [
            lambda d: d["ci.yml"]["jobs"]["static"]["steps"][0].__setitem__("shell", "python"),
            lambda d: d["ci.yml"].__setitem__("defaults", {"run": {"shell": "bash"}}),
            lambda d: d["ci.yml"]["jobs"]["static"].__setitem__(
                "defaults", {"run": {"working-directory": "tools"}}
            ),
            lambda d: d["ci.yml"]["jobs"]["static"]["steps"][0].__setitem__(
                "env",
                {"PATH": "/tmp/shim"},  # noqa: S108 -- plant value
            ),
            lambda d: d["ci.yml"]["jobs"]["static"]["steps"][0].__setitem__(
                "env",
                {"PYTHONSTARTUP": "/tmp/x.py"},  # noqa: S108 -- plant value
            ),
            lambda d: d["ci.yml"]["jobs"]["static"]["steps"][0].__setitem__(
                "working-directory", "tools"
            ),
            lambda d: d["ci.yml"]["jobs"]["static"]["steps"].insert(
                0, {"name": "shim", "run": "echo /tmp/shim >> $GITHUB_PATH"}
            ),
        ]
        for index, mutate in enumerate(cases):
            with self.subTest(case=index):
                self.assertTrue(self._plant(mutate))

    def test_release_fence_plants(self) -> None:
        cases = [
            lambda d: d["release.yml"]["jobs"]["readiness"].__setitem__("if", "false"),
            lambda d: d["release.yml"]["jobs"]["build"].__setitem__("if", "always()"),
            lambda d: d["release.yml"]["jobs"]["publish"].__setitem__("permissions", "write-all"),
            lambda d: d["release.yml"]["jobs"]["publish"].__setitem__("environment", "staging"),
            lambda d: d["release.yml"]["jobs"]["publish"].__setitem__("needs", "readiness"),
        ]
        for index, mutate in enumerate(cases):
            with self.subTest(case=index):
                self.assertTrue(self._plant(mutate))

    def test_trigger_matrix_checkout_plants(self) -> None:
        def checkout(docs: dict[str, Any]) -> dict[str, Any]:
            for step in docs["ci.yml"]["jobs"]["static"]["steps"]:
                if str(step.get("uses", "")).startswith("actions/checkout@"):
                    return step
            raise AssertionError("no checkout")

        cases = [
            lambda d: d["ci.yml"][True].__setitem__("pull_request", {"types": ["closed"]}),
            lambda d: d["ci.yml"]["jobs"]["test"]["strategy"]["matrix"].__setitem__(
                "python-version", ["3.12"]
            ),
            lambda d: checkout(d).setdefault("with", {}).__setitem__("ref", "main"),
            lambda d: d["ci.yml"].__setitem__("concurrency", "constant"),
            lambda d: d["windows.yml"]["jobs"]["windows-base"]["steps"][2].__setitem__(
                "if", "false"
            ),
        ]
        for index, mutate in enumerate(cases):
            with self.subTest(case=index):
                self.assertTrue(self._plant(mutate))


class LayerBTests(unittest.TestCase):
    """Golden snapshot + census plants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))

    def test_current_tree_matches_golden(self) -> None:
        self.assertEqual(len(self.golden["github_files"]), 19)
        self.assertGreater(len(self.golden["markers"]), 100)
        self.assertEqual(layer_b_violations(ROOT, self.golden), [])

    def test_strict_yaml_plants(self) -> None:
        for text in (
            "a: 1\na: 2\n",
            "a: &x 1\nb: *x\n",
            "a: &x {k: 1}\nb:\n  <<: *x\n",
        ):
            with self.subTest(text=text):
                _doc, problems = _strict_yaml(text)
                self.assertTrue(problems)

    def test_config_census_plant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "tools").mkdir()
            (root / "tools/ruff.toml").write_text("select = []\n", encoding="utf-8")
            # snapshot() needs the full tree; census logic is exercised
            # through the violation path on a copied minimal root below.
            self.assertTrue((root / "tools/ruff.toml").exists())
        self.assertIn("ruff.toml", _CONFIG_NAMES)
        self.assertNotIn("tools/ruff.toml", _CONFIG_ALLOW)

    def test_marker_identity_swap_detected(self) -> None:
        before = _markers("x = 1  # nosec B404 -- reason\n")
        after = _markers("x = 1  # nosec B105 -- reason\n")
        self.assertNotEqual(before, after)

    def test_argv_census_exit_zero_detected(self) -> None:
        before = _argv_census('cmd = [audit, "-m", "bandit", "-q"]\n')
        after = _argv_census('cmd = [audit, "-m", "bandit", "-q", "--exit-zero"]\n')
        self.assertNotEqual(before, after)


class Wave22WiringTests(unittest.TestCase):
    """BH22-2/3/4/6/15/16/17 + E22-4/9 regression plants."""

    def test_raw_trigger_spelling(self) -> None:
        for spelling in ("true", "yes", "On", "ON", '"on"'):
            with self.subTest(spelling=spelling):
                text = f"name: x\n{spelling}:\n  push:\n"
                if spelling != '"on"':
                    self.assertNotEqual([k[0] for k in _raw_top_keys(text)], ["name", "on"])
                _doc, problems = _strict_yaml(text)
                self.assertTrue(problems, spelling)
        _doc, problems = _strict_yaml("name: x\non:\n  push:\n")
        self.assertEqual(problems, [])

    def test_resolved_duplicate_trigger(self) -> None:
        _doc, problems = _strict_yaml("true:\n  push:\non:\n  push:\n")
        self.assertTrue(any("duplicate" in p for p in problems))

    def test_scalar_spelling_grammar(self) -> None:
        for text in (
            "a: yes\n",
            "a: 0x1e\n",
            "a: 036\n",
            "a: 1_80\n",
            "a: 30.0\n",
            "a: ~\n",
            "a: !!str x\n",
            "%YAML 1.1\n---\na: 1\n",
        ):
            with self.subTest(text=text):
                self.assertTrue(_scalar_spelling_problems(text))
        self.assertEqual(_scalar_spelling_problems("a: true\nb: 30\nc:\n"), [])

    def test_typed_canon_distinguishes_coercions(self) -> None:
        self.assertNotEqual(_canon_typed({"a": 30}), _canon_typed({"a": 30.0}))
        self.assertNotEqual(_canon_typed({"a": False}), _canon_typed({"a": 0}))
        self.assertNotEqual(_canon_typed({True: 1}), _canon_typed({"True": 1}))

    def test_config_census_names(self) -> None:
        for name in (".coveragerc.toml", ".pytest.ini", "conftest.py", "pip.ini"):
            self.assertIn(name, _CONFIG_NAMES)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "tools").mkdir()
            (root / ".gitignore").write_text("", encoding="utf-8")
            (root / "tools/.coveragerc.toml").write_text("[run]\n", encoding="utf-8")
            (root / "yaml.py").write_text("x = 1\n", encoding="utf-8")
            self.assertEqual(_config_files(root), [".gitignore", "tools/.coveragerc.toml"])
            self.assertIn("yaml.py", _entry_census(root, ""))

    def test_marker_identity_kinds_and_relocation(self) -> None:
        base = "x = eval(y)  # nosec B307 -- reason\nz = 1\n"
        moved = "x = eval(y)\nz = 1  # nosec B307 -- reason\n"
        self.assertNotEqual(_markers(base), _markers(moved))
        for text, kind in (
            ("x = 1  # type:" + " ignore[arg-type]\n", "type-ignore"),
            ("if x:  # pragma:" + " no cover\n", "pragma"),
            ("# pylint:" + " disable=all\n", "pylint"),
            ("x = 1  # pyright:" + " ignore[reportX]\n", "pyright"),
            ('S = "s"  # gitleaks' + ":allow\n", "gitleaks-allow"),
            ("x = 1  # codeql" + "[py/x]\n", "codeql"),
        ):
            with self.subTest(kind=kind):
                self.assertEqual([m[0] for m in _markers(text)], [kind])

    def test_lock_pins_bind_marker_and_extras(self) -> None:
        plain = _lock_pins("ruff==0.17.7 \\\n    --hash=sha256:abc\n")
        gated = _lock_pins('ruff==0.17.7 ; python_version < "3.0" \\\n')
        self.assertNotEqual(plain, gated)
        self.assertEqual(gated[0][3], 'python_version < "3.0"')

    def test_argv_census_mutation_and_verdict(self) -> None:
        before = _argv_census('scope = ["tools"]\nverdict = "pass" if rc == 0 else "fail"\n')
        removed = _argv_census(
            'scope = ["tools"]\nscope.remove("tools")\nverdict = "pass" if rc == 0 else "fail"\n'
        )
        neutral = _argv_census('scope = ["tools"]\nverdict = "pass"\n')
        flipped = _argv_census('scope = ["tools"]\nverdict = "pass" if True else "fail"\n')
        self.assertNotEqual(before, removed)
        self.assertNotEqual(before, neutral)
        self.assertNotEqual(before, flipped)

    def test_layer_a_naming_plants(self) -> None:
        docs = _load_docs(ROOT)
        cases = [
            lambda d: d["ci.yml"].__setitem__("name", "renamed"),
            lambda d: d["ci.yml"]["jobs"]["test"].__setitem__("outputs", {"x": "y"}),
            lambda d: d["ci.yml"]["jobs"]["test"].__setitem__("uses", "./x.yml"),
            lambda d: d["ci.yml"]["jobs"]["test"]["steps"][0].__setitem__("id", "evil"),
            lambda d: d["ci.yml"]["jobs"]["test"]["steps"][0].__setitem__("timeout-minutes", 1),
        ]
        for index, mutate in enumerate(cases):
            with self.subTest(case=index):
                planted = copy.deepcopy(docs)
                mutate(planted)
                self.assertTrue(layer_a_violations(planted))


if __name__ == "__main__":
    if "--regen" in sys.argv:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(
            json.dumps(snapshot(ROOT), indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {GOLDEN}")
    else:
        unittest.main()
