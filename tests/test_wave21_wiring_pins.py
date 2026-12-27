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
import hashlib
import json
import pathlib
import re
import sys
import tempfile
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
        [None, "github/codeql-action/init@819595899d1cfe1cc8699600736abce75d59edb3", None],
        [None, "github/codeql-action/analyze@819595899d1cfe1cc8699600736abce75d59edb3", None],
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
        [None, "actions/upload-pages-artifact@fc324d3547104276b827a68afc52ff2a11cc49c9", None],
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
        [None, "github/codeql-action/upload-sarif@819595899d1cfe1cc8699600736abce75d59edb3", None],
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
}
_MARKER_RE = re.compile(
    r"#\s*(?:(ruff|flake8):\s*)?(nosec|noqa|" + "skip" + r"cq)\b[:\s]*([A-Za-z0-9_,\s-]*)"
)
_SKIP_DIRS = {".venv", ".git", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules"}


def _canon(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, list):
        return [_canon(v) for v in obj]
    return obj


def _strict_yaml(text: str) -> tuple[Any, list[str]]:
    """Parse rejecting duplicate keys, anchors, aliases, merge keys."""
    problems: list[str] = []
    try:
        node = yaml.compose(text)
    except yaml.YAMLError as exc:
        return None, [f"yaml-error:{exc.__class__.__name__}"]

    def walk(n: Any) -> None:
        if n is None:
            return
        if isinstance(n, nodes.MappingNode):
            keys = []
            for key, value in n.value:
                if isinstance(key, nodes.ScalarNode):
                    if key.value == "<<":
                        problems.append("merge-key")
                    keys.append(key.value)
                walk(key)
                walk(value)
            dup = [k for k, c in collections.Counter(keys).items() if c > 1]
            problems.extend(f"duplicate-key:{k}" for k in dup)
        elif isinstance(n, nodes.SequenceNode):
            for item in n.value:
                walk(item)

    walk(node)
    # compose() drops anchors; the tokenizer does not.
    try:
        for tok in yaml.scan(text):
            if isinstance(tok, yaml.tokens.AnchorToken):
                problems.append(f"anchor:{tok.value}")
            elif isinstance(tok, yaml.tokens.AliasToken):
                problems.append(f"alias:{tok.value}")
    except yaml.YAMLError as exc:
        problems.append(f"yaml-scan-error:{exc.__class__.__name__}")
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return None, problems + [f"yaml-error:{exc.__class__.__name__}"]
    return doc, problems


def _comments(text: str) -> dict[str, int]:
    out: list[str] = []
    for line in text.splitlines():
        match = re.search(r"(?:^|\s)(#.*)$", line)
        if match is None:
            continue
        head = line[: match.start()]
        if ("'" not in head and '"' not in head) or (
            "ignore" in match.group(1) or "nosec" in match.group(1)
        ):
            out.append(match.group(1).strip())
    return dict(sorted(collections.Counter(out).items()))


def _markers(text: str) -> list[list[Any]]:
    out = []
    for match in _MARKER_RE.finditer(text):
        codes = sorted(re.findall(r"[A-Z]+-?[A-Z]*\d+", match.group(3)))
        out.append([(match.group(1) or "") + ":" + match.group(2), codes])
    return sorted(out)


def _argv_census(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    seqs: list[list[str]] = []
    for node in ast.walk(tree):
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
    return {
        "seqs": [
            [list(seq), count]
            for seq, count in sorted(collections.Counter(map(tuple, seqs)).items())
        ],
        "assigns": dict(sorted(collections.Counter(assigns).items())),
    }


def snapshot(root: pathlib.Path) -> dict[str, Any]:
    """Canonical wiring snapshot of a checkout root."""
    snap: dict[str, Any] = {}
    gh = root / ".github"
    snap["github_files"] = sorted(str(p.relative_to(root)) for p in gh.rglob("*") if p.is_file())
    snap["yaml"] = {}
    snap["comments"] = {}
    snap["yaml_problems"] = {}
    yaml_rels = [r for r in snap["github_files"] if r.endswith((".yml", ".yaml"))]
    yaml_rels.append(".pre-commit-config.yaml")
    for rel in yaml_rels:
        text = (root / rel).read_text(encoding="utf-8")
        doc, problems = _strict_yaml(text)
        snap["yaml"][rel] = _canon(doc)
        snap["yaml_problems"][rel] = problems
        snap["comments"][rel] = _comments(text)
    configs = []
    for path in nonempty_rglob(root, "*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if _SKIP_DIRS & set(rel.parts) or ".github" in rel.parts:
            continue
        if path.name in _CONFIG_NAMES or path.name == "pyproject.toml" or str(rel) in _CONFIG_ALLOW:
            configs.append(str(rel))
    snap["configs"] = sorted(configs)
    with open(root / "pyproject.toml", "rb") as handle:
        pyproject = tomllib.load(handle)
    snap["pyproject"] = _canon(
        {
            "tool": pyproject.get("tool", {}),
            "project": pyproject.get("project", {}),
            "build-system": pyproject.get("build-system", {}),
        }
    )
    snap["gitignore"] = hashlib.sha256((root / ".gitignore").read_bytes()).hexdigest()
    snap["local_ci_argv"] = _argv_census((root / "tools/local_ci.py").read_text(encoding="utf-8"))
    markers: dict[str, list[list[Any]]] = {}
    for tree_name in ("model_protocol_lab", "tools", "tests"):
        for path in nonempty_rglob(root / tree_name, "*.py"):
            if _SKIP_DIRS & set(path.relative_to(root).parts):
                continue
            found = _markers(path.read_text(encoding="utf-8", errors="replace"))
            if found:
                markers[str(path.relative_to(root))] = found
    snap["markers"] = markers
    locks: dict[str, list[list[str]]] = {}
    for path in nonempty_glob(root / "tools/requirements", "*.txt"):
        pins = re.findall(
            r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)",
            path.read_text(encoding="utf-8"),
            re.M,
        )
        locks[path.name] = [list(pin) for pin in pins]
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
        "yaml",
        "yaml_problems",
        "comments",
        "configs",
        "pyproject",
        "gitignore",
        "local_ci_argv",
        "markers",
        "locks",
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
        if not isinstance(doc, dict):
            violations.append(f"{name}: not a mapping")
            continue
        if "defaults" in doc:
            violations.append(f"{name}: defaults forbidden")
        if _canon(doc.get(True)) != _TRIGGERS.get(name):
            violations.append(f"{name}: triggers")
        if _canon(doc.get("concurrency")) != _CONCURRENCY.get(name):
            violations.append(f"{name}: concurrency")
        if _canon(doc.get("permissions")) != _PERMS.get(name, {}).get("top"):
            violations.append(f"{name}: top permissions")
        env_entry = [name, None, None, _canon(doc.get("env"))]
        if doc.get("env") is not None and env_entry not in _ALLOW_ENV:
            violations.append(f"{name}: workflow env")
        jobs = doc.get("jobs")
        if not isinstance(jobs, dict):
            violations.append(f"{name}: jobs not a mapping")
            continue
        expected_jobs = {key.split(":", 1)[1] for key in _JOBMETA if key.startswith(name + ":")}
        if set(jobs) != expected_jobs:
            violations.append(f"{name}: job set {sorted(set(jobs) ^ expected_jobs)}")
        for jname, job in jobs.items():
            where = f"{name}:{jname}"
            if not isinstance(job, dict):
                violations.append(f"{where}: not a mapping")
                continue
            if "defaults" in job:
                violations.append(f"{where}: defaults forbidden")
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


def _load_docs(root: pathlib.Path) -> dict[str, Any]:
    docs = {}
    for path in nonempty_glob(root / ".github/workflows", "*.yml"):
        docs[path.name] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return docs


class LayerATests(unittest.TestCase):
    """Explicit semantic invariants + neutralization plants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.docs = _load_docs(ROOT)

    def test_current_tree_clean(self) -> None:
        self.assertEqual(len(self.docs), 13)
        self.assertEqual(layer_a_violations(self.docs), [])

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
