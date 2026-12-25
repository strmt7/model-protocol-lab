# Contributing

Thank you for helping improve Model Protocol Lab. This document is the
complete route from a fresh checkout to a mergeable change: setup, the
verification gate, the conventions the project actually enforces, and
how to report problems. The maintainer reviews everything; the public
CLI is stable, so anything that would rename or remove a command or
flag is discussed in an issue first. By contributing, you agree that
your contributions are licensed under the project's MIT license.

## What belongs here

Wanted: bug fixes with a reproducing test; documentation corrections;
new format families backed by a primary source for the format; new
probes that start from a design document (see "Documentation
obligations"). Not wanted, by design: anything that downloads models
or executes remote code, hosted-service or network features (the lab
is local-only), and benchmark leaderboards or rankings (the selection
rule abstains on ties rather than ranking — that is the point of the
tool). For anything larger than a trivial fix, open an issue first so
the direction is agreed before the work is done.

## Setup

Python 3.11 or newer is required (CI tests 3.11, 3.12 and 3.13). Use a
dedicated virtual environment. The canonical setup installs the same
hash-pinned requirement locks CI installs, in the same order — this is
the only setup whose tool versions are the versions the gate is
enforced with:

```sh
python -m venv .venv
source .venv/bin/activate            # POSIX
# .venv\Scripts\activate             # Windows (cmd.exe)
# .venv\Scripts\Activate.ps1         # Windows (PowerShell)
python -m pip install --require-hashes -r tools/requirements/pip.txt
python -m pip install --require-hashes -r tools/requirements/dev.txt
python -m pip install --no-deps -e .
```

The first install line installs the pinned pip itself, so the
hash-verified installs below it run under a known pip (CI does the
same). `dev.txt` carries the lint, type, test and coverage toolchain.
For the full test gate, install the HF lock instead of `dev.txt` — it
is the lock the CI test job installs, and it also pins the local HF
adapter stack (PyTorch/transformers):

```sh
python -m pip install --require-hashes -r tools/requirements/dev-hf.txt
python -m pip install --no-deps -e .
```

To run the complete verification gate below — including `bandit`,
which ships in neither lock above — add the audit lock exactly as the
CI security job does:

```sh
python -m pip install --require-hashes -r tools/requirements/pip-setuptools.txt
python -m pip install --require-hashes -r tools/requirements/audit.txt
```

On Windows, every command in this document is run with `python -m …`
in the activated environment, exactly as written; the hashed locks
resolve on Windows (the Linux-only CUDA pins are platform-marked), and
§ "The verification gate" is the Linux/CI gate — the Windows evidence
boundary is stated in the support matrix in
`docs/STABILITY_CONTRACT.md`.

The package itself has zero runtime dependencies — every lock is
development- or adapter-only.

Quick route (not gate-equivalent): `python -m pip install -e ".[dev]"`
or `".[dev,hf]"` installs the same extras as open version ranges from
`pyproject.toml`, i.e. whatever the newest admissible versions are on
the day you install. That is fine for a first look, but a lint, type
or test result from it can differ from CI's in either direction, and
it is not the setup to debug a CI failure with. On a CPU-only Linux
machine using this quick route, install the CPU wheel first
(`python -m pip install torch --index-url
https://download.pytorch.org/whl/cpu`) so the CUDA build is not
downloaded; the hashed route above installs the lock's pinned torch
build as-is.

Optional: the repository ships a pre-commit configuration
(`.pre-commit-config.yaml`, ruff hooks) if you want the lint and format
checks to run on every commit.

## The verification gate

For an exact-commit rehearsal across local checks and hosted jobs, see
[Local release rehearsal](docs/STABLE_RELEASE_LEDGER.md#3-local-release-rehearsal).

Run the full verification from the repository root before opening a
pull request. With the canonical setup above, this is the same gate
CI enforces — same commands, same pinned tool versions; all of it
must be clean:

```sh
ruff check model_protocol_lab tests examples tools
ruff format --check model_protocol_lab tests examples tools
mypy model_protocol_lab
bandit -r model_protocol_lab -q
coverage run -m unittest discover -s tests -t .
coverage report --fail-under=95
coverage_receipt="$(mktemp)"
trap 'rm -- "$coverage_receipt"' EXIT
coverage json -o "$coverage_receipt"
python tools/coverage_gate.py "$coverage_receipt" --repo . --head HEAD
python tools/diff_coverage_gate.py "$coverage_receipt" --base "$(git merge-base HEAD origin/main)"
```

The exact coverage gate checks the combined statement and branch
counts against 95% before rounding. The diff-coverage gate then
checks that at least 90% of the changed package units were exercised:
every added line counts unless it is provably non-executable (blank,
comment, docstring, `TYPE_CHECKING` body), lines coverage.py does not
classify count uncovered unless they continue an executed statement,
and branch arcs from changed lines count too. Pass the commit your
change is based on as `--base` (CI diffs pull requests from their
merge-base and pushes from the previous head). A zero denominator is
reported as such, with the excluded-line count stated.
`python -m pytest -q` runs the same suite and is fine for iteration,
but the coverage invocation above is the exact CI command and the one
whose verdict counts. The full suite is thorough rather than quick
(expect roughly 20–55 minutes depending on hardware).

If you touched `model_protocol_lab/reporting.py`, also run the report
validator tests:

```sh
python -m pytest tests/test_sample_report.py
```

If you changed the sample report inputs, regenerate it — the golden
test requires byte-identical output:

```sh
python examples/make_sample_report.py
```

## A first contribution

You do not need the full suite to start. For a first change, run just
the test file you touched, plus lint on the files you changed:

```sh
python -m pytest tests/test_<area>.py
ruff check <changed files>
ruff format --check <changed files>
```

Then run the full verification above before opening the pull request.

## Conventions

- **Evidence over claims.** Do not claim a behavior you have not
  executed. If you fix a bug, add a failing-then-passing test that
  reproduces it first.
- **Security guarantees are load-bearing.** The adapter must never
  download models, never execute remote model code, and never load
  non-safetensors weights. Any change near `backends.py` needs a test
  proving the guarantee still holds.
- **Public CLI stays stable.** Renaming or removing a command or flag
  is a breaking change; discuss it in an issue first.
- **Determinism.** Report output must be byte-identical for identical
  inputs: no timestamps, no random IDs, no dict-ordering assumptions.
- **Doc honesty.** `VALIDATION.md` keeps an explicit "not established"
  list. Update it when your change moves something across the line —
  in either direction.
- Keep lines within 100 columns (`ruff format` enforces this).

## Documentation obligations

Give a callable an imperative summary. For a short, self-contained operation,
name the input and result directly in that sentence. Use NumPy-style
`Parameters`, `Returns` or `Yields`, and `Raises` sections for public entry
points with several arguments or a result callers must interpret. List
parameters in signature order and use their exact names. Describe accepted
values, units, defaults with behavioral consequences, mutation, and
cancellation where applicable. Keep annotations authoritative for input
types. Describe successful results and distinguish returned failure statuses
from raised exceptions. Document a `None` return through the side effect
the call performs.
[PEP 257](https://peps.python.org/pep-0257/) ·
[NumPy docstring guide](https://numpydoc.readthedocs.io/en/latest/format.html)

Use the source inventory to review callable contracts.

```sh
python tools/callable_contract_audit.py --source .
python tools/callable_contract_audit.py --source . --returns
```

The default report lists parameter names missing from a public callable's
docstring. The second form locates annotated return values without a
`Returns` or `Yields` heading. A clear one-sentence contract can appear in
that report. Verify argument meaning and outcome behavior from callers
and tests. Keep the usage guide current for source files whose bytes
participate in a frozen protocol.

The docs are part of the change, and several of their invariants are
enforced by tests, so a code change that skips them fails the gate:

- **New or changed CLI surface** (commands, flags, output contracts):
  document it in `docs/USAGE.md`, name new `run` probe flags in the
  README's Capabilities section, and add a `CHANGELOG.md` entry under
  `## [Unreleased]` using the per-cycle heading form
  `### Added (cycle NNN — short title, YYYY-MM-DD)` (or the matching
  Keep-a-Changelog category). Every subcommand and flag of the live
  CLI must be mentioned in the changelog — a test measures this.
- **New measurements or probes** are designed before they are built:
  the design, its sources, and its falsification conditions go into a
  `docs/<NAME>_DESIGN.md` and an entry in `docs/RESEARCH_LOG.md`
  first. The research log is a chronological journal — append, never
  rewrite dated entries.
- **Counts in docs are measured, never remembered.** Test counts,
  family counts, file counts and coverage figures in `README.md` and
  `VALIDATION.md` are pinned to the live tree by tests; re-measure
  with the discovery command when you touch them.
- **Validation evidence:** when a change alters what the project can
  claim, update the top evidence section of `VALIDATION.md`; older
  sections are historical snapshots and keep their own era's numbers.

## What happens after you open a pull request

One maintainer reviews everything, on a best-effort basis — there is
no review SLA (see `SUPPORT.md`). Small, single-purpose pull requests
with a green gate are reviewed first; a polite ping on the pull
request is welcome if a week passes without a response. Draft pull
requests are a fine way to get early direction on a larger change.

## Project governance

This is a single-maintainer project, stated plainly rather than
dressed up: the maintainer makes the decisions, in the open, in
issues and pull requests, and this document — like every other file
here — changes by pull request. There is no succession process and no
committee; if that ever changes, this section changes with it.
Complaints about the maintainer go to GitHub's own reporting tools,
which do not terminate at the maintainer (see `CODE_OF_CONDUCT.md`).

## Reporting issues

Use the issue templates in `.github/ISSUE_TEMPLATE/`. Include the exact
command, the full error output, your Python version
(`python --version`), and how the package was installed. For adapter
problems, include the `doctor` report (redact paths if needed) —
never attach model weights. Security defects never go in public
issues; use the private route in `SECURITY.md`.
