# Development handover

This handover applies to `strmt7/model-protocol-lab`. The current
status plan records the latest verified commit, supported test cells,
and remaining release work. The release ledger records each finding's
disposition and the evidence required to advance a candidate.
[Status and implementation plan](STATUS_AND_IMPLEMENTATION_PLAN.md) ·
[Stable-release ledger](STABLE_RELEASE_LEDGER.md)

## Start here

1. Confirm the local checkout and GitHub `main` point to the expected
   commit. Read the root agent instructions and run
   `python tools/agent_context.py startup` before reviewing source.
2. Select work from the current status plan. Read the implementation,
   its public contract, and the tests protecting existing behavior.
   For an audit finding, reconcile the dated evidence with the current
   source before deciding whether a fix is still needed.
3. Reproduce the behavior before editing. Keep ordinary inputs and
   previously accepted data in the comparison. Record the source or
   artifact identity for each result.
4. Work with one integration writer in the primary `main` checkout.
   Keep the candidate frozen during the full suite. Source mutation
   tests temporarily change files, so only one suite may use that
   checkout at a time.
5. Use `python tools/deepsource_github.py --commit FULL_SHA` to observe
   DeepSource availability directly via GitHub. An explicit quota skip
   is blocked-external (RR-05); do not troubleshoot credentials or retry
   inventory retrieval for a proven quota skip. After refill, require
   successful analysis and the complete exact-commit inventory.
6. Update the status and reference docs where the change affects a
   public contract. Preserve dated observations in the research and
   validation records. Link each new result to its test scope and
   exact commit.
   [Contributor workflow](https://github.com/strmt7/model-protocol-lab/blob/main/CONTRIBUTING.md) ·
   [User documentation](USAGE.md) · [Validation record](https://github.com/strmt7/model-protocol-lab/blob/main/VALIDATION.md)

## Verification

Run the repository's static checks before its exact coverage suite.
Use the pinned environment and the coverage denominator that includes
both statements and branches. The rounded display percentage is a
summary. The exact coverage gate enforces the threshold.

```sh
ruff check .
ruff format --check .
mypy --strict model_protocol_lab
bandit -r model_protocol_lab -q
coverage run -m unittest discover -s tests -t .
coverage report --fail-under=95
coverage json -o /tmp/mpl-coverage.json
python tools/coverage_gate.py /tmp/mpl-coverage.json
```

If verification is interrupted, check the candidate tree for leftover
mutants before trusting another run. A mutation subprocess that fails
to collect, import, or run its assertions gives an inconclusive
result. MkDocs strict builds and internal link checks cover the
documentation tree, including example navigation.

For a release candidate, run the local rehearsal against a clean
commit. Verification covers an executable source distribution,
installed wheel origin, the artifact manifest, targeted replay, and
the exact hosted jobs called by release policy. Record platform and
runtime scope and verify the analyzer evidence for the same commit.
[Local rehearsal](STABLE_RELEASE_LEDGER.md#3-local-release-rehearsal) ·
[Findings guard](SECURITY.md)

## Commit discipline

- Commit through the authenticated official GitHub connector or GitHub
  API. Read the ref and parent tree first. Build the tree from the tested
  index and let GitHub assign author and committer fields.
- Read back the commit metadata and tree before advancing main. Send
  a non-forced update based on the verified parent. Read the new
  GitHub ref, exact commit and changed blobs, then align the local
  branch while preserving unrelated work.
- Check every required hosted job on that commit. Pending or missing
  evidence stays open. Use the original analyzer receipt when the
  release policy requires it.
- Keep confidential account data, private file paths, raw observations,
  and credentials out of tracked content and remote artifacts.
  Rebuild dependency hashes across supported targets when a dependency
  changes. Preserve historical artifact identities.

## November audit snapshot

The November 10 audit reviewed `d8a1346343e1b50b28bf567ab6b193b38fc79608`.
Its 579-path inventory combines whole-tree structural checks with
targeted manual and behavioral review. The audit package preserves
its original execution results, unsupported cases, reproductions,
and recommended work packages. The stable-release ledger records
subsequent evidence and superseding results.
[Audit entry point](audit/2026-11-10/README.md) ·
[Report](audit/2026-11-10/REPORT.md) ·
[Implementation plan](audit/2026-11-10/PLAN.md) ·
[Source inventory](audit/2026-11-10/inventory.csv)

## Release decision

Continue CPU-verifiable source fixes, documentation, package tests,
and exact behavioral replays on `main` while external cells are
pending. GPU evidence belongs to the actual model, device, and
runtime tested. Analyzer authorization, gated checkpoint licensing,
history changes, and publication require the repository owner's
decision. Use approved credential channels for external access.

An exact candidate needs the release policy, installed-artifact
rehearsal, analyzer evidence, and a qualified dependency scope as described
in the ledger. The declared optional vLLM CPU pin remains blocked by
known advisories. Do not override the upstream constraints or treat its
functional inference evidence as a release qualification. The owner
decides when to tag, draft or publish a release, and upload packages.
[Release policy](STABLE_RELEASE_LEDGER.md) ·
[Checkpoint validation](REAL_CHECKPOINT_VALIDATION.md)
