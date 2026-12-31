---
name: cocoindex-code-search
description: Route broad conceptual code searches through the pinned local index, then verify exact source.
origin: adapted from strmt7/FlitzZip .agents/skills/cocoindex-code-search/SKILL.md (itself adapted from strmt7/VulnerabilityScreener)
---

# CocoIndex Code Search

This workflow is mandatory for broad or fuzzy repository code navigation, before
opening many files. Keep direct `rg` first for exact symbols, strings,
counts and small known scopes. CocoIndex is a development aid and never
part of the lab's measurement runtime or training data.

1. Use the `AGENTS.md` reading map to identify the likely domain. If the local
   index is missing, run `<python> tools/cocoindex_agent_search.py install`,
   then `<python> tools/cocoindex_agent_search.py index`.
   The first index may download a local embedding
   model and take several minutes. Installation and index data stay in a
   computed user cache, outside the live checkout; `AGENT_CODE_HOME` may
   override it with an absolute path. The complete lock hash, interpreter ABI and
   native platform select the environment and index state. A lock or ABI
   change requires a fresh verified install and index; old state is retained. On the first index for a checkout,
   the wrapper writes both settings files from its pinned in-repo
   constants; if an existing settings file differs from those constants,
   indexing refuses with a "settings changed" error — inspect the file
   under the `AGENT_CODE_HOME` cache (`config/<digest>/global_settings.yml`,
   `mirrors/<digest>/.cocoindex_code/settings.yml`) rather than editing
   it to match blindly.
2. Run `<python> tools/cocoindex_agent_search.py search --limit 5
   "conceptual question"`. Search rejects source changes until `index`
   refreshes the code-only mirror. Successful searches record a local,
   per-checkout receipt with the source/config digests, runtime identity and query hash; an
   installation or index marker alone does not prove search use. This receipt
   is development evidence, not a proof of complete source review. The wrapper disables dependency telemetry in every child
   environment (CocoIndex usage tracking, litellm's model-cost-map fetch via
   `LITELLM_LOCAL_MODEL_COST_MAP=True`/`LITELLM_OFFLINE_MODE=true`, and the
   Hugging Face agent-registry fetch via `HF_HUB_DISABLE_TELEMETRY=1`), drops
   ambient credentials and endpoint/cache redirect variables instead of
   inheriting them, binds any reused daemon to an environment
   fingerprint, and uses CPU embeddings. Until a complete
   embedding-model snapshot (all 11 files, resolved via `refs/main`) is
   cached, every cold daemon load (the daemon idle-times-out after
   1 minute, so most invocations are cold) contacts huggingface.co
   with HEAD freshness checks per model file, and the first index
   also downloads the model; no token or telemetry payload is sent.
   Once the snapshot is cached, the wrapper forces `HF_HUB_OFFLINE=1`
   in every child, so steady-state index/search make no network
   calls. Deleting the cached snapshot re-enables the download path.
3. Confirm each relevant candidate with `rg -n` and an exact source
   read. The first-five ranking is a hint, not evidence of completeness
   or correctness. If semantic results miss the target, use bounded
   `rg -l` and refine once. Never change code based on a semantic hit
   alone.
4. Exact `--path` file filters work. CocoIndex Code 0.2.42 returned
   empty results for wildcard filters on the reference host;
   this wrapper rejects them. Use unscoped semantic routing followed by
   `rg` for path narrowing.
5. If installation, indexing or search fails, retain and disclose the exact
   error, then restore the tool before continuing broad conceptual navigation.
   Do not substitute `rg` for the required semantic search. Continue independent
   work and exact reads of already known files or symbols while restoring it.

Use `tools/agent_context.py startup` at a new context boundary to load both
mandatory skills. The bounded document reader supplements code navigation;
it does not replace semantic routing or the authoritative source reads.

Do not register over an existing `cocoindex-code` MCP server bound to
another repository. This repository's CLI workflow is independent of
that host configuration and transfers through tracked files.
