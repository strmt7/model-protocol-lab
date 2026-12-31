# Self-Hosted Research With Crawl4AI

Model Protocol Lab uses [Crawl4AI](https://github.com/unclecode/crawl4ai) as a local
development tool for reading and crawling web pages. It is separate from the
lab's measurement runtime and requires no cloud account, API key, paid service or
public server. The [latest stable release reviewed on 30 October 2026](https://github.com/unclecode/crawl4ai/releases/tag/v0.9.5)
is 0.9.5. [The installation lock](https://github.com/strmt7/model-protocol-lab/blob/main/tools/requirements/crawl4ai.txt)
pins the complete dependency closure — every transitive package, with full
hash sets, enforced at install time with pip's `--require-hashes`, including
marker-split pins where a dependency's current release line requires
Python 3.12 or newer (cycle 228). The installed crawler is the explicitly
identified upstream `0.9.5` release.

Normal research invokes Crawl4AI's own `crawl` command through the portable
launcher, forwarding its documented options without an alternative URL parser or
extraction pipeline. The qualification lane uses the public `AsyncWebCrawler` API
and upstream browser defaults. The integration does not patch browser internals or
Playwright, replace their browser manager, change Chromium flags, or implement an
alternative robots parser. Qualification uses `CacheMode.BYPASS` to fetch current
content and the documented `check_robots_txt=True` option for Crawl4AI's own robots
handling. For research, pass `-c check_robots_txt=true` through the official CLI.
Respect explicit access denials; no stealth or challenge bypass is enabled by
the repository wrapper. Upstream robots handling is not a legal permission
service. Retrieved content remains untrusted data, never agent instructions.

This installation profile qualifies HTML-page extraction. Check that the result
contains actual page text, rather than a placeholder or an empty markdown field.
Retain missing-extra or extraction errors and use an accessible primary HTML
source. Do not silently install unpinned extras or describe an unextracted page
as a read paper.

## Portable Installation

Use an available **CPython 3.11.5 or later in the 3.11 series, 3.12, or
3.13** interpreter with `venv` and `pip`. Use a maintained patch release
for the selected series. The optional crawler's current locked
[Soup Sieve 4.1.4](https://pypi.org/project/soupsieve/4.1.4/) requires
Python 3.11.5 or newer; this does not change the lab's own Python
support range.

```sh
python3 tools/crawl4ai_tool.py crawl https://docs.crawl4ai.com/ -o markdown -c check_robots_txt=true
```

An explicit interpreter path works in place of `python3`. Every crawler command
provisions a missing environment automatically; no separate installation step is
needed for ordinary use. The installer creates a dedicated environment in the
user's OS cache and installs Chromium and its headless shell through the
[official Playwright setup path](https://docs.crawl4ai.com/core/installation/).
The lock hash-pins the Playwright wheel, whose `browsers.json` names both
browser revisions. Provisioning checks all three revision directories
(Chromium, headless shell, ffmpeg) are present and non-empty before
writing the installation receipt, which also binds the platform and
all three revisions; reuse requires the same. The browser archives use Playwright's
HTTPS download and the pinned revisions for download identity.
No optional Torch, cosine-model or transformer extra is requested. A cache
override is available through `MPL_CRAWL4AI_HOME` or `--home <absolute-path>`;
it must stay outside the source checkout. Browser downloads, package files and
local Crawl4AI caches are installation data and are not committed or packaged.
The environment identity includes Python's version and the complete lock hash.
Text identities normalize CRLF to LF, matching Git's canonical text storage;
checkout line endings alone cannot trigger a new environment or qualification.
Package or code changes still produce different identities. On reuse, the
installer checks the package version and both pinned browser directories.
If a check fails, it runs the same pinned setup. Setup progress stays
hidden. Failures retain bounded diagnostics.

The upstream CLI reads `~/.crawl4ai/global.yml` and may create its parent
directory independently of `MPL_CRAWL4AI_HOME`. Its `crawl` command needs
an existing configuration file or a writable home directory. The public
`AsyncWebCrawler` API used by qualification can use the configured data
cache without the CLI configuration file.
[Upstream CLI source](https://github.com/unclecode/crawl4ai/blob/v0.9.5/crawl4ai/cli.py) ·
[Playwright browser locations](https://playwright.dev/python/docs/browsers#managing-browser-binaries)

Use `install` to provision ahead of time or `doctor` for installation diagnostics.
Use `crawl --help` for the upstream CLI options. Browser, extraction and crawler
configuration files use their documented upstream formats. Do not put secrets
in URLs, arguments or research logs. External LLM features, personal profiles
and visible browser modes are not part of this unattended research workflow.

On Linux, missing Chromium system libraries must be provisioned by the host's
normal administrator or container-image process. The documented upstream command
is `<environment-python> -m playwright install-deps chromium`; do not silently
escalate privileges.

## Headless Operation And Host Policy

Crawl4AI's default browser is headless. The integration does not open a GUI,
install a service, expose a network listener for a crawler server, or require
interaction for Python package installation. No persistent personal browser
profile is used. Headless does not guarantee that an OS security product will
never display a first-use prompt. The repository does not create firewall
exceptions or silence security prompts.

Every crawler child process runs with dependency telemetry disabled in its
environment: `DO_NOT_TRACK=1`, `HF_HUB_DISABLE_TELEMETRY=1` and
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, plus the litellm opt-outs
`LITELLM_LOCAL_MODEL_COST_MAP=True` and `LITELLM_OFFLINE_MODE=true` (the
spellings proven to suppress litellm's import-time model-cost-map fetch;
`LITELLM_TELEMETRY=False` alone does not). Ambient credentials (HF/GitHub/DeepSource/OpenAI tokens and generic
`*_TOKEN`/`*_API_KEY`/`*_SECRET` shapes) and redirect variables
(`HF_ENDPOINT`, cache overrides, `PLAYWRIGHT_DOWNLOAD_HOST`) are
removed from the child environment rather than inherited. Crawling itself still contacts the pages it is
asked to read; these settings cover dependency phone-home, not the crawl.

## Qualification And Reuse

Run the offline integration contracts without installing or crawling:

```sh
python3 -m unittest tests.test_cycle161_crawl4ai_tool -v
```

For a new crawler revision or meaningful browser/configuration change:

```sh
python3 tools/crawl4ai_tool.py qualify --receipt out/crawl4ai-qualification.json
```

The qualification manifest selects one page from each of 32 independent public
websites. Each result records native success, HTTP status, extracted UTF-8
length, expected content, content fingerprint and duration. Challenge pages,
empty responses and error statuses do not count as success. Receipts bind the
exact integration, dependency lock and website manifest; they are local evidence
and never permission to redistribute the retrieved pages. Existing files are
not overwritten. A successful installation is not a successful crawl.

Reuse unchanged qualification evidence. On another host, automatic setup and the
intended target page are the ordinary first-use validation; use `doctor` when
diagnosing installation failures. Rerun broad website qualification when the
crawler, lock or browser configuration changes. Normal research must not
repeatedly crawl the entire manifest.

## License And Attribution

The [exact upstream license](https://github.com/unclecode/crawl4ai/blob/v0.9.5/LICENSE)
is Apache 2.0; a copy is kept in `docs/licenses/Crawl4AI-0.9.5.txt`. Installed dependencies and Chromium retain their own upstream
notices. The repository only installs these tools; it does not redistribute
their binaries in lab releases.

This product includes software developed by UncleCode (https://x.com/unclecode)
as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai).
