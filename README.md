# Précis

[![CI](https://github.com/MatiiiBL/precis/actions/workflows/ci.yml/badge.svg)](https://github.com/MatiiiBL/precis/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![mypy strict](https://img.shields.io/badge/mypy-strict-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Précis is a pipeline built to read thousands of research papers with LLM
agents, 64 at a time by default (all at once in batch mode), and turn them
into structured summaries whose claims are checked against the paper, plus
a map of the field.

Each paper is read by an agent that moves through the paper's sections with
tools instead of receiving the whole text. A second agent checks the
summary's TL;DR and each key finding against the paper and has to quote its
evidence. Summaries with unsupported or contradicted claims are rewritten
and checked again. The corpus is then clustered into topics, and Précis
writes a report and a searchable static website.

All model traffic goes through one gateway that handles rate limits,
retries, caching, cost accounting and the Message Batches API. A run can
therefore be killed at any point and resumed without paying again for the
replies it already has.

**Status.** Every command is built and tested offline: the model stages
against a fake Anthropic API with deterministic stand-ins for the models,
fetching against a fake arXiv. No run
against the real Claude API is recorded in this repository, so summary
quality and real cost per paper are not measured yet (see
[Limitations](#limitations)).

```mermaid
flowchart LR
    A["arXiv API<br/>HTML / PDF"] --> F["fetch<br/>parse into sections"]
    subgraph P ["per paper, many in parallel"]
        F --> R["read<br/>agent with tools"]
        R --> V["verify<br/>claim by claim, with quotes"]
        V -->|"unsupported or<br/>contradicted"| X["revise<br/>then verify again"]
    end
    V --> T["topics<br/>TF-IDF + k-means, LLM labels"]
    X --> T
    T --> S["synthesis<br/>one agent per topic"]
    S --> W["report + static site"]
    G[("gateway<br/>admission control, retries,<br/>cache, cost, batches")] -.- P
    G -.- S
    D[("SQLite store<br/>every stage, call and reply")] -.- G
```

## Results

| What | Result |
|---|---|
| Corpus fetched | **2,918** arXiv cs.AR (computer architecture) papers from Jul 2025 to Oct 2026, at arXiv's polite pace of one request every 3 s |
| Papers parsed | **2,896 (99.2%)**: 91.5% from arXiv's HTML, 7.7% from the PDF; median 8,670 tokens, 29.3 M tokens in all ([details](docs/ingest.md#the-full-corpus)) |
| Whole pipeline on that corpus, offline stand-ins | 2,889 papers through read, verify and revise in 42 s (14,063 requests); topics in 5 s, report in 2 s, a 2,918-page site in 0.6 s. No log or results file of this run is in the repository |
| Throughput under API rate limits (simulated) | **166 papers/min** at a concurrency ceiling of 256 (123 at the default of 64): 2,000 synthetic papers in 12 simulated minutes, using 97% of the input-token limit with **zero** 429s ([benchmark](docs/evaluation.md#offline-benchmarks)) |
| Crash recovery (fake API) | Run killed with SIGKILL partway through, with 9% of requests failing on purpose: **500/500 papers finished, none lost, 0 requests paid twice** ([table](results/bench-faults.md)) |
| Reading with tools vs. the whole text (offline, 200 synthetic papers) | The scripted stand-in reader always reads the same three sections (53% of the body). Its token use grows 0.45 tokens per token of paper vs 1.0 for full text, and it was the cheapest of the three strategies: $7.45 vs $8.93 for full text and $10.71 for map-reduce ([measurements](docs/agents.md#7-measurements-offline)) |
| Batch mode (simulated) | Same work for 52% less ($7.70 vs $16.14 for those 200 papers at Claude Opus 5.5 prices). The fake lets requests in one batch read each other's cache entries, which the API does not promise |
| Code | 15k lines of Python and 8.8k lines of tests (486 tests); `mypy --strict`; CI on Python 3.12 and 3.13 |

The first two rows are real downloads from arXiv. The next five measure the
system's machinery: scheduling, admission control, retries, caching and
resumption. Deterministic stand-ins play the models (on the real corpus in
the third row, on synthetic papers after it), and the benchmarks run
against a fake API on simulated time, so they need no API key and spend
nothing: `precis bench throughput`, `precis bench faults` and
`scripts/measure_agents.py` reproduce them. The checked-in tables were
recorded at commits `5efadf3` (throughput) and `f5f048c` (faults) and have
not been re-recorded on `main` since. The faults run predates `871cc0e`,
which fixed a kill between two writes that made this benchmark pay for a
request twice in about one run in ten.

Summary quality depends on the model and is measured by the evaluation
commands, which are built and tested offline: recall of a paper's key
points without its abstract, claim faithfulness with a quote audit, and a
comparison of the three reading strategies
([how to run them against a model](docs/evaluation.md#measuring-a-real-model)).

## Quick start

Requires [uv](https://docs.astral.sh/uv/). No API key is needed for offline
mode.

```sh
git clone https://github.com/MatiiiBL/precis && cd precis
uv sync

# Download and parse 30 recent computer-architecture papers (about 2 minutes).
uv run precis fetch arxiv --category cs.AR --since 2026-10-01 --limit 30

# Read, verify and revise them with deterministic offline stand-ins for the models.
uv run precis run --offline

# Topics, a written report, and a static site.
uv run precis topics --offline
uv run precis report --offline        # reports/report.md
uv run precis site                    # build/site/index.html

uv run precis status                  # stages, runs, tokens and cost
```

Everything goes into one SQLite store, `data/precis.db`, with the raw HTML
and PDFs under `data/raw/` (both ignored by git).

With Anthropic credentials, drop `--offline`. This spends real money:

```sh
ant auth login                        # or: export ANTHROPIC_API_KEY=...
uv run precis run --max-cost 5        # stop once the store's total spend, all runs, reaches $5
uv run precis run --mode batch        # Message Batches API: half price, slower
uv run precis eval faithfulness       # verdict rates of the stored summaries (no requests)
```

Interrupt any command with Ctrl-C and run it again to resume. A real run
redoes the work of an offline run on the same store: offline results are
kept apart and never served as model output.

## How it works

**Ingest** ([docs/ingest.md](docs/ingest.md)). The arXiv search API pages
through a category and date range. For each paper Précis downloads arXiv's
HTML rendering, which has real section structure, and falls back to the PDF.
Both are parsed into a `Document`: sections and subsections, figure and
table captions, and their text, with the HTML's math kept as LaTeX. A
quality gate rejects garbled text, such as PDFs whose fonts decode to
nonsense, before any model sees it. Raw files are kept, so a parser change
re-parses the corpus without downloading the papers again: re-parsing all
2,918 papers took 3.5 minutes.

**Agents** ([docs/agents.md](docs/agents.md)).
- **Reader.** It sees the paper's outline and uses `read_section`,
  `search_paper` (BM25 over the paper's passages) and `read_captions`. It
  finishes by calling `submit_summary` with a strict JSON schema: TL;DR,
  problem, approach, findings with their numbers, contributions,
  limitations, methods and datasets.
- **Validation.** A submission whose numbers do not appear in the paper is
  rejected, and the agent is told why.
- **Critic.** It returns a verdict for the TL;DR and for each finding:
  supported, partial, unsupported or contradicted (or unchecked, for claims
  it has not reached when its turn or token budget runs low). Supported,
  partial and contradicted verdicts must carry a verbatim quote. Quotes are
  looked up in the paper, and a "supported" verdict whose quote is not
  there is downgraded.
- **Reviser.** It re-reads the sections behind the failed claims and
  rewrites them, and the new summary is verified again.
- **Untrusted text.** Paper text is fenced and treated as data, not
  instructions. Tests check that injected text reaches a model only inside
  the fence; whether a model resists it is not tested offline.
- **Other strategies.** Full text in one request, and map-reduce over
  chunks, exist for comparison.

**Gateway** ([docs/runtime.md](docs/runtime.md)). Every request goes
through one place:
- **Admission control.** An adaptive concurrency window works like TCP: it
  starts by doubling, backs off by halving on 429 or 529, then grows by one.
  Token buckets enforce requests, input tokens and output tokens per
  minute, at limits learned from the API's rate-limit headers.
- **Retries.** With jittered backoff, following `retry-after`.
- **Response cache.** Keyed by a hash of the request.
- **Cost accounting.** Cache writes and reads, the batch discount and the
  model a fallback was served by are all priced. The budget cap counts each
  request's reserved cost before it is sent, so 64 requests in flight
  cannot all slip under the cap at once.
- **Batch mode.** Requests go through the Message Batches API without the
  agents knowing. Open batches are stored, so a crashed run collects their
  results instead of buying them again.
- **Atomic writes.** A reply's call record and its cache entry are written
  in one SQLite transaction, which is what makes "never pay twice" hold
  under SIGKILL.

**Store and resumption.** One SQLite file in WAL mode holds the papers, the
documents, every stage's result, every model call and the response cache.
Each stage result is keyed by a hash of everything that determines it:
model, prompts, tool definitions, options and the stage's inputs. Re-running
skips what is done, and changing a prompt re-runs exactly the stages that
use it.

**Corpus** ([docs/evaluation.md](docs/evaluation.md)). Summaries are
clustered with TF-IDF, truncated SVD and k-means, with k chosen by
silhouette score, and an LLM names each topic. A synthesis agent writes one
section per topic, citing papers. Citations to papers outside the topic are
removed and counted. The site is static HTML with client-side search and
one page per paper, showing the summary, each claim's verdict and its
evidence.

## Design decisions

- **Navigate, don't stuff.** Sending the whole paper costs tokens in
  proportion to its length. A reader that chooses what to open costs a
  fixed overhead plus what it reads, and about half of that is prompt-cache
  reads at a twentieth of the input price on Claude Opus 5.5. On synthetic
  papers over 12,000 tokens, the scripted offline reader used a quarter
  fewer tokens than full text (median 12,470 vs 16,535); a real model's
  reading depth is not measured yet.
- **Verify with quotes, and check the quotes.** Without evidence, a verdict
  is just another generation. Requiring a verbatim quote, and checking it
  against the paper, makes "supported" falsifiable and the false-quote rate
  measurable.
- **One gateway, and agents that don't know about rate limits.** Retries,
  backoff and batching live in one place that can be tested against a fake
  API with injected faults. The agents just call `create`.
- **Simulated time for benchmarks.** A virtual clock advances only when
  every task is waiting. A 2,000-paper run under simulated latency and rate
  limits (modelled on the API's) then takes 30 s of wall time and gives the
  same result for the same seeds on any machine.
- **Spend is a resource like any other.** The budget is a cap on everything
  recorded in the store, so an interrupted run resumed with a higher cap
  still stops at the cap, not at the sum of both caps.

## Testing

`make check` runs ruff, `mypy --strict` and pytest. Tests never touch the
network or the API.
- `FakeAnthropic` implements the SDK surface the gateway uses: streaming,
  batches, server-side rate limits, faults and prompt-cache usage. It
  returns real SDK message objects.
- Deterministic offline stand-ins play every model role, so every CLI
  command is tested end to end.
- Property tests (Hypothesis) cover sectioning, passage search and the
  rate limiter.
- Durability tests cut a run off between writes that must stay together,
  and the faults benchmark kills a running pipeline with SIGKILL.
- `pytest -m network` runs an optional smoke test against arXiv.

## Repository layout

```
src/precis/
  sources/   arXiv search, polite HTTP, HTML/PDF download, the fetch runner
  text/      HTML and PDF parsing, sectioning, quality gate, BM25
  agents/    reader, critic, reviser, tool loop, prompts, strategies
  pipeline/  stage scheduler, config hashes, live progress
  llm/       gateway, admission control, batches, pricing, fake API, clocks
  corpus/    topics, synthesis, report, static site
  eval/      evaluations, judge, benchmarks, virtual clock
  store.py   SQLite store        models.py  every record that crosses a package
  cli/       the precis command  offline.py the offline client
docs/        design, one document per package
results/     benchmark tables (Markdown and JSON)
scripts/     measure_agents.py, which reproduces docs/agents.md section 7
```

Start with [docs/design.md](docs/design.md), which defines the contracts
between packages. Each package has its own document with measurements:
[ingest](docs/ingest.md), [agents](docs/agents.md),
[runtime](docs/runtime.md) and
[corpus and evaluation](docs/evaluation.md).

## Limitations

- **No real-model results.** Summary quality, real cost per paper and the
  gateway's behaviour against the live API are unmeasured: the gateway is
  only tested against `FakeAnthropic`. The evaluation commands are ready for a
  paid run, and a run can be capped with `--max-cost`.
- **Offline numbers measure machinery, not judgement.** How much a real
  model chooses to read, and how often it gets rejected or revised, will
  differ.
- **Some PDFs lose structure.** About 8% of papers have no usable HTML.
  Their PDFs are parsed with a heuristic outline finder. Scanned or badly
  encoded PDFs fail the quality gate, by design.
- **Quote checks have gaps.** A quote is accepted if it appears anywhere in
  the paper, not necessarily in the cited section. The number check cannot
  see numbers written as words.
- **The budget cap can be overshot.** Each request is checked against the
  cap with a reservation, so replies longer than reserved can push past it;
  the worst case is about $20 on Claude Opus 5.5 with 64 requests in flight,
  twice that if turns are retried with a larger `max_tokens`
  ([details](docs/runtime.md#refusals-fallbacks-and-the-budget)). That
  bound is for online runs. Batch mode admits every paper and its requests
  bypass the concurrency window, so the bound grows with the number of
  papers, at half the price per token.
- **"Never pay twice" has a known gap.** If polling or reading an open
  batch fails with an HTTP error other than a 429 or 5xx (a 403 or 408,
  say), its requests are sent again, which can pay for them twice if the
  batch was still running or had finished.
- **One machine.** It runs on one machine, one event loop and one SQLite
  file. The largest corpus run so far is the 2,918 papers above, offline;
  the API's rate limit should be the bottleneck well before the machine,
  but bigger runs are untested. It is not a distributed system.

## License

MIT
