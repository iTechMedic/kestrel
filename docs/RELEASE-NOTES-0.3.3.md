# Kestrel 0.3.3 — release notes (2026-12-23)

Kestrel 0.3.3 is a reliability and installer-correction release. It sits on the same Project Maya
**v1.2.19 engine base** as 0.3.0/0.3.1/0.3.2; nothing was mass-merged from upstream. **DeepSeek-V4.1-
Flash-1214 Maya-XS stays the default, the recommended install and the model the release gate is
measured against.** NemoChonk Maya-L stays optional and experimental. Several of the reliability
fixes below were adapted from upstream Project Maya pull requests that were still open when this
release was prepared; each was hand-applied and regression-tested here, and Kestrel carries the only
tested copies until upstream merges them. Credit to the upstream authors for the underlying work.

## Installer and user experience

- **Your NemoChonk engine directory survives the setup.** Installing `maya-nemochonk` outside the
  stock build folder (a custom engine directory, `--engine-dir`) used to lose both the configured
  executable and the vision projector's `--mmproj` entry: the setup reset the path mid-run, then
  probed a file that was never there, and an unreadable probe was silently read as "this engine has
  no vision". The chosen engine and its ROCm runtime now resolve once and stick; the probe runs
  with that engine's own library folders in front of `LD_LIBRARY_PATH`; a probe that cannot be read
  is an error you can act on, not a text-only config. Stock `build-hip` behaviour is unchanged.
- **`--setup --model nemochonk-maya-l` reaches the NemoChonk setup.** From the command line it
  previously fell into the GLM writer and failed naming a NemoChonk quant as a GLM one; only the
  interactive picker worked.
- **The NemoChonk setup finishes.** A family with no published refusal direction died at its last
  step with a `KeyError` after writing everything else; it now records `ablate none` and completes.
- **The installer header names the DeepSeek version it is setting up.** A 1214 setup ran under a
  header that read "…-1017" from start to end. The header now names the family until the quant is
  chosen and the chosen version from then on, and a start from an existing config names the version
  that config's files are of. (This correction was described in the 0.3.2 notes but landed after
  that tag; it ships for the first time in 0.3.3.)
- **The loading window moves for every engine family.** Engines that report no loading percentage
  (NemoChonk, MiniMax, Inkling, Ling, Qwen4 MoE) used to sit at a static 0 %. They now show the
  stage the engine's own log confirms, the elapsed time and a spinner. DeepSeek's helper-pool lines
  ("CUDA1 holds N experts…") now name stages too, so its box progresses honestly where its share is
  not measured. Where an engine does report measured progress (DeepSeek's warming path, GLM), the
  exact percentage renders exactly as before — no engine is given a fabricated number, and not
  every engine reports one.
- **The loading window watches the cards fill.** While a model loads, every GPU that answers gets
  its own row: its name, a live bar and "X of Y GB in use". The readings come from the machine
  itself — the same AMD sysfs, NVML and Intel collectors the dashboard's Monitor uses, read in the
  setup process — not from the server, which binds its port only once the engine is ready, so the
  bars move through the whole load. Discrete and integrated cards both show; a card that stops
  answering is dropped rather than left on screen with a stale reading. On a single-card PC the
  memory row was missing entirely; it is there now.
- **Friendlier wording in the loading box:** the box names the model it is loading ("Loading
  model…" until a name is known) instead of internal phrases, and the one-line "percentage
  unavailable" note is gone — where there is no percentage, the stage, the spinner and the elapsed
  time say it.

## Reliability

- **DeepSeek: an oversized request is refused before it can do anything.** A prompt that did not fit
  the configured context was checked *after* the engine had already looked up, taken or cleared
  conversation state — so a rejection could leave the held conversation gone — and its error line
  carried no `DONE` terminator, leaving strict protocol waiters hanging. A huge `max_new` could also
  wrap the size comparison and slip past the check entirely. The refusal now happens before any
  state is touched, terminates the request the way the engine's other error paths do, and compares
  sizes without overflow. A refused request leaves the conversation intact, and the next valid
  request is answered by the same engine process without a restart. Verified live on the production
  pack at a reduced context, with a new engine-contract regression test (opt-in; it skips where no
  engine is available).
- **Tool-call recovery through the Anthropic shape.** An Anthropic-format client (Claude Code and
  friends) delivers tool results inside user messages; every across-turn reader only understood
  OpenAI-style `tool` messages, so through that shape the loop guard saw no tool rounds at all —
  repeated calls were counted from zero on every request, and long conversations looked short enough
  to collapse. The guard now reads both shapes, and Kestrel's error-flag and unavailable-tool
  handling behaves the same whichever transport carried the results. Malformed history (a
  non-string reasoning field, a broken `tool_calls` entry) can no longer crash a request.
- **Malformed message content is taken as a message, not a crash.** Content shaped as a list of
  strings, a number, an object, a null, a text part with a non-string body, a `thinking` block with
  a non-string body, or a `tool_result` with junk inside reached the reference encoder's internals
  and the request died as a generic 400. These are normalized now — on every converter branch —
  while a well-formed message still comes back exactly as it went in, and genuinely invalid input is
  still refused. An all-junk user or assistant turn keeps its turn, empty.
- **Attachments can no longer hold the request worker.** Small crafted PDF, Office and RTF files
  could occupy a worker for minutes or crash it: quadratic and repeated scans, an unbounded LZW
  buffer, unbounded form-XObject fan-out, a zero-width codespace loop, per-letter column allocation,
  a backwards-stepping RTF cursor, and a million-deep brace stack. The parsers are one-pass with
  per-call deadlines, bounded tables and budgets, and caps on what a stream may claim about itself
  (a row, a run-length expansion, a whole stream). A hostile file now answers as a plain error
  message; ordinary supported attachments are parsed as before, and the existing size restrictions
  are unchanged.
- **A hand-edited `token-savings.json` cannot crash the ledger.** A model entry that is not an
  object, a band counter that is a string or negative, a price row of the wrong shape, a word where
  a date belongs, or a file cut short by a crash used to raise at startup or take the "Saved" panel
  down with it. The ledger cleans what it cannot read at load, keeps every well-formed field it can
  read, and writes a healthy file back as it was.

## Compatibility and validation status

- **DeepSeek-V4.1-Flash-1214 Maya-XS remains the recommended configuration**, the default install
  and the gate-measured route, with the same behaviour pins as 0.3.1/0.3.2.
- **NemoChonk Maya-L remains optional and experimental.** Its per-request controls are now pinned by
  tests: `reasoning_effort` (low/high/max) and Anthropic `thinking` directives are honoured per
  request; the token thinking budget is a run-config setting, not a per-request field, and a request
  field claiming to be one is ignored — deliberately, until there is an engine-side decision and
  measurement behind it.
- **ROCm:** the DeepSeek route develops and tests on native **ROCm 10.2** through an isolated,
  user-owned TheRock 10.2.0 user-space tree selected per model config — that validation is specific
  to this tested installation, not a claim about AMD's packaged 10.2 or other distributions.
  **ROCm 10.1 remains supported, validated and the tested fallback**; both lines were run on the
  reference rig. A model picks its ROCm through its own `lib_dirs`, so engines on one PC can run
  different ROCm installs at the same time. Other native 10.2 distributions and other GPU
  combinations remain unverified.
- **Context limits are unchanged from 0.3.2:** integrated validation was at the 32K default; 256K
  was tested only as an isolated configuration test and stays the offered maximum, experimental;
  512K and 1M are not offered. The NemoChonk hardware matrix and its AMD-only availability are as
  the 0.3.2 notes and [docs/KESTREL_NEMOCHONK.md](KESTREL_NEMOCHONK.md) describe them.
- **1214 EXL3 remains deferred** — offered nowhere; existing local rows keep working.

## Credits

The over-context termination, malformed-content, attachment-bounds, loop-guard and savings-state
fixes adapt upstream work (Project Maya pull requests #2088, #2087, #2110, #2112 and #2114, open
upstream when this release was prepared) to Kestrel's engines and wording, each verified by patch
equivalence and by tests against the unfixed code. The loading-window and installer corrections,
the Anthropic-shape loop-guard extension beyond the upstream patch, and the engine-contract
regression test are Kestrel's own.
