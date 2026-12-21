# Kestrel 0.3.1 — release notes (2026-12-21)

Kestrel 0.3.1 is a maintenance release on the same Project Maya **v1.2.19 engine base** as 0.3.0,
with a small, explicitly listed set of upstream fixes now taken from the v1.2.20–v1.2.35 line. The
DeepSeek-V4.1-Flash-1214 Maya-XS route, the Quality profiles, the installer, model management and
the reasoning-budget behaviour of 0.3.0 are unchanged except where listed.

## What ships

- **DeepSeek answers keep their room**: a request whose `max_tokens` is at or below
  the thinking budget used to let the reasoning consume the whole capped output and end with no
  answer (observed with coding clients asking 32768/32768). The answer now keeps a reserve (a
  quarter of the cap, 512..8192 tokens) and the forced close comes off what is left. Verified on
  hardware: the 32768/32768 shape hands the engine hard 25087 / soft 24575 and the answer arrives.
- **Literal image placeholders stay ordinary text** (upstream #1770): a DeepSeek
  message that quotes the placeholder token in a text field is no longer treated as a picture.
- **ROCm 10.2 kernel libraries are found**: setup discovers hipBLASLt/rocBLAS Tensile
  libraries in ROCm 10.2's nested (`core-*/lib/...`) and multiarch folder layouts; ROCm 10.1
  discovery is untouched and an explicit `*_TENSILE_LIBPATH` still wins.
- **Startup self-check policy** (upstream #1803): a failing fast-path check may fall
  back to the exact kernels only where falling back is safe; a check failure under an explicitly
  set pin still aborts startup — a genuine correctness failure is never suppressed. Behaviour on
  every validated Kestrel path is unchanged.
- **Mixed-GPU splits stay on loopback** (upstream #1968): the two-GPU launcher's part
  listener bound every network interface; it now binds `127.0.0.1`. A deliberate cross-machine
  part can still set `MAYA_POOL_BIND`/`MAYA_POOL_PEER` (see `docs/SETTINGS.md`); manual launches
  without them are unchanged.
- **Stricter engine argument checking** (upstream #1954): `--max-context`,
  `--reserve-mib`, `--tp`, `--experts`, `--cpu-threads`, `--prefill-chunk`, `--vram-experts` and
  `--dspark-conf` now stop with a clear message on malformed or out-of-range values instead of
  silently reading 0.
- **Ablation no longer disables fusions it is not using** (upstream #1973): a loaded
  but inactive ablation row no longer switches off the all-reduce/late-post fusions for everyone
  else's rows.
- **GLM tool calls with a missing `</arg_value>`** (upstream #1959): a value the model
  ends with the next `<arg_key>` instead of its end tag is cut there; the remaining pairs and all
  valid calls parse as before.
- **Indexer scratch sized per GPU** (upstream #1970): the DeepSeek engine's decode
  indexer scratch is allocated to the indexer layers each GPU actually runs instead of
  full-context on every GPU. On the validated R9700 + 8060S layout the helper GPU runs no indexer
  layers and skips the scratch entirely — by allocation arithmetic about 2 MiB less at a 32768
  context and about 17 MiB less at 262144 (an arithmetic estimate, not a measured benchmark).

## ROCm status, stated plainly

- **ROCm 10.1 is the native-validated target**: the 0.3.1 candidate was built and re-ran the 0.3.0
  functional gauntlet on native ROCm 10.1 (HIP 7.16) on the Radeon AI PRO R9700 (gfx1201) + Radeon
  8060S (gfx1151) layout.
- **ROCm 10.2 was container-validated at tagging**: the same candidate builds and passes the same
  smoke inside the validated ROCm 10.2 dev container (HIP 7.17, nested library layout). Bare-metal
  native ROCm 10.2 was **unverified when this release was tagged** — what has been validated since is
  in the addendum at the end of these notes, including what is still not claimed.
- **256K context (experimental)**: the long-context measurement was taken in the **ROCm 10.2
  container** with the context configured to 262144 tokens — a 36 932-token prompt read at ~1260
  tok/s prefill, short decode, clean shutdown, zero GPU errors. That run loaded a 262144-token
  context but did not ingest a full 256K prompt, so it shows the context loads and answers rather
  than a full-length 256K ingest. 262144 stays **experimental** with the 0.3.0 caveats; 32768 remains
  the setup default and 65536 the measured opt-in.

## Unchanged

1214 **EXL3 remains deferred** (offered nowhere; existing local rows keep working). No new models,
quantizations or scheduler changes. Long-context guidance and the reserve warnings are as in 0.3.0.

## Addendum (2026-12-21, after tagging) — native ROCm 10.2 validated

The ROCm status above is what had been verified when 0.3.1 was tagged, and is kept as written. Since
then, 0.3.1 was installed in production on the reference rig and moved from ROCm 10.1 to **native
ROCm 10.2**, validated on the Radeon AI PRO R9700 (`gfx1201`) + Radeon 8060S (`gfx1151`) layout with
DeepSeek-V4.1-Flash-1214 Maya-XS at a 262 144-token context and DSpark drafting on:
[compatibility record](hardware-validation/PHASE12_ROCM_102_PRODUCTION.md).

- **ROCm 10.1 stays supported and validated** and is the tested fallback; the ROCm 10.2 **container**
  path stays validated. Native ROCm 10.2 is now Kestrel's primary DeepSeek development and testing
  target.
- The native 10.2 validated here is an **isolated, user-owned TheRock 10.2.0 user-space tree**
  selected per model config. It is not AMD's packaged install: no package, driver, kernel, firmware or
  system ROCm installation was changed, and most engines on the rig still run on ROCm 10.1. **Other
  native ROCm 10.2 distributions and other GPU combinations remain unverified.**
- Matched short runs on one model, config and prompt set — **individual smoke measurements, one
  prefill and one decode per arm, not a benchmark and not a claimed performance gain** (the run-to-run
  spread of the same build is larger than the differences below; the reading is "no regression"):

| Configuration | Prefill-1k (tok/s) | Decode-256 (tok/s) |
| --- | ---: | ---: |
| Kestrel 0.3.0 / ROCm 10.1 | 89.3 | 49.6 |
| Kestrel 0.3.1 / ROCm 10.1 | 88.4 | 50.6 |
| Kestrel 0.3.1 / ROCm 10.2 | 89.9 | 53.7 |

- **256K context stays experimental**, with the same caveat as above: the long-context runs show the
  configured context loading and answering, not a full 256K ingest.
