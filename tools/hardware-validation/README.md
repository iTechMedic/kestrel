# Hardware-validation harness (Strix Halo 8060S + R9700, OCuLink)

Scripts used for the physical validation in `docs/hardware-validation/`. They drive a running engine
over HTTP and read GPU memory through sysfs; they do not modify the engine, the model packs or the
host configuration.

Copy them to the host first:

```sh
scp tools/hardware-validation/* halo-host:/tmp/khv/
```

Each script expects a scratch layout under `~/khval/`: extracted trees (`A` = baseline source,
`B` = patched source, `hip-A`/`hip-B` and `r101-A`/`r101-B` = build directories), configs in
`~/khval/cfg/`, the DFlash drafter in `~/khval/DFlash/`, outputs wherever the script says. Pass
prompts come from the tree's own corpus, so `--tree` must point at a **source** tree
(`python -m serve.server` runs from there) while the config's `exe` points at the built binary.

| File | Purpose |
| --- | --- |
| `khv.py` | driver: `cfg` (write a config), `run` (requests + hashes + sysfs memory sampler), `cycles` (start → answer → stop, repeated), `bench` (ready time, prefill tok/s from a `max_tokens=1` probe, TTFT and decode rate per prompt size), `power` (hwmon power/clock/temperature through one long generation), `sigint` (interrupt mid-generation). Every subcommand stops the engine's whole process group and escalates to `SIGKILL`, because an engine outlives a wrapper that only signals the wrapper |
| `khv-parity.py` | compares `run-*.json` answer hashes across arms; prints per-request agreement and the error count |
| `khv-probe.sh` | clean equivalence batch: peer off / peer on / repeated, no interposer, forced-answer prompts |
| `khv-df2.sh` | the peer-hop suite: batched vs pipelined window, staged vs peer, repeat for determinism, plus the baseline control, slot-reuse stress and teardown cycles — needs the DFlash drafter |
| `khv-bench-quiet.sh` | quiet-box A/B benchmark (arms `A`, `B`, `Bd`, `Bd_p2p`); waits for an idle box by counting GPU holders only; measures prefill with a `max_tokens=1` probe, `PC=0` also turns the engine's prompt cache off | (arms `A`, `B`, `Bd`, `Bd_p2p`); waits for an idle box before starting; `PC=0` for a prompt-throughput sweep with the engine's prompt cache off |
| `khv-golden.sh` | the repository's own saved-answer test (`tools/maya_golden.py --capture` on the baseline, `--check` on the patched tree, with the baseline's docs so the 2K/8K prompts hash the same) |
| `khv-peerprobe.cu` | standalone interconnect probe: peer access both ways, 512 MiB peer / staged copies, local copies, byte-exactness by host-summed checksum. Build: `/opt/rocm-10.1/bin/hipcc -O2 -o khv-peerprobe khv-peerprobe.cu` |

Five things this harness exists because of, all learned the hard way on the machine:

* **An `LD_PRELOAD` interposer is not free.** The peer-call counter (`p2p-shim.so`) intercepts every HIP
  call and slows decode about fourfold (8 tok/s with it, 32 tok/s without). Arms that load it may prove
  *that* a path ran, never *how fast* it ran — and one build of it perturbed answers too.
* **The engine caches a prompt's KV**, so repeating one text measures a cache hit, not prompt
  throughput (0.2 s for 8 192 tokens). `PC=0` adds `--prompt-cache 0` for a prompt sweep; decode rates
  are unaffected either way.
* **An engine outlives its wrapper if you only stop the wrapper.** The wrapper can exit while the engine
  still holds ~30 GB of VRAM and its port, and the next arm then fails as "never became ready".
  `khv.py stop` now waits for the whole process group and escalates to `SIGKILL`; the benchmark script
  also refuses to start until the box is genuinely idle.
* `MAYA_GLM_P2P` is inert unless the split verifies in the pipelined window (DFlash drafter and
  `MAYA_GLM_WIN_PIPE=1`), so a parity run without a drafter proves nothing about the peer path — and
  peer counters alone can "pass" while the flag does nothing. Judge answer coherence instead.
* Checksum the probe payload on the **host**. A checksum reduced inside a device kernel gave a
  mismatch that did not exist; summing the copied bytes on the CPU reproduced correctly and matched
  across every transport.

Results and verdicts are in `docs/hardware-validation/FINAL_HARDWARE_VALIDATION.md`.
