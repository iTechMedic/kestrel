"""The dashboard on Maya's screen once it runs (setup_tui.py): the web Monitor's numbers (serve/web/app.js, render) from
the server's GET /metrics, read once a second - the throughput, where the experts live, the GPUs, the hardware and the
recent requests - in binsider's boxes and the dashboard's colours (setup_look.py).  While the model loads, a box of its
own instead: how far the start is (the engine log's warm-up of each GPU's experts), which GPU, how long."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from datetime import datetime

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Center, Horizontal, VerticalScroll
from textual.widgets import Static

from setup_bridge import SPIN, LoadGpus, LoadWatch
from setup_look import (ACCENT, ACCENT2, ACCENT_TEXT, DANGER, FAINT, INFO_TEXT, INK, INK_SOFT, MUTED, OK, QUADRANTS,
                        WARN, Card, bar, clock, gradient, mix, title)

# font8x8's digits (public domain, as the logo's letters), for the throughput in big
DIGITS = {"0": (0x3E, 0x63, 0x73, 0x7B, 0x6F, 0x67, 0x3E, 0x00), "1": (0x0C, 0x0E, 0x0C, 0x0C, 0x0C, 0x0C, 0x3F, 0x00),
          "2": (0x1E, 0x33, 0x30, 0x1C, 0x06, 0x33, 0x3F, 0x00), "3": (0x1E, 0x33, 0x30, 0x1C, 0x30, 0x33, 0x1E, 0x00),
          "4": (0x38, 0x3C, 0x36, 0x33, 0x7F, 0x30, 0x78, 0x00), "5": (0x3F, 0x03, 0x1F, 0x30, 0x30, 0x33, 0x1E, 0x00),
          "6": (0x1C, 0x06, 0x03, 0x1F, 0x33, 0x33, 0x1E, 0x00), "7": (0x3F, 0x33, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x00),
          "8": (0x1E, 0x33, 0x33, 0x1E, 0x33, 0x33, 0x1E, 0x00), "9": (0x1E, 0x33, 0x33, 0x3E, 0x30, 0x18, 0x0E, 0x00),
          ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00), "-": (0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x00),
          "%": (0x00, 0x63, 0x33, 0x18, 0x0C, 0x66, 0x63, 0x00)}
BLOCKS = "▁▂▃▄▅▆▇█"
TIERS = (("ram_fetch", "From RAM", INFO_TEXT, "/tok"), ("disk", "From SSD", WARN, "/tok"),
         ("promo", "Promoted", ACCENT, "/tok"))   # per token
# DeepSeek's (maya-ds4): experts the CPU lane computed, MB the storage read (Linux), the cache's moves, the n-gram
# memory's (Engram) read time - each a token
TIERS_DS4 = (("cpu", "On the CPU", INFO_TEXT, "/tok"), ("disk_mb", "Disk reads", WARN, " MB/tok"),
             ("promo", "Promoted", ACCENT, "/tok"), ("engram_ms", "N-gram memory", ACCENT, " ms/tok"))
# MiniMax's (maya-mm3): GLM's keys, but the experts VRAM does not hold are computed on the CPU from pinned RAM
TIERS_MM3 = (("ram_fetch", "On the CPU", INFO_TEXT, "/tok"), ("disk", "From SSD", WARN, "/tok"),
             ("promo", "Promoted", ACCENT, "/tok"))
# Hy4-Flash's (maya-hy4): the experts VRAM does not hold are computed on the CPU from RAM, and its n-gram table's read
# time (DeepSeek's key names; no RAM tier, no promotions)
TIERS_HY4 = (("cpu", "On the CPU", INFO_TEXT, "/tok"), ("engram_ms", "N-gram memory", ACCENT, " ms/tok"))
# Qwen4-35B-A3B's (maya-qwen4moe, its GGUF read in place; serve/web/monitor.js TIER_SETS.qwen4moe): GLM's keys, the
# experts VRAM does not hold taken from RAM, those read from the model file (page cache or SSD), those moved into VRAM
TIERS_Q4 = (("ram_fetch", "From RAM", INFO_TEXT, "/tok"), ("disk", "From the model file", WARN, "/tok"),
            ("promo", "Promoted", ACCENT, "/tok"))
TIPS = {   # the Monitor's advice under the tiers, said shorter as the box narrows (one line: the longest that fits)
    "disk": ("Many experts are read from the SSD for every token: more RAM, a smaller model or a shorter context "
             "makes answers faster.", "Many experts come from the SSD: more RAM or a shorter context is faster.",
             "Experts come from the SSD: more RAM helps."),
    "ram": ("Most misses come from RAM over PCIe: more VRAM (or a second GPU) keeps more experts on the card.",
            "Most misses come from RAM: more VRAM keeps more experts on the GPU.",
            "Misses come from RAM: more VRAM helps."),
    "ds4_disk": ("Much of every token is read from the SSD: more RAM keeps more of the model's experts cached, and "
                 "answers get faster.", "Much of every token comes from the SSD: more RAM is faster.",
                 "Reads from the SSD: more RAM helps."),
    "ds4_cpu": ("Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.",
                "Most experts run on the CPU: more VRAM keeps more on the GPU.", "CPU-bound: more VRAM helps.")}
FINISH = {"stop": ("Done", OK), "length": ("Max tokens", INK_SOFT), "cancel": ("Stopped", WARN),
          "disconnect": ("Closed", WARN), "error": ("Error", DANGER)}
API = {"web": "Chat", "openai": "OpenAI", "anthropic": "Anthropic"}


def num(n):
    """A number from /metrics - the engine's INFO facts come as text ("107.8") - else None."""
    try:
        return None if n is None or isinstance(n, bool) else float(n)
    except (TypeError, ValueError):
        return None


def fmt(n, d: int = 0) -> str:
    n = num(n)
    return "–" if n is None else f"{n:,.{d}f}"


def rate_text(mb) -> str:
    """A transfer rate in MB/s (GB/s from 1000): the dashboard's one spelling of it."""
    return "–" if mb is None else f"{mb / 1024:.1f} GB/s" if mb >= 1000 else f"{mb:,.{1 if mb < 10 else 0}f} MB/s"


def kfmt(n) -> str:
    return "–" if n is None else f"{n / 1000:,.{0 if n >= 10000 else 1}f}k" if n >= 1000 else fmt(n)


def ctxfmt(n) -> str:
    return f"{n // 1024}K" if n and n % 1024 == 0 else kfmt(n)


def gb(b, d: int = 1) -> str:                           # binary GB, as the web Monitor shows memory
    return "–" if b is None else fmt(b / 2**30, d)


# the same in a 3 x 5 pixel font drawn with the half and full blocks alone (▀ ▄ █: the IBM PC's own, in every terminal
# font), two pixel rows to a character - the quarter blocks font8x8 needed come apart in many fonts
SMALL = {"0": ("111", "101", "101", "101", "111"), "1": ("010", "110", "010", "010", "111"),
         "2": ("111", "001", "111", "100", "111"), "3": ("111", "001", "111", "001", "111"),
         "4": ("101", "101", "111", "001", "001"), "5": ("111", "100", "111", "001", "111"),
         "6": ("111", "100", "111", "101", "111"), "7": ("111", "001", "001", "001", "001"),
         "8": ("111", "101", "111", "101", "111"), "9": ("111", "101", "111", "001", "111"),
         ".": ("0", "0", "0", "0", "1"), "-": ("000", "000", "111", "000", "000"), "%": ("101", "001", "010", "100", "101")}
HALVES = " ▀▄█"   # (neither, the top pixel, the bottom one, both)


def big(s: str) -> list:
    """`s` (digits, ".", "-", "%") big: four rows - three of SMALL's pixels, two to a character, and a blank one (the
    lines beside it keep their four rows)."""
    rows = [""] * 4
    for c in s:
        px = [[int(b) for b in r] for r in SMALL[c]] + [[0] * len(SMALL[c][0])]
        for i in range(3):
            rows[i] += "".join(HALVES[px[2 * i][x] | px[2 * i + 1][x] << 1] for x in range(len(px[0]))) + " "
    width = len(rows[0])
    return [r[:width] for r in rows[:3]] + [" " * width]


def spark(values, width: int, top=None, color: str | None = None) -> Text:
    """A sparkline of the last minute, one character a column (the newest on the right); nothing to draw: a faint
    baseline."""
    v = [0.0 if x is None else float(x) for x in (values or [])]
    if len(v) > width:                                  # (more samples than columns: each column's peak)
        step = len(v) / width
        v = [max(v[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]) for i in range(width)]
    hi = max([top or 0.0, *v, 1e-9])
    t = Text(" " * (width - len(v)))
    for i, x in enumerate(v):
        level = min(len(BLOCKS) - 1, int(x / hi * (len(BLOCKS) - 1) + 0.5)) if x > 0 else -1
        t.append(BLOCKS[max(level, 0)], FAINT if level < 0 else color or mix(ACCENT, ACCENT2, i / max(1, len(v) - 1)))
    return t


def prefill_rate(r: dict):
    """A request's prefill: the server's figure, else (as the web Monitor) the tokens it read over its prompt time."""
    if r.get("prefill_tok_s") is not None:
        return r["prefill_tok_s"]
    read = (r.get("prompt_tokens") or 0) - (r.get("reused") or 0)
    return read / (r["prompt_ms"] / 1000) if (r.get("prompt_ms") or 0) > 0 and read > 0 else None


def clip(s: str, width: int) -> str:
    return s if len(s) <= width else s[:max(0, width - 1)] + "…"


def label(k: str, v, unit: str = "", width: int = 0) -> Text:
    return Text.assemble((f"{k}  ".ljust(width), MUTED), (v if isinstance(v, str) else fmt(v), f"bold {INK}"),
                         (unit if unit == "%" else f" {unit}" if unit else "", MUTED))


def shape(content):
    """What decides a box's height, without drawing it: the lines of a text, the rows of a table, the parts of a group
    (None: not known - the box is laid out)."""
    if isinstance(content, Text):
        return content.plain.count("\n")
    if isinstance(content, Table):
        return ("table", content.row_count)
    if isinstance(content, Group):
        parts = tuple(shape(r) for r in content.renderables)
        return None if None in parts else parts
    return None


def speed(m: dict, width: int):
    """The Monitor's hero: the decode speed in big (now, else the last request's), the prefill, the last minute,
    what the model is doing, and four headline numbers."""
    live, h, eng, totals = m.get("live") or {}, m.get("history") or {}, m.get("engine") or {}, m.get("totals") or {}
    last = (m.get("requests") or [None])[0]
    tn, state = (m.get("tiers") or {}).get("now"), live.get("state")
    gen, reading = state == "generating", state == "reading"
    rate = live.get("tok_s") if gen else last and last.get("decode_tok_s")
    prefill = live.get("prefill_tok_s_mean") if state != "idle" else last and prefill_rate(last)
    side = [Text("tok/s", f"bold {MUTED}"),
            Text("decode · " + ("writing now" if gen else "reading the prompt" if reading else
                                "last request" if last else "waiting for a request"), MUTED),
            Text.assemble(("prefill ", MUTED), (fmt(prefill), f"bold {INK}"), (" tok/s", MUTED)), Text("")]
    digits = big(fmt(rate, 1).replace(",", "") if rate is not None else "-")
    lines = [Text.assemble(gradient(row, "bold"), "   ", s) for row, s in zip(digits, side)]
    lines.append(spark(h.get("tok_s"), width))
    if state == "reading":
        what = (f"{fmt(live.get('prompt_read'))} / {fmt(live.get('prompt_total'))} prompt tokens"
                if live.get("prompt_total") else f"{fmt(live.get('prompt_tokens'))} prompt tokens")
        badge, tone, frac = "Reading", INFO_TEXT, (live.get("prompt_read") or 0) / max(1, live.get("prompt_total") or 1)
    elif gen:
        phase = live.get("phase") or "writing"
        what = f"{fmt(live.get('generated'))} tokens · {clock(live.get('elapsed_s') or 0)}"
        badge, tone = phase[:1].upper() + phase[1:], ACCENT_TEXT
        frac = (live.get("generated") or 0) / max(1, live.get("max_tokens") or 1)
    else:
        what = f"last answer: {fmt(last.get('output_tokens'))} tokens · {clock(last.get('duration_s') or 0)}" \
            if last else "waiting for a request"
        badge, tone, frac = "Idle", MUTED, 0.0
    if live.get("queued"):
        badge += f" · {live['queued']} queued"
    lines.append(Text.assemble(("● ", tone), (badge, f"bold {tone}"), ("  " + what, MUTED)))
    lines.append(bar(frac, width))
    ms = tn.get("ms_tok") if gen and tn else 1000 / rate if rate else None
    fresh = tn and tn.get("time") and time.time() - tn["time"] <= 30
    hit = tn.get("vram_hit") if fresh else last and last.get("hit_rate")
    used = (live.get("prompt_tokens") or 0) + (live.get("generated") or 0) if state != "idle" else \
        (last.get("prompt_tokens") or 0) + (last.get("output_tokens") or 0) if last else 0
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_row(label("Time per token", fmt(ms, 1), "ms"), label("VRAM hit", fmt(hit and 100 * hit, 1), "%"))
    grid.add_row(label("Context", f"{kfmt(used)} / {ctxfmt(eng.get('max_context'))}"),
                 label("Requests", totals.get("requests")))
    return Group(*lines, grid)


def tiers(m: dict, width: int):
    """Where the experts live (the GLM engine's STAT lines): the bar, how many each tier holds, what a token takes
    from RAM and the SSD - and the Monitor's advice when the numbers call for it."""
    t, eng = m.get("tiers") or {}, m.get("engine") or {}
    n, h = t.get("now"), t.get("history") or {}
    if not n:
        if eng.get("engine_kind") == "ik2":            # (maya-ik2 writes no STAT lines: nothing comes later)
            return Text("Inkling 2 Mini's engine keeps its experts in VRAM where the card holds them; it reports no "
                        "tiers.", f"italic {MUTED}")
        if eng.get("engine_kind") == "qwen4moe" and str(eng.get("backend") or "cpu").lower() == "cpu":
            return Text("Qwen4-35B-A3B's engine computes on the CPU for now: every expert is read in place from the "
                        "model file; it reports no tiers.", f"italic {MUTED}")   # (its CPU backend sends no STAT)
        return Text("The engine tells where its experts live while it writes an answer.", f"italic {MUTED}")
    ds4 = eng.get("engine_kind") == "ds4"
    hy4 = eng.get("engine_kind") == "hy4"
    q4 = eng.get("engine_kind") == "qwen4moe"
    tier = ds4 and int(eng.get("ram_experts") or 0) > 0
    if hy4:   # Hy4-Flash: the experts in VRAM (INFO vram_slots), the others in RAM for the CPU lane - none on the SSD
        vu = int(eng.get("vram_slots") or 0)
        total = max(1, int(eng.get("experts") or 0), vu)
        ru, disk = total - vu, 0
    elif ds4:   # DeepSeek: the VRAM slots, the RAM tier's (when on), the rest read in place from the model's files
        vu = int(eng.get("expert_slots") or 0)
        ru = int(eng.get("ram_experts") or 0) if tier else int(eng.get("cpu_experts") or 0)
        disk = max(0, int(eng.get("cpu_experts") or 0) - ru) if tier else 0
        total = max(1, vu + ru + disk)
    else:
        vu, ru = n.get("vram_used") or 0, n.get("ram_used") or 0
        total = eng.get("experts") or max(1, vu + ru)
        disk = max(0, total - vu - ru)
    whole = max(total, vu + ru)                         # (the RAM tier can hold experts VRAM has too: never wider)
    cols = [round(width * vu / whole)]
    cols.append(min(width - cols[0], round(width * ru / whole)))
    line = Text.assemble(gradient("█" * cols[0]), ("█" * cols[1], INFO_TEXT), ("█" * max(0, width - sum(cols)), WARN))
    legend = Table.grid(padding=(0, 1))
    parts = ((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "RAM (run on the CPU)", ru, "")) if hy4 else \
        (((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "Pinned RAM", ru, ""), (WARN, "SSD only", disk, "")) if tier else
             ((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "RAM cache / SSD (in place)", ru, ""))) if ds4 else \
        ((ACCENT, "VRAM", vu, f" · {fmt(n.get('vram_gb'), 1)} GB"),
         (INFO_TEXT, "RAM", ru, f" · {fmt(n.get('ram_gb'), 1)} GB"), (WARN, "Model file (in place)", disk, "")) if q4 else \
        ((ACCENT, "VRAM", vu, f" · {fmt(n.get('vram_gb'), 1)} GB"),
         (INFO_TEXT, "Pinned RAM", ru, f" · {fmt(n.get('ram_gb'), 1)} GB"), (WARN, "SSD only", disk, ""))
    for color, what, k, extra in parts:
        legend.add_row(Text("■", color), Text(what, MUTED), Text(fmt(k), f"bold {INK}"), Text("experts" + extra, MUTED))
    rows = Table.grid(padding=(0, 2))
    mm3 = eng.get("engine_kind") in ("mm3", "qwen")   # (CYBER-FROST's Qwen path too: the CPU computes the others)
    for key, name, color, unit in TIERS_HY4 if hy4 else TIERS_DS4 if ds4 else TIERS_MM3 if mm3 else \
            TIERS_Q4 if q4 else TIERS:
        rows.add_row(Text(name, MUTED), Text.assemble((fmt(n.get(key), 2), f"bold {INK}"), (unit, MUTED)),
                     spark(h.get(key), max(8, width - 32), color=color))
    stale = time.time() - (n.get("time") or 0) > 30
    if hy4:
        tips = () if stale or (n.get("vram_hit") or 1) >= 0.5 else TIPS["ds4_cpu"]
    elif ds4:
        tips = () if stale else TIPS["ds4_disk"] if (n.get("disk_mb") or 0) >= 500 else \
            TIPS["ds4_cpu"] if (n.get("vram_hit") or 1) < 0.5 else ()
    elif mm3 or q4:                                     # (Qwen4 too: the CPU computes what VRAM does not hold)
        tips = () if stale else TIPS["disk"] if (n.get("disk") or 0) >= 3 else \
            TIPS["ds4_cpu"] if (n.get("vram_hit") or 1) < 0.5 else ()
    else:
        tips = () if stale else TIPS["disk"] if (n.get("disk") or 0) >= 3 else \
            TIPS["ram"] if (n.get("vram_hit") or 1) < 0.85 and (n.get("ram_fetch") or 0) >= 4 else ()
    tip = next((t for t in tips if len(t) <= width), tips[-1] if tips else "")   # (one line: the longest that fits)
    return Group(line, legend, Text(""), rows,
                 *([Text(tip, f"italic {INK_SOFT}", no_wrap=True, overflow="ellipsis")] if tip else []))


def tiers_sub(m: dict) -> Text:
    n, eng = (m.get("tiers") or {}).get("now"), m.get("engine") or {}
    if not n:
        return Text("")
    age = time.time() - (n.get("time") or 0)
    return Text(f"last reading {clock(age)} ago" if age > 30 else f"live · {fmt(eng.get('experts'))} routed experts",
                f"italic {FAINT}")


def short_name(name: str) -> str:
    """A GPU's name for a narrow column: the maker and the needless words left out ("AMD Radeon 8060S Graphics" ->
    "Radeon 8060S", "NVIDIA GeForce RTX 3090" -> "RTX 3090")."""
    for w in ("NVIDIA ", "GeForce ", "AMD "):
        name = name.replace(w, "")
    return name.replace(" Graphics", "").strip()


def gpu_mem(m) -> dict:
    """{a GPU's index: (GB in use, GB in all)} from /metrics - the cards' own readings, each physical card once
    (a UMA helper is one row, not its shared RAM twice).  The loading box shows these while an engine that
    reports no loading share loads: measured memory, never presented as a share of the load."""
    out = {}
    hw = (m or {}).get("hardware") or {}
    for g in hw.get("gpus") or []:
        if g.get("mem_used") is not None:
            out[g.get("index")] = (g.get("mem_used"), g.get("mem_total"))
    if not out and hw.get("gpu_mem_used") is not None and hw.get("gpu_mem_total") is not None:
        # a one-card server: /metrics sends the flat gpu_* readings, which are of the engine's own card -
        # keyed "" and read against the start's one GPU by the loading box
        out[""] = (hw.get("gpu_mem_used"), hw.get("gpu_mem_total"))
    return out


def gpu_names(m) -> dict:
    """{a GPU's index as the server numbers it (HIP's / CUDA's, as the engine's CUDA<n> and the start's GPU list):
    its short name} from /metrics, or {} before the first reading."""
    hw, st = (m or {}).get("hardware") or {}, (m or {}).get("hardware_static") or {}
    cards, names = hw.get("gpus") or [], (st.get("gpu_name") or "").split(" + ")
    if not cards and st.get("gpu_count") == 1 and hw.get("gpu_mem_total") is not None:
        # a one-card server: the flat gpu_* readings are of the engine's own card, and the static name its one
        return {"": short_name(names[0])} if len(names) == 1 and names[0] not in ("", "?") else {}
    if len(names) != len(cards):
        return {}
    return {str(g.get("index")): short_name(n) for g, n in zip(cards, names) if n and n != "?"}


def gpus(m: dict) -> Table:
    """One row a GPU: its load, memory, power, temperature and PCIe link (the Monitor's GPUs table)."""
    hw, st = m.get("hardware") or {}, m.get("hardware_static") or {}
    cards = hw.get("gpus") or ([{"index": "", **{k[4:]: v for k, v in hw.items() if k.startswith("gpu_")}}]
                               if hw.get("gpu_mem_total") else [])   # (one card: the server sends its gpu_* only)
    names = (st.get("gpu_name") or "").split(" + ")
    t = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    # (PCIe, power and VRAM cells are padded to one width: an idle link's burst - "204,789 MB/s" for a second - or a
    # third digit must not push the columns beside them back and forth - #793)
    for col, right in (("GPU", False), ("Load", False), ("VRAM", True), ("Power", True), ("Temp", True),
                       ("PCIe", True)):
        t.add_column(col, justify="right" if right else "left", no_wrap=True)
    for i, g in enumerate(cards):
        name = short_name(names[i]) if len(names) == len(cards) else ""
        util, temp = g.get("util"), g.get("temp")
        gen = g.get("pcie_gen_max") or g.get("pcie_gen")
        rx = g.get("pcie_rx_mb")
        t.add_row(Text.assemble((f"{g.get('index')} ", f"bold {INK}"), (name, MUTED)),
                  Text.assemble(bar((util or 0) / 100, 10), (f" {fmt(util):>3}%", INK)),
                  Text.assemble((gb(g.get("mem_used")).rjust(4), INK), (f" / {gb(g.get('mem_total'), 0)} GB", MUTED)),
                  Text.assemble((fmt(g.get("power")).rjust(3), INK), (f" / {fmt(g.get('power_limit')).rjust(3)} W", MUTED)),
                  Text(f"{fmt(temp).rjust(2)} °C", DANGER if (temp or 0) >= 87 else WARN if (temp or 0) >= 80 else INK),
                  Text.assemble((f"Gen{gen}" if gen else "–", INK),
                                (f" x{g.get('pcie_width')}" if g.get("pcie_width") else "", MUTED),
                                (f" · {rate_text(rx).rjust(10)}" if rx is not None else "", MUTED)))
    if not cards:
        t.add_row(Text("no GPU readings (nvidia-smi / NVML did not answer)", MUTED), "", "", "", "", "")
    return t


def hardware(m: dict, width: int) -> Table:
    """The Monitor's hardware cards: the GPUs together (load, memory, the hottest, power, PCIe), then the CPU, RAM and
    disk - each with its last minute."""
    hw, st, h, eng = (m.get(k) or {} for k in ("hardware", "hardware_static", "history", "engine"))

    rate = rate_text
    n = len(hw.get("gpus") or [])
    tiles = [("GPU load", fmt(hw.get("gpu_util")), "%", f"mean of {n} cards" if n > 1 else "", h.get("gpu_util"), 100),
             ("VRAM", gb(hw.get("gpu_mem_used")), f"/ {gb(hw.get('gpu_mem_total'), 0)} GB",
              f"{fmt(eng.get('expert_slots'))} experts cached" if eng.get("expert_slots") else "",
              h.get("gpu_mem_used"), hw.get("gpu_mem_total")),
             ("Temperature", fmt(hw.get("gpu_temp")), "°C", "the hottest card" if n > 1 else "", h.get("gpu_temp"), 90),
             ("Power", fmt(hw.get("gpu_power")), "W", f"of {fmt(hw.get('gpu_power_limit'))} W" if
              hw.get("gpu_power_limit") else "", h.get("gpu_power"), hw.get("gpu_power_limit")),
             ("PCIe", f"Gen{hw.get('gpu_pcie_gen_max') or hw.get('gpu_pcie_gen') or '?'}",
              f"x{hw.get('gpu_pcie_width')}" if hw.get("gpu_pcie_width") else "",
              f"to GPU {rate(hw.get('gpu_pcie_rx_mb'))}", h.get("gpu_pcie_rx_mb"), None),
             ("CPU", fmt(hw.get("cpu")), "%", f"{st.get('cores')} cores · {st.get('threads')} threads"
              if st.get("threads") else "", h.get("cpu"), 100),
             ("CPU temp", fmt(hw.get("cpu_temp")), "°C", "the hottest sensor" if hw.get("cpu_temp") is not None
              else "no CPU sensor", h.get("cpu_temp"), 100),
             ("RAM", gb(hw.get("ram_used")), f"/ {gb(hw.get('ram_total'), 0)} GB",
              f"{fmt(eng.get('ram_gb'), 1)} GB pinned for experts" if eng.get("ram_gb") else "", h.get("ram_used"),
              hw.get("ram_total")),
             ("Disk read", rate(hw.get("disk_read_mb")), "", f"write {fmt(hw.get('disk_write_mb'), 1)} MB/s"
              if hw.get("disk_write_mb") is not None else "", h.get("disk_read_mb"), None)]
    per_row = 4 if width >= 96 else 2
    cell = max(10, width // per_row - 3)
    grid = Table.grid(expand=True, padding=(0, 3))
    for _ in range(per_row):
        grid.add_column(ratio=1)
    cells = [Text("\n").join([Text(k, MUTED), label("", v, u)[2:], Text(clip(sub or " ", cell), FAINT),
                              spark(hist, cell, top)]) for k, v, u, sub, hist, top in tiles]
    for i in range(0, len(cells), per_row):
        grid.add_row(*cells[i:i + per_row])
        if i + per_row < len(cells):
            grid.add_row(*([Text("")] * per_row))
    return grid


def requests(m: dict, width: int, rows: int = 8):
    """The last requests, the newest first (the Monitor's table), and the totals since the start."""
    reqs, t = m.get("requests") or [], m.get("totals") or {}
    if not reqs:
        return Text("No requests yet: they show here as the dashboard's chat and the API send them.", MUTED)
    table = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    wide = width >= 90
    for col in ("Time", "Status", *(("API",) if wide else ()), "Prompt", *(("Reused",) if wide else ()), "Prefill",
                "Output", "Decode", "VRAM hit", "Duration"):
        table.add_column(col, justify="left" if col in ("Time", "Status", "API") else "right", no_wrap=True)
    for r in reqs[:rows]:
        status, tone = FINISH.get(r.get("finish"), (r.get("finish") or "–", INK))
        pre = prefill_rate(r)
        hit = r.get("hit_rate")
        table.add_row(Text(datetime.fromtimestamp(r.get("time") or 0).strftime("%H:%M:%S"), MUTED), Text(status, tone),
                      *((Text(API.get(r.get("api"), r.get("api") or ""), MUTED),) if wide else ()),
                      fmt(r.get("prompt_tokens")), *((fmt(r.get("reused")),) if wide else ()), fmt(pre),
                      fmt(r.get("output_tokens")), Text(fmt(r.get("decode_tok_s"), 1), f"bold {INK}"),
                      "–" if hit is None else f"{100 * hit:.1f}%", f"{fmt(r.get('duration_s'), 1)} s")
    out = [table]
    if t.get("requests"):
        read = (t.get("prompt_tokens") or 0) - (t.get("reused") or 0)
        p = f" at {fmt(read / (t['prompt_ms'] / 1000))} tok/s" if t.get("prompt_ms") and read > 0 else ""
        o = f" at {fmt(t['output_tokens'] / (t['decode_ms'] / 1000), 1)} tok/s" if t.get("decode_ms") and \
            t.get("output_tokens") else ""
        since = datetime.fromtimestamp(t.get("since") or 0).strftime("%a %H:%M")
        out.append(Text(f"Since {since}: {fmt(t['requests'])} requests · {fmt(read)} prompt tokens read{p} "
                        f"({fmt(t.get('reused'))} reused) · {fmt(t.get('output_tokens'))} written{o}", MUTED))
    return Group(*out)


def banners(m: dict, fails: int) -> Text:
    """What the Monitor puts above everything: a reload, a hot GPU, a server that stopped answering."""
    out = []
    rl = m.get("reload") or {}
    if rl.get("state") in ("waiting", "running"):
        out.append((f"Reloading the model with a {ctxfmt(rl.get('to'))} context: requests wait until it is back.",
                    INFO_TEXT))
    for g in (m.get("hardware") or {}).get("gpus") or []:
        if (g.get("temp") or 0) >= 87:
            out.append((f"GPU {g.get('index')} is at {fmt(g['temp'])} °C: it may slow itself down to cool off.", WARN))
    cpu_t = (m.get("hardware") or {}).get("cpu_temp")
    if (cpu_t or 0) >= 95:
        out.append((f"The CPU is at {fmt(cpu_t)} °C: it may slow itself down to cool off.", WARN))
    if fails >= 3:
        out.append(("The server does not answer: these numbers are from before.", DANGER))
    return Text("\n").join(Text.assemble(("! ", f"bold {tone}"), (msg, tone)) for msg, tone in out)


def loading(w: LoadWatch, width: int, names=None, mem=None, label=None):
    """The box while the model loads: the share in big, what the engine does now, the time, and each GPU's part.
    names: gpu_names() of the latest /metrics, or the loading collector's - each GPU then shown by name too
    ("GPU 1 · Radeon 8060S").
    mem: gpu_mem() of the same, or the loading collector's readings (the server answers /metrics only once it
    is ready, so while a model first loads these are the collector's, read from the cards themselves) - shown
    as a bar and its GB per card while no share is measured, and beside the measured share where there is one:
    measured memory, never presented as a share of the load.
    label: what the model is called ("DeepSeek V4.1 1214 · Maya-XS") - the box says it loads that, not "model"."""
    frac, took = w.fraction(), time.monotonic() - w.t0
    n, parts, names = len(w.gpus), w.parts, names or {}

    def gpu(k):
        if k >= n:
            return f"part {k + 1}"
        name = names.get(str(w.gpus[k])) or (names.get("") if n == 1 else None)   # (a one-card server names its flat
        return f"GPU {w.gpus[k]}" + (f" · {name}" if name else "")                 #  readings without an index)
    now = [k for k in sorted(parts) if parts[k][0] < parts[k][1]]   # (the GPU warming now; before it starts: the next)
    if getattr(w, "measuring", False):                  # (Hy4-Flash's first start on this PC, before it is ready)
        left = getattr(w, "measure_left", None)
        done = getattr(w, "choices", None)
        so_far = ", ".join(([f"{done[0]} of {done[1]} done"] if done else []) +
                           ([f"about {clock(left)} more"] if left else []))
        what = (f"measuring this PC once, {w.measuring if isinstance(w.measuring, str) else 'its choices'}" +
                (f" ({so_far})" if so_far else "") + " - the next starts skip this")
    elif not parts:
        what = w.stage or "reading the model's weights"     # (the last stage the log confirmed; engines that
        #  confirm nothing honestly stay here while the spinner turns)
    elif len(parts) >= n and not now:
        what = "the engine's last checks - almost ready"
    else:
        k = now[-1] if now else max(parts) + 1
        what = f"warming the experts on {gpu(k)}" + (f" (part {k + 1} of {n})" if n > 1 else "")
    left = f" · about {clock(took * (1 - frac) / frac)} left" if frac and 0.03 < frac < 1 and took > 10 else ""
    warm, (total, known) = sum(done for done, _ in parts.values()), w.total()
    of = f"{fmt(total, 1)}" if known else f"about {fmt(total)}"
    side = [Text(f"{fmt(warm, 1)} of {of} GB of experts warm" if total else "Starting the engine",
                 f"bold {INK}"), Text(what[:1].upper() + what[1:], INK_SOFT),
            Text(f"{clock(took)} so far{left}", MUTED), Text("")]
    # (no engine log: frac is None - the spinner branch below still says the stage, turns the spinner, counts the
    #  time and shows the cards' own memory; only the measured share above it needs a log to measure)
    # the share in big on the left, the lines beside it in a column of their own: a long one (Hy4-Flash's measuring
    # note) wraps within that column instead of back under the digits
    def head_of(share):
        head = Table.grid(padding=(0, 4))
        head.add_column(no_wrap=True)
        head.add_column()
        head.add_row(Text("\n").join(gradient(row, "bold") for row in big(f"{round(share * 100)}%")), Group(*side[:3]))
        return head
    note = Text("The engine reads the experts into RAM and VRAM: the PC can be slow until the model is ready.",
                f"italic {MUTED}")
    rows = Table.grid(padding=(0, 2))

    def gpu_rows():
        t = Table.grid(padding=(0, 2))
        for k in range(max(n, len(parts))):
            done, whole = parts.get(k, (0.0, 0.0))
            state = Text("waiting", FAINT) if k not in parts else \
                Text.assemble(("✓ ", OK), (f"{fmt(whole, 1)} GB", INK), (" of experts", MUTED)) if done >= whole else \
                Text.assemble(("experts ", MUTED), (f"{fmt(done, 1)} of {fmt(whole, 1)} GB", INK))
            t.add_row(Text(gpu(k), INK if k in parts else MUTED), bar(done / whole if whole else 0.0, 24), state)
        return t

    def memory_rows():
        """One row a card that answers: its bar of memory in use and its GB - the card's own current reading,
        which says what it holds, not how far the load is (the expert rows and the share above say that)."""
        t = Table.grid(padding=(0, 2))
        for k in range(n):
            got = dict(mem or {}).get(w.gpus[k]) or (dict(mem or {}).get("") if n == 1 else None)
            used, whole = got or (None, None)
            if used is None or whole is None:
                continue
            t.add_row(Text(gpu(k), INK), bar(used / whole if whole else 0.0, 24),
                      Text.assemble((gb(used), INK), (f" of {gb(whole, 0)} GB in use", MUTED)))
        return t
    if getattr(w, "hy4", False) and (not parts or getattr(w, "measuring", False)):
        # (Kestrel) maya-hy4 measuring its drafting choices once (each trial a load of its own): the share of the
        # choices measured, the GPU rows of the trial loading now (its "warming the expert tiers" lines), and each
        # choice's speed and experts on the GPU; before its first GPU line, the time only
        for name, rate, on_gpu, of in getattr(w, "trials", []):
            rows.add_row(Text(name[:1].upper() + name[1:], INK),
                         Text("does not load here", MUTED) if rate is None else
                         Text.assemble((f"{fmt(rate, 1)}", f"bold {INK}"), (" tok/s", MUTED)),
                         Text("") if rate is None else
                         Text.assemble((f"{on_gpu:,} of {of:,}", INK), (" experts on the GPU", MUTED)))
        done = getattr(w, "choices", None)
        top = [head_of(done[0] / max(done[1], 1)), Text(""), bar(done[0] / max(done[1], 1), width)] if done else \
            [Group(*side[:3])]
        return Group(*top, *((Text(""), gpu_rows()) if parts else ()), *((Text(""), rows) if rows.rows else ()),
                     Text(""), note)
    if not parts:
        # an engine whose log tells no measurable share (NemoChonk, MiniMax, Inkling, Ling, Qwen4 MoE - and every
        # engine before its first GPU line): the spinner, the last stage the log confirmed, the time and the
        # cards' own memory readings.  Never a 0% that sits there until the engine is ready.
        spin = SPIN[getattr(w, "tick", 0) % len(SPIN)]
        head = Table.grid(padding=(0, 4))
        head.add_column(no_wrap=True)
        head.add_column()
        mark = Text("\n").join([Text.assemble((spin, f"bold {ACCENT}"), (f" Loading {label}\u2026" if label else
                                                                          " Loading model\u2026", f"bold {INK}")),
                                Text(""), Text("")])
        head.add_row(mark, Group(*side[:3]))
        out = [head]
        rows = memory_rows()
        if rows.rows:
            out += [Text(""), rows]
        # (nothing measured but the time: the stage, the spinner and the elapsed time above are the fallback -
        #  said once already, so nothing is added to explain what this PC does not measure)
        return Group(*out)
    rows = memory_rows()
    return Group(head_of(frac), Text(""), bar(frac, width), Text(""), gpu_rows(),
                 *((Text(""), rows) if rows.rows else ()), Text(""), note)


class Dashboard(VerticalScroll):
    """The boxes above, filled from GET /metrics once a second while they show."""

    SCOPED_CSS = False                                  # (.narrow is the screen's: the top boxes stack on 80 columns)
    DEFAULT_CSS = """
    Dashboard { height: 1fr; scrollbar-size-vertical: 1; scrollbar-color: $maya-edge;
                scrollbar-background: $background; }
    Dashboard Static { height: auto; }
    #dash-banner { margin-bottom: 1; }
    #dash-load { width: 90; max-width: 100%; border: solid $maya-line; padding: 1 2; margin-bottom: 1;
                 border-title-align: center; }
    #dash-card { width: 76; max-width: 100%; height: auto; border: solid $maya-line; padding: 0 1; margin-bottom: 1; }
    #dash-row { height: auto; }
    #dash-speed, #dash-tiers, #dash-gpus, #dash-hw, #dash-reqs { border: solid $maya-line; padding: 0 1;
                 margin-bottom: 1; border-title-align: center; border-subtitle-align: right; }
    #dash-speed, #dash-tiers { width: 1fr; }
    #dash-speed { margin-right: 1; }
    .narrow #dash-row { layout: vertical; }
    .narrow #dash-speed { margin-right: 0; }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="dash-banner")
        with Center():
            yield Card(id="dash-card")
        with Center():
            yield Static(id="dash-load")
        with Horizontal(id="dash-row"):
            yield Static(id="dash-speed")
            yield Static(id="dash-tiers")
        yield Static(id="dash-gpus")
        yield Static(id="dash-hw")
        yield Static(id="dash-reqs")

    def on_mount(self) -> None:
        self.metrics, self.fails, self.drawn, self.load = None, 0, None, LoadWatch(None, [])
        self.load_gpus, self.load_label = None, None    # (follow(): the loading collector and the model's name)
        self.noted = None                               # the banner's notes as drawn
        self.shapes, self.puts = {}, {}                 # each box's shape as drawn (put), and how often it was drawn
        for box, name in (("load", "Loading the model"), ("speed", "Throughput"), ("tiers", "Where the experts live"),
                          ("gpus", "GPUs"), ("hw", "Hardware"), ("reqs", "Recent requests")):
            self.query_one(f"#dash-{box}").border_title = title(name)
        self.query_one("#dash-banner").display = False
        self.set_interval(1.0, self.draw)

    def follow(self, url: str, key: str = "", log=None, gpus=(), vram=None, backend=None, label=None) -> None:
        """GET /metrics once a second from now on, in a thread: the screen never waits for the server.  log, gpus, vram:
        the engine log, the start's GPUs and their VRAM, for the loading box (LoadWatch).  backend, label: the
        config's GPU backend and the model's name: the loading box reads the cards itself while the server does not
        answer yet (LoadGpus - the server binds its socket only when the engine is ready) and says what it loads."""
        self.load = LoadWatch(log, gpus, vram)
        self.load_gpus, self.load_label = LoadGpus(gpus, backend), label

        def poll():
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
            while True:
                try:
                    with urllib.request.urlopen(req, timeout=3) as r:
                        self.metrics, self.fails = json.loads(r.read()), 0
                except (OSError, ValueError):
                    self.fails += 1
                time.sleep(1)
        threading.Thread(target=poll, name="dashboard", daemon=True).start()

    def draw(self) -> None:
        if not self.display:
            return
        starting = (getattr(self.app, "serving", None) or {}).get("state") != "ready"   # (no numbers before it is)
        for box in ("#dash-row", "#dash-gpus", "#dash-hw", "#dash-reqs"):
            self.query_one(box).display = not starting
        self.query_one("#dash-load").display = starting
        if starting:
            self.load.read()
            self.query_one("#dash-banner").display = False
            if self.load_gpus is not None:
                self.load_gpus.start()                  # (idempotent: the thread reads once a second, the screen
            width = min(84, self.size.width - 12)       #  only copies its last readings - never waits on hardware)
            names, mem = gpu_names(self.metrics), gpu_mem(self.metrics)
            for i, (nm, used, total) in (self.load_gpus.readings() if self.load_gpus else {}).items():
                mem.setdefault(i, (used, total))        # (/metrics wins where it answers: it is the same reading;
                if nm and str(i) not in names:          #  while it does not, the loading box shows the cards' own)
                    names[str(i)] = short_name(nm)
            self.query_one("#dash-load", Static).update(
                loading(self.load, width, names, mem, label=self.load_label))
            return
        if self.load_gpus is not None and self.load_gpus.running:
            self.load_gpus.stop()                       # (the dashboard's own numbers took over: the loading
        m = self.metrics                                #  readings, and the NVML child with them, end here)
        if m is None or (m is self.drawn and self.fails < 3):
            return
        self.drawn = m
        try:
            self.fill(m)
        except Exception as e:                         # noqa: BLE001 - numbers it cannot show never stop the screen
            self.noted = None
            self.query_one("#dash-banner", Static).update(Text(f"! the dashboard could not show these numbers ({e})",
                                                               DANGER))
            self.query_one("#dash-banner").display = True

    def on_unmount(self) -> None:
        if self.load_gpus is not None:                  # (the screen closed mid-load: the reader ends with it)
            self.load_gpus.stop()

    def fill(self, m: dict) -> None:
        half = (self.size.width - 1) // (1 if self.screen.has_class("narrow") else 2) - 4
        full = self.size.width - 5
        note = banners(m, self.fails)
        if note != self.noted:                          # (the same notes, or none, every second: nothing to lay out)
            self.noted = note
            self.query_one("#dash-banner", Static).update(note)
            self.query_one("#dash-banner").display = bool(note.plain)
        self.put("#dash-speed", speed(m, half))
        self.put("#dash-tiers", tiers(m, half))
        self.query_one("#dash-tiers").border_subtitle = tiers_sub(m)
        gpu_count = len((m.get("hardware") or {}).get("gpus") or [])
        self.query_one("#dash-gpus").border_subtitle = Text(f"{gpu_count} cards" if gpu_count > 1 else "",
                                                            f"italic {FAINT}")
        self.put("#dash-gpus", gpus(m))
        self.put("#dash-hw", hardware(m, full))
        self.put("#dash-reqs", requests(m, full))

    def put(self, box: str, content) -> None:
        """A box's new numbers.  The screen is laid out again only when the box's shape changed (the lines of its text,
        the rows of its table, its width): a new reading of the same boxes - once a second, all day - only draws them,
        and the layout of the whole screen was most of an idle dashboard's CPU.  Every tenth reading is laid out all
        the same, so a line that wrapped differently never stays wrong for long."""
        w = self.query_one(box, Static)
        key = (shape(content), w.content_size.width)
        n = self.puts.get(box, 0) + 1
        self.puts[box] = n
        same = key[0] is not None and self.shapes.get(box) == key and n % 10 != 0
        self.shapes[box] = key
        w.update(content, layout=not same)
