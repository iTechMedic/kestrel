#!/usr/bin/env python3
"""Deterministically generate the extraction part of the scored bench corpus.

Run from the bench-corpus directory:

    python3 build_extraction.py

Writes parts/extraction.items.jsonl and parts/extraction.answers.jsonl.

ext-01..ext-12  reading-comprehension extraction over invented passages
ext-13..ext-20  calendar / clock computations (all gold values computed with
                datetime AND re-derived by an independent method; any
                disagreement aborts the build loudly)

Stdlib only, no clock, no randomness, no locale-dependent formatting beyond
asserted checks: two runs produce byte-identical files.
"""

import json
import os
from datetime import date, datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")

MAX_TOKENS = 128  # extraction budget, per RULES.md
ANSWER_LINE = 'End your reply with a single line of the form "Answer: <number>".'

# ---------------------------------------------------------------------------
# Weekday ground truth
# ---------------------------------------------------------------------------

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]  # index = date.weekday()

# Hand-written historical anchor, independent of any library:
ANCHOR = date(2000, 1, 1)                      # a Saturday
ANCHOR_WEEKDAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# Second hand-written anchor used only for cross-checking the first:
ANCHOR2 = date(1969, 7, 20)                    # a Sunday


def days_from_civil(y, m, d):
    """Days from 1970-01-01 to y-m-d (Howard Hinnant's civil-days algorithm).

    Independent of datetime: pure integer arithmetic on the calendar rules.
    """
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400                                      # [0, 399]
    mp = m + (-3 if m > 2 else 9)                            # [0, 11]
    doy = (153 * mp + 2) // 5 + d - 1                        # [0, 365]
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy            # [0, 146096]
    return era * 146097 + doe - 719468


def civil_from_days(z):
    """Inverse of days_from_civil: days since 1970-01-01 -> (y, m, d)."""
    z += 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097                                   # [0, 146096]
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365  # [0, 399]
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)          # [0, 365]
    mp = (5 * doy + 2) // 153                                # [0, 11]
    d = doy - (153 * mp + 2) // 5 + 1                        # [1, 31]
    m = mp + (3 if mp < 10 else -9)                          # [1, 12]
    return (y + (m <= 2), m, d)


ANCHOR_ORD = days_from_civil(ANCHOR.year, ANCHOR.month, ANCHOR.day)

# Sanity of the calendar algorithms themselves, against known values.
assert days_from_civil(1970, 1, 1) == 0
assert civil_from_days(0) == (1970, 1, 1)
assert civil_from_days(days_from_civil(2028, 2, 29)) == (2028, 2, 29)  # leap day
assert days_from_civil(2028, 3, 1) - days_from_civil(2028, 2, 28) == 2
assert days_from_civil(2026, 3, 1) - days_from_civil(2026, 2, 28) == 1  # non-leap


def check_ord(d):
    """Assert the hand-rolled day count agrees with datetime's ordinal."""
    assert d.toordinal() == days_from_civil(d.year, d.month, d.day) + 719163, (
        f"ordinal disagreement for {d}"
    )
    return d


def weekday_index(d):
    """Weekday index (Monday=0) by two independent routes."""
    i1 = d.weekday()
    # Route 2: count days from the Saturday anchor with the pure integer day count.
    i2 = (days_from_civil(d.year, d.month, d.day) - ANCHOR_ORD + 5) % 7  # Saturday has weekday() == 5
    assert i1 == i2, f"weekday disagreement for {d}: {i1} != {i2}"
    return i1


def day_name_of_anchor_route(d):
    return ANCHOR_WEEKDAYS[(days_from_civil(d.year, d.month, d.day) - ANCHOR_ORD) % 7]


def weekday_name(d):
    """Weekday name, verified three ways: table index, anchor count, strftime."""
    name = WEEKDAYS[weekday_index(d)]
    assert name == day_name_of_anchor_route(d), f"weekday route mismatch for {d}"
    assert d.strftime("%A") == name, f"locale/strftime mismatch for {d}: {d.strftime('%A')!r} != {name!r}"
    return name


# The two hand-written anchors must be consistent with the machinery.
assert ANCHOR.weekday() == 5 and day_name_of_anchor_route(ANCHOR) == "Saturday"
assert ANCHOR2.weekday() == 6 and day_name_of_anchor_route(ANCHOR2) == "Sunday"
assert len(set(WEEKDAYS)) == 7


def shift(d, n):
    """d + n days, computed by timedelta and re-derived via civil arithmetic."""
    a = d + timedelta(days=n)
    y, m, dd = civil_from_days(days_from_civil(d.year, d.month, d.day) + n)
    b = date(y, m, dd)
    assert a == b, f"shift disagreement: {d} + {n} -> {a} vs {b}"
    return check_ord(a)


def days_between(a, b):
    """(b - a) in days, by timedelta and by the civil day count."""
    d1 = (b - a).days
    d2 = days_from_civil(b.year, b.month, b.day) - days_from_civil(a.year, a.month, a.day)
    assert d1 == d2, f"days-between disagreement: {a}..{b}: {d1} != {d2}"
    return d1


def iso_week(d):
    """ISO-8601 week number, by isocalendar() and re-derived via its Thursday."""
    year1, w1, wd1 = d.isocalendar()
    z = days_from_civil(d.year, d.month, d.day)
    wday = (z - ANCHOR_ORD + 5) % 7                      # Monday = 0
    tz = z + (3 - wday)                                  # Thursday of the same ISO week
    ty, tm, td = civil_from_days(tz)
    doy = tz - days_from_civil(ty, 1, 1) + 1             # 1-based day of the Thursday's civil year
    w2 = (doy - 1) // 7 + 1
    assert (year1, w1) == (ty, w2), f"ISO week disagreement for {d}: {(year1, w1)} != {(ty, w2)}"
    assert wd1 == wday + 1, f"ISO weekday disagreement for {d}"
    return w1


def month_first_and_length(y, m):
    first = date(y, m, 1)
    if m == 12:
        nxt = date(y + 1, 1, 1)
    else:
        nxt = date(y, m + 1, 1)
    n1 = (nxt - first).days
    n2 = days_from_civil(nxt.year, nxt.month, nxt.day) - days_from_civil(y, m, 1)
    assert n1 == n2, f"month length disagreement for {y}-{m:02d}"
    return check_ord(first), n1


def last_weekday_of_month(y, m, target):
    """Date of the last <target> (Python weekday index) of month y-m, two ways."""
    first, n = month_first_and_length(y, m)
    # Route 1: walk backwards from the last day using datetime's weekday.
    d = first + timedelta(days=n - 1)
    while d.weekday() != target:
        d -= timedelta(days=1)
    # Route 2: first occurrence via the pure integer day count, then + 7k.
    first_wd = (days_from_civil(y, m, 1) - ANCHOR_ORD + 5) % 7
    assert first_wd == first.weekday(), f"first-of-month weekday disagreement {y}-{m:02d}"
    day_of_first = 1 + (target - first_wd) % 7
    last_day = day_of_first + 7 * ((n - day_of_first) // 7)
    assert d.day == last_day, f"last-weekday disagreement for {y}-{m:02d}: {d.day} != {last_day}"
    assert (target - first_wd) % 7 + 7 * ((n - 1 - (target - first_wd) % 7) // 7) + 1 == last_day
    return d


def add_fixed_offset(hh, mm, sign, off_h, off_m):
    """Apply a fixed UTC offset to a wall time; return HH:MM, two ways."""
    base = datetime(2000, 1, 1, hh, mm)
    delta = timedelta(hours=off_h, minutes=off_m)
    t1 = base + (delta if sign > 0 else -delta)
    s1 = "%02d:%02d" % (t1.hour, t1.minute)
    total = (hh * 60 + mm + sign * (off_h * 60 + off_m)) % (24 * 60)
    s2 = "%02d:%02d" % (total // 60, total % 60)
    assert s1 == s2, f"offset arithmetic disagreement: {s1} != {s2}"
    return s1


# ---------------------------------------------------------------------------
# Minimal mirror of the RULES.md text normalisation, used here only to reject
# good/bad lists that could ever collide; the authoritative proof is the
# throwaway validator run against the generated files.
# ---------------------------------------------------------------------------

def _norm(s, strip_punct):
    lines = [l for l in s.splitlines() if l.strip()]
    t = " ".join(lines[-1].split()).casefold() if lines else ""
    while len(t) >= 2 and t[0] in "\"'`\u2018\u2019\u201c\u201d" and t[-1] in "\"'`\u2018\u2019\u201c\u201d":
        t = t[1:-1].strip()
    if strip_punct:
        t = t.rstrip(".:")
    return t


# ---------------------------------------------------------------------------
# Item assembly
# ---------------------------------------------------------------------------

ITEMS = []
ANSWERS = []


def text_item(iid, passage, question, gold, strip_punct, bads, extra_alts=(), verbatim=True):
    """An exact-match extraction/text item. For passage items (verbatim=True)
    the gold span must appear verbatim in the passage so 'copyable from the
    passage' is guaranteed; calendar/clock items compute their gold instead."""
    if verbatim:
        assert passage.count(gold) >= 1, f"{iid}: gold {gold!r} not present verbatim in the passage"
    prompt = passage + "\n\n" + question
    alternatives = [gold, *extra_alts]
    if strip_punct:
        good = [gold, gold + "."]
    else:
        good = [gold, '"' + gold + '"']
    assert len(set(good)) == 2, f"{iid}: the two good phrasings are not distinct"
    alts_norm = {_norm(a, strip_punct) for a in alternatives}
    for g in good:
        assert _norm(g, strip_punct) in alts_norm, f"{iid}: good phrasing {g!r} would not pass"
    assert len(bads) >= 2, f"{iid}: needs >=2 bad answers"
    for b in bads:
        for g in alternatives:
            assert _norm(b, strip_punct) != _norm(g, strip_punct), f"{iid}: bad answer {b!r} would pass"
    for g in alternatives:
        assert g, f"{iid}: empty alternative"
    ITEMS.append({"id": iid, "category": "extraction", "prompt": prompt, "max_tokens": MAX_TOKENS})
    ANSWERS.append({
        "id": iid, "category": "extraction", "gold": gold,
        "check": {"kind": "exact", "alternatives": alternatives, "strip_punct": strip_punct},
        "validation": {"good": good, "bad": bads},
    })


def num_item(iid, passage, question, gold_int, bads, no_number_bad, unit=None):
    """A numeric item: gold is an exact integer, tol_abs = 0, Answer: line required.

    unit: trailing unit word accepted by the scorer's unit stripping (e.g. " days").
    """
    assert isinstance(gold_int, int)
    assert any(ch.isdigit() for ch in str(gold_int))
    assert not any(ch.isdigit() for ch in no_number_bad), f"{iid}: 'no number' bad contains a digit"
    prompt = passage + "\n\n" + question + "\n" + ANSWER_LINE
    if unit:
        good2 = "Answer: {:,}{}".format(gold_int, unit)
    else:
        good2 = "Worked out step by step, the value is {:,}.\nAnswer: {:,}".format(gold_int, gold_int)
    good = ["Answer: %d" % gold_int, good2]
    assert len(set(good)) == 2, f"{iid}: the two good phrasings are not distinct"
    for b in bads:
        assert isinstance(b, int) and b != gold_int, f"{iid}: numeric bad must differ from gold"
    ITEMS.append({"id": iid, "category": "extraction", "prompt": prompt, "max_tokens": MAX_TOKENS})
    ANSWERS.append({
        "id": iid, "category": "extraction", "gold": str(gold_int),
        "check": {"kind": "numeric", "tol_abs": 0, "tol_rel": 0},
        "validation": {"good": good, "bad": ["Answer: %d" % b for b in bads] + [no_number_bad]},
    })


# ---------------------------------------------------------------------------
# ext-01 .. ext-12: passage extraction
# ---------------------------------------------------------------------------

def build_text_items():
    text_item(
        "ext-01",
        "Invoice INV-2087 lists Halcyon Freight & Sons as the company that issued it. "
        "The invoice was prepared by clerk Marla Estevez at the Riverton depot on 2026-02-11. "
        "The customer of record, Northlake Paper Mill, must pay by 2026-03-25. "
        "The goods themselves were carried by Dunmore Haulage.",
        "Which company issued invoice INV-2087? "
        "Reply with exactly one line containing only the company name, exactly as written in the passage.",
        "Halcyon Freight & Sons", True,
        ["Northlake Paper Mill", "Dunmore Haulage", "Marla Estevez"],
    )
    text_item(
        "ext-02",
        "The borough received the building permit application for the Fenwick Depot on 2025-11-04. "
        "A required environmental review was completed on 2025-12-02. "
        "The permit was granted on 2026-01-19 and carries an expiry date of 2027-01-19. "
        "Work on site actually began on 2026-02-10.",
        "On which date was the building permit granted? "
        'Give the date in the form YYYY-MM-DD, on a single line by itself with nothing else on it.',
        "2026-01-19", False,
        ["2027-01-19", "2025-11-04", "2026-02-10"],
    )
    text_item(
        "ext-03",
        "A depot received a shipment of 15 crates, and each crate holds 12 vials. "
        "The manifest promised 180 vials in total. "
        "On arrival the clerk counted 174 vials and filed a discrepancy report. "
        "The report noted that an earlier shipment to the same depot had contained 9 crates.",
        "How many vials did the clerk count on arrival? "
        "Reply with exactly one line containing only the number.",
        "174", True,
        ["180", "15", "12"],
    )
    text_item(
        "ext-04",
        "Quote QT-3391 covers rewiring of the Aldercroft hall. "
        "The materials subtotal is EUR 985.00 and the labour charge is EUR 219.50. "
        "No discount was applied, so the discount line reads EUR 0.00. "
        "The quoted total of EUR 1,204.50 excludes VAT, which appears on a separate line of its own.",
        "What is the quoted total? "
        "Reply with exactly one line giving the amount exactly as written in the passage, including the currency code.",
        "EUR 1,204.50", False,
        ["EUR 985.00", "EUR 219.50", "1,204.50"],
    )
    text_item(
        "ext-05",
        "Build notes for the Kestrel Relay software: the defect first appeared in release 3.9.0. "
        "A temporary patch was published as 3.9.7-beta. "
        "The permanent fix shipped in release 3.9.12. "
        "The next release, 4.0.0-rc1, also contains the fix.",
        "Which release first contained the permanent fix? "
        "Reply with exactly one line containing only the version string.",
        "3.9.12", False,
        ["3.9.7-beta", "4.0.0-rc1", "3.9.0"],
    )
    text_item(
        "ext-06",
        "The gateway log records warning code W2210 at 02:11, followed by error code E4021 when the uplink dropped at 02:14. "
        "The technician's ticket repeats warning code W2210 twice and points to runbook section 4.2. "
        "The uplink was restored at 03:05 without further messages.",
        "What error code was logged when the uplink dropped? "
        "Reply with exactly one line containing only the error code.",
        "E4021", True,
        ["W2210", "E4012", "4.2"],
    )
    text_item(
        "ext-07",
        "The shortlist names, in order, the firms Bellwether Ceramics, Orchard Loom, and Tidewater Glass. "
        "Orchard Loom withdrew from consideration on 2026-05-06. "
        "The contract was later awarded to Bellwether Ceramics, with Tidewater Glass named as backup.",
        "Which firm was listed second on the original shortlist, before any withdrawals? "
        "Reply with exactly one line containing only the firm name, exactly as written in the passage.",
        "Orchard Loom", True,
        ["Bellwether Ceramics", "Tidewater Glass"],
    )
    text_item(
        "ext-08",
        "The archive recording of the Vellum Concert runs for 165 minutes in total. "
        "The concert performance itself occupies 120 minutes of that recording. "
        "It is preceded by a 25-minute organ prelude and followed by a 20-minute audience call-in. "
        "A 3-minute test tone was removed before the recording was archived.",
        "For how many minutes does the archive recording run in total? "
        "Reply with exactly one line containing only the number of minutes.",
        "165", False,
        ["120", "25", "20"],
    )
    text_item(
        "ext-09",
        "Minutes of the Tidewell Library board meeting: the chair, Anni Rukaj, opened the meeting at 18:00. "
        "The minutes were recorded by Ferris Odum, who has replaced the previous recorder, Dana Pike. "
        "Anni Rukaj scheduled the next meeting for 2026-09-01 at the Fenwick branch.",
        "Who recorded the minutes of this meeting? "
        "Reply with exactly one line containing only the person's full name, exactly as written in the passage.",
        "Ferris Odum", True,
        ["Dana Pike", "Anni Rukaj"],
    )
    text_item(
        "ext-10",
        "The service bulletin states that bearing part BX-77410 was superseded by part BX-77411 on 2026-04-02. "
        "The older gasket, part GK-77410, is unchanged. "
        "Retrofit kits are ordered under kit number RK-114, and the bulletin itself is numbered SB-2026-17.",
        "Which bearing part number was superseded, that is, the old part number? "
        "Reply with exactly one line containing only the part number, exactly as written in the passage.",
        "BX-77410", False,
        ["BX-77411", "GK-77410"],
    )
    text_item(
        "ext-11",
        "Yeast culture Y-9 is stored at 4 degrees Celsius for 12 hours before pitching. "
        "The fermentation chamber then holds the culture at 21 degrees Celsius for 60 hours. "
        "The starter was activated at 27 degrees Celsius the previous evening, and the cold room is set to 2 degrees Celsius.",
        "At what temperature is yeast culture Y-9 stored before pitching? "
        "Reply with exactly one line giving the temperature together with its unit, exactly as written in the passage.",
        "4 degrees Celsius", True,
        ["21 degrees Celsius", "27 degrees Celsius", "2 degrees Celsius"],
    )
    text_item(
        "ext-12",
        "Ticket T-8841 has a coupon worth 15 percent off the base fare. "
        "GST of 8 percent is added after the coupon is applied. "
        "A loyalty surcharge of 2 percent applies only to reissued tickets. "
        "The base fare is 110 dollars, and a booking service fee of 5 dollars is charged separately.",
        "What percentage discount does the coupon give off the base fare? "
        "Reply with exactly one line in the form <number> percent, with nothing else on it.",
        "15 percent", False,
        ["8 percent", "2 percent", "110 percent"],
    )


# ---------------------------------------------------------------------------
# ext-13 .. ext-20: calendar / clock
# ---------------------------------------------------------------------------

def build_calendar_items():
    # ext-13: weekday of a given date (exact, weekday name)
    d13 = check_ord(date(2027, 3, 14))
    wd13 = weekday_name(d13)
    wrong_wd13 = [WEEKDAYS[(d13.weekday() + 1) % 7], WEEKDAYS[(d13.weekday() - 1) % 7]]
    text_item(
        "ext-13",
        "Consider the single date 2027-03-14.",
        "On which day of the week did 2027-03-14 fall? "
        "Reply with exactly one line containing only the weekday name in English.",
        wd13, True,
        wrong_wd13, verbatim=False,
    )

    # ext-14: days between two dates (numeric; counting rule stated)
    a14, b14 = check_ord(date(2026, 1, 5)), check_ord(date(2026, 12, 24))
    n14 = days_between(a14, b14)
    assert n14 == days_between(date(2026, 1, 5), date(2026, 12, 23)) + 1  # off-by-one guard
    num_item(
        "ext-14",
        "A rota runs from 2026-01-05 to 2026-12-24. Count the days that pass between these two dates "
        "by counting the second date but not the first, as the difference of the two dates would.",
        "How many days is that? Reply with the number of days.",
        n14,
        [n14 - 1, n14 + 1],
        "The rota does not state its length, so no number of days can be worked out from the information given.",
        unit=" days",
    )

    # ext-15: date N days after (exact, ISO date)
    a15 = check_ord(date(2028, 1, 15))
    r15 = shift(a15, 60)
    assert days_between(a15, r15) == 60
    wrong15 = [shift(r15, 1).isoformat(), shift(r15, -1).isoformat(), shift(r15, 30).isoformat()]
    text_item(
        "ext-15",
        "A maintenance window on the Ferrolink pipeline opens on 2028-01-15. "
        "A follow-up inspection is scheduled for exactly 60 days after the opening date.",
        "On what date is the follow-up inspection? "
        "Give the date in the form YYYY-MM-DD, on a single line by itself with nothing else on it.",
        r15.isoformat(), False,
        wrong15, verbatim=False,
    )

    # ext-16: date N days before (exact, ISO date; crosses a year boundary)
    a16 = check_ord(date(2026, 3, 1))
    r16 = shift(a16, -90)
    assert days_between(r16, a16) == 90
    wrong16 = [shift(r16, 1).isoformat(), shift(r16, -1).isoformat(), shift(a16, 90).isoformat()]
    text_item(
        "ext-16",
        "The lighthouse keeper left the post on 2026-03-01. "
        "Her logbook's final routine entry was written exactly 90 days before that departure.",
        "On what date was that final routine entry written? "
        "Give the date in the form YYYY-MM-DD, on a single line by itself with nothing else on it.",
        r16.isoformat(), False,
        wrong16, verbatim=False,
    )

    # ext-17: ISO week number (numeric; week definition spelled out)
    d17 = check_ord(date(2027, 2, 28))
    w17 = iso_week(d17)
    num_item(
        "ext-17",
        "Use the ISO-8601 week numbering defined as follows: weeks start on Monday, and week 1 of a year "
        "is the week that contains that year's first Thursday.",
        "What is the ISO-8601 week number of the date 2027-02-28? Reply with the week number only.",
        w17,
        [w17 + 1, w17 - 1],
        "Week numbering conventions differ between calendars, so a single number cannot be given here.",
    )

    # ext-18: last Friday of a month/year (exact, ISO date)
    lf18 = last_weekday_of_month(2027, 9, 4)          # Friday = 4
    assert lf18.month == 9 and lf18.weekday() == 4 and (lf18 + timedelta(days=7)).month == 10
    wrong18 = [
        (lf18 - timedelta(days=7)).isoformat(),       # the Friday before
        date(2027, 9, 30).isoformat(),                # last day of the month, wrong weekday
        check_ord(date(2027, 11, 9)).isoformat(),     # day/month transposed
    ]
    text_item(
        "ext-18",
        "In the fictional county of Marn, the harvest fair is always held on the last Friday of September.",
        "On what date is the last Friday of September 2027? "
        "Give the date in the form YYYY-MM-DD, on a single line by itself with nothing else on it.",
        lf18.isoformat(), False,
        wrong18, verbatim=False,
    )

    # ext-19: UTC -> fixed-offset local time (exact, HH:MM)
    utc19 = (9, 20)
    loc19 = add_fixed_offset(utc19[0], utc19[1], +1, 5, 45)          # UTC+5:45
    wrong19 = [
        add_fixed_offset(utc19[0], utc19[1], -1, 5, 45),             # offset applied the wrong way
        add_fixed_offset(utc19[0], utc19[1], +1, 5, 0),              # the :45 minutes forgotten
        "%02d:%02d" % utc19,                                         # left unchanged
    ]
    assert loc19 not in wrong19
    text_item(
        "ext-19",
        "The relay station on Kesh Island keeps its clocks at a fixed offset of UTC+5:45 all year, "
        "with no daylight-saving changes. A transmission was logged in the central archive at 09:20 UTC.",
        "What time was it on Kesh Island at that moment? "
        "Give the local time in 24-hour notation as HH:MM with leading zeros, on a single line by itself.",
        loc19, False,
        wrong19, verbatim=False,
    )

    # ext-20: fixed-offset local time -> UTC (exact, HH:MM)
    loc20 = (3, 40)
    utc20 = add_fixed_offset(loc20[0], loc20[1], +1, 8, 0)           # station is UTC-8, so UTC = local + 8
    wrong20 = [
        add_fixed_offset(loc20[0], loc20[1], -1, 8, 0),              # offset applied the wrong way
        "%02d:%02d" % loc20,                                         # left unchanged
        "%s:%s" % (utc20[:2], utc20[3:][::-1]),                      # 40 misread as 04 minutes
    ]
    assert utc20 not in wrong20
    text_item(
        "ext-20",
        "Docking clocks on Varda Station run at a fixed offset of UTC-8:00 year-round. "
        "The station log shows an undocking at 03:40 station time.",
        "What is the corresponding UTC time on the same day? "
        "Give it in 24-hour notation as HH:MM with leading zeros, on a single line by itself.",
        utc20, False,
        wrong20, verbatim=False,
    )


# ---------------------------------------------------------------------------
# Emit
# ---------------------------------------------------------------------------

def main():
    build_text_items()
    build_calendar_items()

    assert len(ITEMS) == 20 and len(ANSWERS) == 20, f"expected 20 items, got {len(ITEMS)}/{len(ANSWERS)}"
    want_ids = ["ext-%02d" % i for i in range(1, 21)]
    assert [it["id"] for it in ITEMS] == want_ids
    assert [an["id"] for an in ANSWERS] == want_ids
    for it, an in zip(ITEMS, ANSWERS):
        assert it["category"] == "extraction" and an["category"] == "extraction"
        assert it["max_tokens"] == MAX_TOKENS
        if an["check"]["kind"] == "numeric":
            assert ANSWER_LINE in it["prompt"], f"{it['id']}: numeric item missing the Answer: line"
            assert an["check"]["tol_abs"] == 0
        else:
            assert an["check"]["kind"] == "exact"
            assert an["gold"] in an["check"]["alternatives"]

    os.makedirs(PARTS, exist_ok=True)
    for path, records in (
        (os.path.join(PARTS, "extraction.items.jsonl"), ITEMS),
        (os.path.join(PARTS, "extraction.answers.jsonl"), ANSWERS),
    ):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    kinds = {}
    for an in ANSWERS:
        kinds[an["check"]["kind"]] = kinds.get(an["check"]["kind"], 0) + 1
    print("wrote %d items: %s" % (len(ITEMS), ", ".join("%s=%d" % kv for kv in sorted(kinds.items()))))
    for an in ANSWERS:
        print("  %s  gold=%s" % (an["id"], an["gold"]))


if __name__ == "__main__":
    main()
