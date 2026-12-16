#!/usr/bin/env python3
"""Deterministically generate the reasoning part of the scored bench corpus.

Run from the bench-corpus directory:

    python3 build_reasoning.py

Writes parts/reasoning.items.jsonl and parts/reasoning.answers.jsonl.

Every gold value is computed exactly (fractions.Fraction; datetime for clock
arithmetic) and verified twice: once by direct computation and once by an
independent formulation.  Any disagreement aborts the build loudly.
Stdlib only, no clock, no randomness: two runs produce byte-identical files.
"""

import json
import os
from datetime import datetime, timedelta
from fractions import Fraction as Fr

INSTRUCTION = 'End your reply with a single line of the form "Answer: <number>".'

MALFORMED_ENDINGS = [
    "The information given is not enough to pin down the value, so no answer can be computed.",
    "Sorry, this one cannot be worked out without additional information.",
    "There is no determinate result here; more data would be required first.",
    "I cannot turn the stated facts into a number, so I have no result to report.",
]


def rnd_half_up(fr, dp):
    """Round a positive Fraction/int to dp decimal places, half-up. Return the scaled int."""
    scaled = Fr(fr) * 10 ** dp
    q, r = divmod(scaled.numerator, scaled.denominator)
    assert 2 * r != scaled.denominator, f"ambiguous half-way rounding: {fr} at {dp} dp"
    return q + (1 if 2 * r > scaled.denominator else 0)


def fmt(fr, dp):
    """Decimal string of fr rounded half-up to dp places (dp=0 -> plain integer)."""
    n = rnd_half_up(fr, dp)
    if dp == 0:
        return str(n)
    s = str(n).zfill(dp + 1)
    return s[:-dp] + "." + s[-dp:]


def commas(s):
    """Insert thousands separators into a plain decimal string."""
    ip, _, fp = s.partition(".")
    out = ""
    for i, ch in enumerate(reversed(ip)):
        if i and i % 3 == 0:
            out = "," + out
        out = ch + out
    return out + ("." + fp if fp else "")


def mk(iid, family, statement, question, rounding, exact, alt, dp, wrongs,
       steps, money=False, pct=False, unit=None, exact_int=False):
    """Assemble one item + answer record after double-verifying the gold."""
    assert exact == alt, f"{iid}: independent computations disagree: {exact} != {alt}"
    if exact_int:
        assert exact.denominator == 1, f"{iid}: claimed exact integer, got {exact}"
    tol_abs = 0 if dp == 0 else 0.005
    gold = int(exact) if dp == 0 else fmt(exact, dp)
    gold_val = Fr(gold) if isinstance(gold, str) else Fr(gold)
    plain = fmt(exact, dp)

    good = [f"Answer: {plain}"]
    good.append("\n".join(steps + [f"Answer: {plain}"]))
    if money:
        good.append(f"Answer: ${commas(plain)}")
    elif pct:
        good.append(f"Answer: {plain}%")
    elif unit:
        disp = commas(plain) if exact >= 1000 else plain
        good.append(f"Answer: {disp} {unit}")

    assert len(wrongs) == 2, f"{iid}: needs two wrong values"
    bads = []
    for w, wdp in wrongs:
        disp = fmt(w, wdp)
        assert abs(Fr(disp) - gold_val) > tol_abs, \
            f"{iid}: 'wrong' answer {disp} is not actually wrong (gold {gold})"
        bads.append(f"Answer: {disp}")
    malformed = MALFORMED_ENDINGS[int(iid[-2:]) % len(MALFORMED_ENDINGS)]
    assert not any(c.isdigit() for c in malformed), f"{iid}: malformed text has digits"
    bads.append(malformed)
    w1, w1dp = wrongs[0]
    w2, w2dp = wrongs[1]
    bads.append(f"Answer: intermediate {fmt(w1, w1dp)}, final {fmt(w2, w2dp)}")

    prompt = f"{statement}\n\n{question} {rounding}\n{INSTRUCTION}"
    assert prompt.endswith("\n" + INSTRUCTION)

    item = {"id": iid, "category": "reasoning", "prompt": prompt, "max_tokens": 384}
    ans = {
        "id": iid,
        "category": "reasoning",
        "gold": gold,
        "check": {"kind": "numeric", "tol_abs": tol_abs, "tol_rel": 0},
        "validation": {"good": good, "bad": bads},
    }
    return (item, ans)


def build_records():
    recs = []

    # ------------------------------------------------------------------
    # Multi-step arithmetic (12): rsn-01 .. rsn-12
    # ------------------------------------------------------------------

    # rsn-01: compound interest, quarterly compounding.
    P, r, m, yrs = Fr(12500), Fr(48, 1000), 4, 6
    v = P * (1 + r / m) ** (m * yrs)
    acc = P
    for _ in range(m * yrs):
        acc *= 1 + r / m
    recs.append(mk(
        "rsn-01", "arithmetic",
        "A bank account is opened with a principal of 12500 dollars at an "
        "annual interest rate of 4.8 percent, compounded quarterly. No "
        "deposits or withdrawals are made for 6 years.",
        "What is the balance at the end of the 6 years, in dollars?",
        "Round to 2 decimal places.",
        v, acc, 2,
        [(P * (1 + r) ** yrs, 2), (P * (1 + r * yrs), 2)],
        ["Quarterly rate: 4.8 / 4 = 1.2 percent; number of quarters: 6 * 4 = 24",
         f"Balance = 12500 * 1.012^24 = {fmt(v, 4)}"],
        money=True))

    # rsn-02: compound interest, monthly; asked for the interest only.
    P2, r2 = Fr(8000), Fr(6, 100)
    v = P2 * ((1 + r2 / 12) ** 36 - 1)
    acc = P2
    for _ in range(36):
        acc *= 1 + r2 / 12
    v2 = acc - P2
    recs.append(mk(
        "rsn-02", "arithmetic",
        "An account is opened with 8000 dollars at 6 percent per year, "
        "compounded monthly. It is left untouched for exactly 3 years.",
        "How much interest, in dollars, has the account earned after the "
        "3 years?",
        "Round to 2 decimal places.",
        v, v2, 2,
        [(acc, 2), (P2 * r2 * 3, 2)],
        ["Monthly rate: 6 / 12 = 0.5 percent; number of months: 3 * 12 = 36",
         f"Amount after 36 months = {fmt(acc, 4)}; interest = amount - 8000"],
        money=True))

    # rsn-03: growth then decline chain (compound), nearest whole number.
    pop = Fr(48000)
    v = pop * Fr(103, 100) ** 5 * Fr(39, 40) ** 3
    acc = pop
    for _ in range(5):
        acc *= Fr(103, 100)
    for _ in range(3):
        acc *= Fr(39, 40)
    recs.append(mk(
        "rsn-03", "arithmetic",
        "A town has 48000 residents at the start of year 1. At the end of "
        "each of years 1 through 5 the population grows by exactly 3 percent "
        "of the population at the start of that year. At the end of each of "
        "years 6 through 8 it shrinks by exactly 2.5 percent of the "
        "population at the start of that year.",
        "What is the population at the end of year 8?",
        "Round to the nearest whole number.",
        v, acc, 0,
        [(pop * (1 + Fr(3, 100) * 5 - Fr(25, 1000) * 3), 0),
         (pop * Fr(103, 100) ** 5, 0)],
        ["Years 1-5: multiply by 1.03 each year; years 6-8: multiply by 0.975 each year",
         f"48000 * 1.03^5 * 0.975^3 = {fmt(v, 3)}"]))

    # rsn-04: discount, coupon, tax, untaxed shipping.
    base = Fr(24999, 100)
    net = base * Fr(85, 100) - 20
    v = net * Fr(10825, 10000) + Fr(799, 100)
    tax_amount = net * Fr(825, 10000)
    v2 = net + tax_amount + Fr(799, 100)
    recs.append(mk(
        "rsn-04", "arithmetic",
        "A jacket costs 249.99 dollars. A store discount of 15 percent is "
        "applied to that price. After the discount, a manufacturer coupon "
        "subtracts a further 20 dollars. A sales tax of 8.25 percent is then "
        "applied to the price after discount and coupon. Finally a flat "
        "shipping charge of 7.99 dollars is added, and shipping is not taxed.",
        "What is the total cost in dollars?",
        "Round to 2 decimal places.",
        v, v2, 2,
        [(base * Fr(85, 100) * Fr(10825, 10000) + Fr(799, 100), 2),
         ((net + Fr(799, 100)) * Fr(10825, 10000), 2)],
        ["Discounted price: 249.99 * 0.85 = 212.4915; after coupon: 192.4915",
         f"Tax: 192.4915 * 0.0825 = {fmt(tax_amount, 4)}; then add shipping 7.99"],
        money=True))

    # rsn-05: tiered discount.
    bill = Fr(346)
    v = bill - (Fr(200) * Fr(10, 100) + (bill - 200) * Fr(25, 100))
    v2 = 200 * Fr(90, 100) + (bill - 200) * Fr(75, 100)
    recs.append(mk(
        "rsn-05", "arithmetic",
        "A shop promotion gives 10 percent off the portion of a pre-tax bill "
        "up to 200 dollars, and 25 percent off the portion of the bill above "
        "200 dollars. A cart's pre-tax bill is 346.00 dollars.",
        "What is the amount paid after the discount, in dollars?",
        "Round to 2 decimal places.",
        v, v2, 2,
        [(bill * Fr(75, 100), 2), (bill * Fr(90, 100), 2)],
        ["Discount: 10 percent of the first 200 = 20 dollars",
         f"Discount on the remaining 146: 146 * 0.25 = 36.5 dollars; paid = 346 - 56.5"],
        money=True))

    # rsn-06: raise then cut (percent of the new base).
    s = Fr(52400)
    v = s * Fr(1065, 1000) * Fr(97, 100)
    raise_amt = s * Fr(65, 1000)
    cut_amt = (s + raise_amt) * Fr(3, 100)
    v2 = s + raise_amt - cut_amt
    recs.append(mk(
        "rsn-06", "arithmetic",
        "An analyst earns 52400 dollars per year. Her salary is raised by "
        "6.5 percent, and six months later it is cut by 3 percent of her "
        "new, raised salary.",
        "What is her salary in dollars after the cut?",
        "Round to 2 decimal places.",
        v, v2, 2,
        [(s + raise_amt - s * Fr(3, 100), 2), (s * Fr(965, 1000), 2)],
        [f"Raise: 52400 * 0.065 = {fmt(raise_amt, 2)} dollars; raised salary: {fmt(s + raise_amt, 2)}",
         f"Cut: 3 percent of the raised salary = {fmt(cut_amt, 4)} dollars"],
        money=True))

    # rsn-07: unit conversion with stated factors.
    yards = 5 * 1760 + 742 + 3 * 220
    m_per_yd = Fr(9144, 10000)
    v = yards * m_per_yd
    v2 = 5 * 1760 * m_per_yd + 742 * m_per_yd + 3 * 220 * m_per_yd
    recs.append(mk(
        "rsn-07", "arithmetic",
        "A survey line measures 5 miles plus 742 yards plus 3 furlongs. Use "
        "exactly these conversion factors: 1 mile = 1760 yards, "
        "1 furlong = 220 yards, 1 yard = 0.9144 meters.",
        "What is the length of the line in meters?",
        "Round to 1 decimal place.",
        v, v2, 1,
        [((5 * 1760 + 742) * m_per_yd + 3 * 220, 1),
         ((5 * 1760 + 3 * 220) * m_per_yd, 1)],
        ["Length in yards: 5 * 1760 + 742 + 3 * 220 = 10202 yards",
         f"In meters: 10202 * 0.9144 = {fmt(v, 4)}"],
        unit="meters"))

    # rsn-08: recipe scaling with a stated factor; exact integer.
    cups = Fr(11, 4)
    v = cups * Fr(10, 4) * 240
    v2 = cups * 240 * Fr(10, 4)
    recs.append(mk(
        "rsn-08", "arithmetic",
        "A pancake recipe for 4 servings uses 2 3/4 cups of milk. Take "
        "1 cup = 240 milliliters exactly.",
        "Scaling the recipe proportionally, how many milliliters of milk are "
        "needed for 10 servings?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(cups * 240, 0), (cups * Fr(10, 4) * 250, 0)],
        ["Per serving: 2.75 / 4 = 0.6875 cups of milk",
         "For 10 servings: 6.875 cups; 6.875 * 240 milliliters per cup"],
        unit="mL", exact_int=True))

    # rsn-09: data-rate conversion; exact integer.
    v = Fr(250 * 3600, 1000)
    v2 = Fr(250, 1000) * 3600
    recs.append(mk(
        "rsn-09", "arithmetic",
        "A storage device writes data at a constant 250 megabytes per second. "
        "Use 1 gigabyte = 1000 megabytes exactly.",
        "How many gigabytes does it write in one hour?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(250 * 3600, 1024), 0), (Fr(250 * 60), 0)],
        ["One hour = 3600 seconds; megabytes written: 250 * 3600 = 900000 MB",
         "Convert: 900000 / 1000 gigabytes"],
        unit="GB", exact_int=True))

    # rsn-10: average with the highest score removed.
    v = 7 * Fr(169, 2) - 6 * 82
    v2 = 82 + (7 * Fr(169, 2) - 7 * 82) / (7 - 6)
    recs.append(mk(
        "rsn-10", "arithmetic",
        "A student has 7 quiz scores whose average is exactly 84.5. When the "
        "single highest score is dropped, the average of the remaining 6 "
        "scores is exactly 82.0.",
        "What was the dropped highest score?",
        "Round to 1 decimal place.",
        v, v2, 1,
        [(6 * 82 - 7 * Fr(169, 2), 1), (99, 1)],
        ["Sum of all 7 scores: 7 * 84.5 = 591.5",
         "Sum of the 6 kept scores: 6 * 82.0 = 492.0; highest = 591.5 - 492.0"],
        unit="points"))

    # rsn-11: average with two students removed; sum of the removed scores.
    v = 12 * Fr(305, 4) - 10 * Fr(151, 2)
    v2 = 2 * Fr(305, 4) + 10 * (Fr(305, 4) - Fr(151, 2))
    recs.append(mk(
        "rsn-11", "arithmetic",
        "The average test score of 12 students is exactly 76.25. Two students "
        "leave the class, and the average score of the remaining 10 students "
        "is exactly 75.50.",
        "What is the sum of the two students' scores?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(12 * Fr(305, 4) - 11 * Fr(151, 2), 1), (v / 2, 0)],
        ["Total of all 12: 12 * 76.25 = 915",
         "Total of the remaining 10: 10 * 75.50 = 755; removed sum = 915 - 755"],
        unit="points", exact_int=True))

    # rsn-12: double-weighted final exam.
    need_total = 80 * 7
    v = Fr(need_total - 74 * 5, 2)
    found = None
    for x in range(0, 301):
        if Fr(74 * 5 + 2 * x, 7) == 80:
            found = x
            break
    recs.append(mk(
        "rsn-12", "arithmetic",
        "A student's average score on 5 exams so far is exactly 74.0. The "
        "final exam counts double: its score is counted twice when averaging "
        "over the 7 score units.",
        "What score on the final exam gives an overall average of exactly "
        "80.0 over the 7 score units?",
        "The result is exact; give it as a whole number.",
        v, Fr(found), 0,
        [(80 * 6 - 74 * 5, 0), (need_total - 74 * 5, 0)],
        ["Needed total over 7 score units: 80 * 7 = 560",
         "Already earned: 5 * 74 = 370; the double-counted final must supply 190 over 2 units"],
        unit="points", exact_int=True))

    # ------------------------------------------------------------------
    # Rate / work / pipes (8): rsn-13 .. rsn-20
    # ------------------------------------------------------------------

    # rsn-13: two pumps together.
    v = 1 / (Fr(1, 10) + Fr(1, 15))
    v2 = Fr(10 * 15, 10 + 15)
    recs.append(mk(
        "rsn-13", "work",
        "Pump A fills a reservoir in 10 hours working alone; pump B fills "
        "the same reservoir in 15 hours working alone.",
        "Working together at their constant rates, how many hours do the two "
        "pumps take to fill the reservoir?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(25, 2), 1), (Fr(25), 0)],
        ["Rates: A fills 1/10 of the reservoir per hour, B fills 1/15 per hour",
         "Together: 1/10 + 1/15 = 1/6 of the reservoir per hour"],
        unit="hours", exact_int=True))

    # rsn-14: two inlet pipes and a drain.
    v = 1 / (Fr(1, 6) + Fr(1, 12) - Fr(1, 24))
    v2 = Fr(360) / (Fr(360, 6) + Fr(360, 12) - Fr(360, 24))
    recs.append(mk(
        "rsn-14", "work",
        "Pipe A fills an empty tank in 6 minutes, pipe B fills the same tank "
        "in 12 minutes, and a drain C empties a full tank in 24 minutes. The "
        "tank starts empty and all three are opened at the same time.",
        "How many minutes does it take for the tank to become full?",
        "Round to 1 decimal place.",
        v, v2, 1,
        [(1 / (Fr(1, 6) + Fr(1, 12)), 1), (1 / (Fr(1, 6) + Fr(1, 12) + Fr(1, 24)), 1)],
        ["Take a 360-liter tank: A adds 60 L/min, B adds 30 L/min, C drains 15 L/min",
         "Net inflow 75 L/min; full time = 360 / 75 minutes"],
        unit="minutes"))

    # rsn-15: pair time and one solo time; find the other solo time.
    v = 1 / (Fr(1, 8) - Fr(1, 12))
    v2 = 8 / (1 - Fr(8, 12))
    recs.append(mk(
        "rsn-15", "work",
        "Workers A and B together finish a job in 8 days. Worker A alone "
        "would finish the same job in 12 days.",
        "How many days would worker B alone take to finish the job?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(12) - 8, 0), (Fr(12) + 8, 0)],
        ["In 8 days A alone does 8/12 = 2/3 of the job, so B does the other 1/3",
         "B needs 8 days for 1/3 of the job, i.e. 8 * 3 days for the whole job"],
        unit="days", exact_int=True))

    # rsn-16: two pipes with given liter rates; A's contribution.
    v = Fr(360) * Fr(24, 24 + 36)
    v2 = Fr(24) * (Fr(360) / (24 + 36))
    recs.append(mk(
        "rsn-16", "work",
        "An empty 360-liter tank is filled by two open pipes at once: pipe A "
        "delivers 24 liters per minute and pipe B delivers 36 liters per "
        "minute, both at constant rates.",
        "How many liters does pipe A deliver by the time the tank is full?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(360) * Fr(36, 24 + 36), 0), (Fr(360), 0)],
        ["Combined rate: 24 + 36 = 60 liters per minute; full time: 360 / 60 = 6 minutes",
         "Pipe A: 24 * 6 liters"],
        unit="liters", exact_int=True))

    # rsn-17: inverse proportion (worker-days).
    v = Fr(6 * 15, 10)
    found = None
    for d in range(1, 400):
        if 10 * d == 6 * 15:
            found = Fr(d)
            break
    recs.append(mk(
        "rsn-17", "work",
        "Six workers, each working at the same constant pace, finish a job "
        "in 15 days.",
        "At the same pace, how many days do 10 workers take to finish the "
        "same job?",
        "The result is exact; give it as a whole number.",
        v, found, 0,
        [(Fr(15 * 10, 6), 0), (Fr(6 + 15 - 10), 0)],
        ["The job takes 6 * 15 = 90 worker-days",
         "With 10 workers: 90 / 10 days"],
        unit="days", exact_int=True))

    # rsn-18: typing rate with a break; clock arithmetic via datetime.
    wps_min = Fr(1250, 60)  # words per minute
    typing = Fr(8000) / wps_min
    start = 9 * 60 + 15
    v = start + typing + 25
    elapsed_seconds = (typing + 25) * 60
    assert elapsed_seconds.denominator == 1
    finish = datetime(2026, 1, 1, 9, 15) + timedelta(seconds=int(elapsed_seconds))
    finish_min = finish.hour * 60 + finish.minute
    recs.append(mk(
        "rsn-18", "work",
        "A writer types at a constant 1250 words per hour. She starts an "
        "8000-word document at 09:15 and works until it is finished, taking "
        "one break of 25 minutes.",
        "How many minutes after midnight on the same day does she finish?",
        "The result is exact; give it as a whole number of minutes.",
        v, Fr(finish_min), 0,
        [(start + typing, 0), (typing + 25, 0)],
        ["Typing time: 8000 / 1250 = 6.4 hours = 384 minutes",
         "Start 09:15 is 555 minutes after midnight; 555 + 384 + 25"],
        unit="minutes", exact_int=True))

    # rsn-19: one pipe closes before the tank is full.
    v = (1 + Fr(3, 18)) / (Fr(1, 12) + Fr(1, 18))
    v2 = (1 - Fr(3, 12)) / (Fr(1, 12) + Fr(1, 18)) + 3
    recs.append(mk(
        "rsn-19", "work",
        "Pipe A fills a tank in 12 minutes and pipe B fills the same tank in "
        "18 minutes, both at constant rates. Both pipes are opened when the "
        "tank is empty, and pipe B is closed exactly 3 minutes before the "
        "tank first becomes full.",
        "How many minutes after the start does the tank become full?",
        "Round to 1 decimal place.",
        v, v2, 1,
        [(1 / (Fr(1, 12) + Fr(1, 18)), 1), ((1 - Fr(3, 12)) / (Fr(1, 12) + Fr(1, 18)), 1)],
        ["For the last 3 minutes only A runs, adding 3/12 = 1/4 of the tank",
         "The first 3/4 is filled by both at 5/36 of the tank per minute"],
        unit="minutes"))

    # rsn-20: three workers, pairwise times; find C alone.
    ab, bc, ac = Fr(1, 6), Fr(1, 8), Fr(1, 12)
    total_rate = (ab + bc + ac) / 2
    v = 1 / (total_rate - ab)
    v2 = 1 / ((ac - ab + bc) / 2)
    recs.append(mk(
        "rsn-20", "work",
        "Working in pairs on the same job: A and B together finish it in 6 "
        "days, B and C together in 8 days, and A and C together in 12 days. "
        "All work rates are constant.",
        "How many days does worker C alone take to finish the job?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(1 / (total_rate - bc), 0), (1 / (total_rate - ac), 1)],
        ["Pair rates: A+B = 1/6, B+C = 1/8, A+C = 1/12 of the job per day",
         "Sum = 2(A+B+C), so A+B+C = 3/16 per day; C = 3/16 - 1/6"],
        unit="days", exact_int=True))

    # ------------------------------------------------------------------
    # Mixture / alligation / ratio splitting (8): rsn-21 .. rsn-28
    # ------------------------------------------------------------------

    # rsn-21: chained ratio split.
    prize = Fr(4290)
    v = prize * Fr(12, 8 + 12 + 15)
    ratio = 1 + Fr(3, 2) + Fr(15, 8)
    a_sh = prize / ratio
    v2 = a_sh * Fr(3, 2)
    recs.append(mk(
        "rsn-21", "mixture",
        "A prize of 4290 dollars is split among three people so that the "
        "shares of A to B are in the ratio 2 : 3 and the shares of B to C "
        "are in the ratio 4 : 5.",
        "How many dollars does B receive?",
        "Round to 2 decimal places.",
        v, v2, 2,
        [(prize * Fr(3, 2 + 3 + 5), 2), (prize * Fr(15, 8 + 12 + 15), 2)],
        ["Chain the ratios: A : B : C = 8 : 12 : 15, which totals 35 parts",
         f"B = 4290 * 12 / 35 = {fmt(v, 4)}"],
        money=True))

    # rsn-22: alligation.
    v = Fr(60) * (Fr(12) - Fr(96, 10)) / (Fr(12) - Fr(84, 10))
    v2 = (Fr(12) * 60 - Fr(96, 10) * 60) / (Fr(12) - Fr(84, 10))
    recs.append(mk(
        "rsn-22", "mixture",
        "A tea blend is made from a tea costing 8.40 dollars per kilogram "
        "and a tea costing 12.00 dollars per kilogram, and the blend is "
        "worth exactly 9.60 dollars per kilogram.",
        "How many kilograms of the cheaper tea are in 60 kilograms of the "
        "blend?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(60) - v, 0), (Fr(30), 0)],
        ["Alligation: cheaper parts = 12.00 - 9.60 = 2.40, dearer parts = 9.60 - 8.40 = 1.20",
         "Cheaper : dearer = 2 : 1, so 60 kg of blend uses 40 kg of the cheaper tea"],
        unit="kilograms", exact_int=True))

    # rsn-23: dilution.
    v = Fr(40) * Fr(15, 100) / Fr(8, 100) - 40
    v2 = (Fr(40) * Fr(15, 100) - Fr(40) * Fr(8, 100)) / Fr(8, 100)
    recs.append(mk(
        "rsn-23", "mixture",
        "A container holds 40 liters of brine that is 15 percent salt by "
        "volume. Pure water is added until the solution is 8 percent salt.",
        "How many liters of water were added?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(40) * Fr(15, 100) / Fr(8, 100), 0), (Fr(40) - 8, 0)],
        ["Salt stays fixed: 40 * 0.15 = 6 liters",
         "Final volume = 6 / 0.08 = 75 liters; added water = 75 - 40"],
        unit="liters", exact_int=True))

    # rsn-24: evaporation.
    v = 300 * Fr(20, 100) / Fr(25, 100)
    v2 = 300 - (300 - 300 * Fr(20, 100) / Fr(25, 100))
    recs.append(mk(
        "rsn-24", "mixture",
        "A pan holds 300 grams of sugar syrup that is 20 percent sugar by "
        "mass. Only water evaporates from the pan, until the remaining "
        "syrup is 25 percent sugar.",
        "What is the mass of the remaining syrup, in grams?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(300 * Fr(25, 100), 0), (300 - 300 * Fr(5, 100), 0)],
        ["Sugar stays fixed: 300 * 0.20 = 60 grams",
         "Final mass = 60 / 0.25 grams"],
        unit="grams", exact_int=True))

    # rsn-25: ratio change after a transfer.
    x = Fr(1920, 6)
    v = 10 * x
    v2 = Fr(240) / (Fr(7, 10) - Fr(5, 8))
    recs.append(mk(
        "rsn-25", "mixture",
        "Two deposit accounts hold money in the ratio 7 : 3. If 240 dollars "
        "is moved from the first account to the second, the ratio of the "
        "first account to the second becomes 5 : 3.",
        "What is the total amount of money in the two accounts, in dollars?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(7 * x, 0), (v + 240, 0)],
        ["Let the accounts hold 7x and 3x dollars: (7x - 240) * 3 = (3x + 240) * 5",
         "That gives 6x = 1920, so x = 320 and the total is 10x"],
        money=True, exact_int=True))

    # rsn-26: alloy composition percentage.
    v = (Fr(6) * Fr(3, 5) + Fr(4) * Fr(4, 5)) * 100 / 10
    v2 = 100 - (Fr(6) * Fr(2, 5) + Fr(4) * Fr(1, 5)) * 100 / 10
    recs.append(mk(
        "rsn-26", "mixture",
        "Brass is an alloy of copper and zinc in the ratio 3 : 2 by mass. "
        "Bronze is an alloy of copper and tin in the ratio 4 : 1 by mass. A "
        "foundry melts 6 kilograms of brass together with 4 kilograms of "
        "bronze.",
        "What percentage of the new alloy's mass is copper?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [((Fr(60, 100) + Fr(80, 100)) / 2 * 100, 0), (100 - v, 0)],
        ["Copper in the brass: 6 * 3/5 = 3.6 kg; copper in the bronze: 4 * 4/5 = 3.2 kg",
         "Total copper 6.8 kg out of 10 kg"],
        pct=True, exact_int=True))

    # rsn-27: weighted blend price.
    v = (3 * Fr(92, 10) + 5 * Fr(64, 10) + 2 * Fr(113, 10)) / 10
    dev = (3 * (Fr(92, 10) - v) + 5 * (Fr(64, 10) - v) + 2 * (Fr(113, 10) - v))
    assert dev == 0
    v2 = v + dev  # deviation-zero check pins the weighted mean
    recs.append(mk(
        "rsn-27", "mixture",
        "A shopkeeper mixes 3 kilograms of nuts costing 9.20 dollars per "
        "kilogram, 5 kilograms costing 6.40 dollars per kilogram, and 2 "
        "kilograms costing 11.30 dollars per kilogram.",
        "What cost price per kilogram, in dollars, of the resulting 10 "
        "kilogram blend must the shopkeeper charge to recover exactly the "
        "purchase cost?",
        "Round to 2 decimal places.",
        v, v2, 2,
        [((Fr(92, 10) + Fr(64, 10) + Fr(113, 10)) / 3, 2), (v * 10, 2)],
        ["Total cost: 3 * 9.20 + 5 * 6.40 + 2 * 11.30 = 82.20 dollars",
         "Per kilogram: 82.20 / 10"],
        money=True))

    # rsn-28: draw-off and refill.
    v = Fr(72) * Fr(1, 4) * Fr(72 - 24, 72) + 24
    v2 = Fr(72) - Fr(72) * Fr(3, 4) * Fr(72 - 24, 72)
    recs.append(mk(
        "rsn-28", "mixture",
        "A 72-liter vessel holds a mixture of milk and water in the ratio "
        "3 : 1. Twenty-four liters of the mixture are drawn off, and the "
        "vessel is then refilled with 24 liters of water.",
        "How many liters of water are in the vessel now?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(72) * Fr(1, 4) + 24, 0), (Fr(72) * Fr(1, 4) * Fr(72 - 24, 72), 0)],
        ["Initially 54 liters of milk and 18 liters of water",
         "Drawing 24 liters removes 2/3 of everything: 12 liters of water remain; refill adds 24"],
        unit="liters", exact_int=True))

    # ------------------------------------------------------------------
    # Motion / distance / time (6): rsn-29 .. rsn-34
    # ------------------------------------------------------------------

    # rsn-29: meeting time, relative speed.
    v = Fr(340, 72 + 96) * 60
    v2 = Fr(340, Fr(72 + 96, 60))  # time = distance / (km per minute)
    recs.append(mk(
        "rsn-29", "motion",
        "Two trains start 340 kilometers apart and head toward each other on "
        "the same track at constant speeds of 72 km/h and 96 km/h.",
        "How many minutes after they start do the two trains meet?",
        "Round to the nearest whole number.",
        v, v2, 0,
        [(Fr(122), 0), (Fr(340, 96 - 72) * 60, 0)],
        ["Closing speed: 72 + 96 = 168 km/h; meeting time = 340 / 168 hours",
         f"In minutes: 340 / 168 * 60 = {fmt(v, 3)}"]))

    # rsn-30: boat and current.
    b_down, b_up = Fr(48) / Fr(24, 10), Fr(48) / 4
    v = (b_down - b_up) / 2
    v2 = Fr(24) / Fr(24, 10) - Fr(24) / 4
    recs.append(mk(
        "rsn-30", "motion",
        "A motorboat travels 48 kilometers downstream in 2.4 hours, and "
        "takes 4 hours to travel the same 48 kilometers upstream.",
        "What is the speed of the current in km/h?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(b_down - b_up, 0), ((b_down + b_up) / 2, 0)],
        ["Downstream speed = 48 / 2.4 = 20 km/h; upstream speed = 48 / 4 = 12 km/h",
         "Current = (20 - 12) / 2 km/h"],
        unit="km/h", exact_int=True))

    # rsn-31: average speed round trip.
    v = Fr(2 * 60 * 40, 60 + 40)
    leg = Fr(120)
    v2 = 2 * leg / (leg / 60 + leg / 40)
    recs.append(mk(
        "rsn-31", "motion",
        "A courier rides a fixed route outbound at a constant 60 km/h and "
        "immediately returns along the same route at a constant 40 km/h.",
        "What is the average speed for the whole round trip, in km/h?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(50), 0), (Fr(100), 0)],
        ["Assume 120 km each way: outbound 2 hours, return 3 hours",
         "Average = 240 km / 5 hours"],
        unit="km/h", exact_int=True))

    # rsn-32: catch-up.
    v = Fr(18 * 30, 54 - 18)
    found = None
    for d in range(1, 240):
        if Fr(54 * d, 60) == Fr(18 * (d + 30), 60):
            found = Fr(d)
            break
    recs.append(mk(
        "rsn-32", "motion",
        "A cyclist leaves a town at 08:00 riding at a constant 18 km/h. A "
        "car leaves the same town at 08:30 driving the same road at a "
        "constant 54 km/h, and later overtakes the cyclist.",
        "How many minutes after the car leaves does it overtake the cyclist?",
        "The result is exact; give it as a whole number.",
        v, found, 0,
        [(Fr(18, 54) * 60, 0), (v + 30, 0)],
        ["Head start by 08:30: 18 km/h * 0.5 h = 9 km",
         "Closing speed: 54 - 18 = 36 km/h; catch-up time = 9 / 36 hours"],
        unit="minutes", exact_int=True))

    # rsn-33: train crossing a platform.
    v = Fr(72, 1) * Fr(1000, 3600) * 36 - 240
    v2 = Fr(72) / Fr(36, 10) * 36 - 240
    recs.append(mk(
        "rsn-33", "motion",
        "A train 240 meters long travels at a constant 72 km/h. It takes "
        "exactly 36 seconds from the moment the front of the train reaches a "
        "platform until the moment the rear of the train leaves the "
        "platform.",
        "What is the length of the platform in meters?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(72) / Fr(36, 10) * 36, 0), (Fr(72) * 36 - 240, 0)],
        ["Speed: 72 km/h = 20 meters per second",
         "Distance covered in 36 seconds = 720 meters = train length + platform length"],
        unit="meters", exact_int=True))

    # rsn-34: walk/run split.
    v = (Fr(126, 10) - Fr(45, 10) * Fr(108, 60)) / (Fr(75, 10) - Fr(45, 10)) * 60
    short = Fr(45, 10) * Fr(108, 60)
    v2 = (Fr(126, 10) - short) / (Fr(30, 10) / 60)
    recs.append(mk(
        "rsn-34", "motion",
        "An athlete covers 12.6 kilometers in 1 hour 48 minutes, walking "
        "part of the way at a constant 4.5 km/h and running the rest at a "
        "constant 7.5 km/h.",
        "How many minutes does the athlete spend running?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(Fr(108) - v, 0), (Fr(108), 0)],
        ["If all 108 minutes were walking at 4.5 km/h: 8.1 km covered",
         "Each running minute instead of walking adds 3 km/h = 0.05 km; shortfall 4.5 km"],
        unit="minutes", exact_int=True))

    # ------------------------------------------------------------------
    # Deterministic sequences (6): rsn-35 .. rsn-40
    # ------------------------------------------------------------------

    # rsn-35: linear recurrence, closed-form check.
    terms = [Fr(3)]
    for _ in range(7):
        terms.append(2 * terms[-1] + 5)
    v = terms[6]
    v2 = Fr(8) * 2 ** 6 - 5
    for i, t in enumerate(terms, start=1):
        assert t == Fr(8) * 2 ** (i - 1) - 5, "rsn-35 closed form mismatch"
    recs.append(mk(
        "rsn-35", "sequence",
        "A sequence is defined by a(1) = 3 and a(n) = 2 * a(n-1) + 5 for "
        "n >= 2.",
        "What is a(7)?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(terms[5], 0), (terms[7], 0)],
        ["Terms: 3, 11, 27, 59, 123, 251, ...",
         "a(7) = 2 * 251 + 5"],
        exact_int=True))

    # rsn-36: constant second differences.
    seq = [Fr(2), Fr(6)]
    d = Fr(4)
    while len(seq) < 7:
        d += 6
        seq.append(seq[-1] + d)
    v = seq[6]
    v2 = 3 * 7 ** 2 - 5 * 7 + 4
    for i, t in enumerate(seq, start=1):
        assert t == 3 * i * i - 5 * i + 4, "rsn-36 closed form mismatch"
    recs.append(mk(
        "rsn-36", "sequence",
        "In a sequence the second differences are constant and equal to 6: "
        "write d(n) = a(n+1) - a(n); then d(n+1) - d(n) = 6 for every n "
        ">= 1. It is given that a(1) = 2 and a(2) = 6.",
        "What is a(7)?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(seq[5], 0), (Fr(38), 0)],
        ["First differences start at 6 - 2 = 4 and grow by 6 each step: 4, 10, 16, 22, 28, 34",
         "a(7) = 2 + 4 + 10 + 16 + 22 + 28 + 34"],
        exact_int=True))

    # rsn-37: alternating operations.
    t = Fr(100)
    for k in range(1, 9):
        t = t / 2 if k % 2 == 1 else t + 7
    v = t
    u = Fr(100)
    for _ in range(4):
        u = u / 2 + 7  # divide-by-2 followed by add-7 is one pair step
    v2 = u
    recs.append(mk(
        "rsn-37", "sequence",
        "The first term of a sequence is 100. Terms are generated by "
        "alternating two operations: to get the next term divide the current "
        "term by 2, and to get the term after that add 7 to the current "
        "term; the pattern then continues divide, add, divide, add, and so "
        "on. The very first operation, applied to the 1st term, is the "
        "division.",
        "What is the 9th term?",
        "Round to 3 decimal places.",
        v, v2, 3,
        [(Fr(99, 8), 3), (Fr(155, 16), 4)],
        ["Pairing the operations: every pair maps t -> t/2 + 7",
         "100 -> 57 -> 35.5 -> 24.75 -> 19.375 over four pair steps"]))

    # rsn-38: two-term recurrence with a characteristic-root check.
    s38 = [Fr(4), Fr(7)]
    for _ in range(6):
        s38.append(s38[-1] + 2 * s38[-2])
    v = s38[7]
    v2 = Fr(11, 6) * 2 ** 8 - Fr(1, 3)
    for i, t in enumerate(s38, start=1):
        assert t == Fr(11, 6) * 2 ** i - Fr(1, 3) * (-1) ** i, "rsn-38 closed form mismatch"
    recs.append(mk(
        "rsn-38", "sequence",
        "A sequence has a(1) = 4, a(2) = 7, and a(n) = a(n-1) + 2 * a(n-2) "
        "for n >= 3.",
        "What is a(8)?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(s38[6], 0), (Fr(606), 0)],
        ["Terms: 4, 7, 15, 29, 59, 117, 235, ...",
         "a(8) = a(7) + 2 * a(6) = 235 + 2 * 117"],
        exact_int=True))

    # rsn-39: closed-form cubic, summed.
    v = sum(n ** 3 - n + 1 for n in range(1, 7))
    v2 = 21 ** 2 - 21 + 6
    recs.append(mk(
        "rsn-39", "sequence",
        "The nth term of a sequence is t(n) = n^3 - n + 1, for n = 1, 2, 3, "
        "and so on.",
        "What is the sum of the first 6 terms?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(21 ** 2, 0), (6 ** 3 - 6 + 1, 0)],
        ["Sum = (sum of n^3) - (sum of n) + (6 ones)",
         "Sum of 1^3..6^3 = 21^2 = 441; sum of 1..6 = 21"],
        exact_int=True))

    # rsn-40: first-difference recurrence with a quadratic closed form.
    s40 = [Fr(5)]
    for n in range(2, 9):
        s40.append(s40[-1] + 3 * n - 2)
    v = s40[7]
    v2 = Fr(3, 2) * 8 ** 2 - Fr(1, 2) * 8 + 4
    for i, t in enumerate(s40, start=1):
        assert t == Fr(3, 2) * i * i - Fr(1, 2) * i + 4, "rsn-40 closed form mismatch"
    recs.append(mk(
        "rsn-40", "sequence",
        "A sequence starts t(1) = 5 and follows t(n) = t(n-1) + 3n - 2 for "
        "n >= 2.",
        "What is t(8)?",
        "The result is exact; give it as a whole number.",
        v, v2, 0,
        [(s40[6], 0), (v - 5, 0)],
        ["Added terms for n = 2..8: 4, 7, 10, 13, 16, 19, 22; their sum is 91",
         "t(8) = 5 + 91"],
        exact_int=True))

    return recs


def main():
    recs = build_records()
    ids = [item["id"] for item, _ in recs]
    assert len(recs) == 40, f"expected 40 items, got {len(recs)}"
    assert ids == [f"rsn-{i:02d}" for i in range(1, 41)], "ids must be rsn-01..rsn-40 in order"
    fams = {}
    for (item, _), fam in zip(recs, ["arithmetic"] * 12 + ["work"] * 8 +
                              ["mixture"] * 8 + ["motion"] * 6 + ["sequence"] * 6):
        fams[fam] = fams.get(fam, 0) + 1
        del item
    assert fams == {"arithmetic": 12, "work": 8, "mixture": 8,
                    "motion": 6, "sequence": 6}, fams

    out_dir = "parts"
    os.makedirs(out_dir, exist_ok=True)
    for name, pick in (("reasoning.items.jsonl", 0), ("reasoning.answers.jsonl", 1)):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for rec in recs:
                fh.write(json.dumps(rec[pick], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
