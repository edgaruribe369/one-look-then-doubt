#!/usr/bin/env python3
"""one-look-then-doubt: when must an agent look at reality instead of at its old notes, and which beliefs in its memory were never checked?

  from one_look import must_look                   the rule "one look, then doubt" for your own agent

  python one_look.py check memory.jsonl            what every belief rests on, and what to look at next
  python one_look.py table                         how many looks it takes, for agents that read k notes
  python one_look.py curve 0 0.1 0.9 1             the same for your own agent: its chance of a wrong conclusion with 0, 1, ..., k wrong notes
  python one_look.py places 0.10 0.00 0.58         does the order of the notes matter? How often one note beats two others if it stands first, in the middle, last
  python one_look.py simulate --looks 0.05         many invented memories that start with one false note
  python one_look.py forecast --looks 0.05 --topics 500 --wrong 0.1 --sessions 100      how many topics will be stuck

The memory is a text file with one note per line:
  {"id": "n7", "topic": "backup time", "says": "noon", "origin": "concluded", "read": ["n1", "n4"]}
  id      any name, used once                      topic   what the note is about
  says    the answer in the note (if it is missing, the text in "note" is compared letter by letter, without case)
  origin  "seen" (the agent looked at reality) or "concluded" (it was derived from other notes)
  read    the notes the agent had in front of it when it wrote this one (leave it out if you don't know)
Lines are in the order in which they were written. No other packages are needed. Python 3.8 or newer."""
import argparse, json, math, random, sys
from collections import Counter, OrderedDict


# ------------------------------------------------------------------ the rule
def must_look(says):
    """One look, then doubt. says: what the notes in the agent's hand say about one topic, for example ["noon", "noon", "midnight"].
    True: look at reality and write down what you see. False: the notes agree, repeat them."""
    return len(says) < 2 or len(set(says)) > 1


def least_looks(k, sessions):
    """What this rule costs for one false first note, if k random notes are read per session: k (1 + 1/(k+1) + ... + 1/sessions) looks and no wrong conclusion.
    No rule does better if a single false note can mislead the reader. With the k newest notes it costs k looks in all."""
    return float(min(k, sessions)) + k * math.fsum(1 / n for n in range(k + 1, sessions + 1))


# ------------------------------------------------------------------ the theory
def majority(k):
    """Chance of a wrong conclusion with j = 0..k wrong notes, if the agent follows the majority. A coin decides a tie."""
    return [0.0 if 2 * j < k else 1.0 if 2 * j > k else 0.5 for j in range(k + 1)]


def reading_curve(F, x):
    """f(x): chance of a wrong conclusion if a share x of the notes is wrong and len(F)-1 notes are read at random."""
    k = len(F) - 1
    if x <= 0:
        return F[0]
    if x >= 1:
        return F[k]
    a, b, c = math.log(x), math.log1p(-x), math.lgamma(k + 1)
    return math.fsum(v * math.exp(c - math.lgamma(j + 1) - math.lgamma(k - j + 1) + j * a + (k - j) * b) for j, v in enumerate(F) if v)


def threshold(F):
    """The smallest share of looks with which a wrong majority can't last: the largest value of 1 - x/f(x) for x between 1/2 and 1.
    Returns this share and the place x."""
    best = lambda x: 1 - x / max(reading_curve(F, x), 1e-300)
    grid = [0.5 + i / 400 for i in range(201)]
    i = max(range(201), key=lambda i: best(grid[i]))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, 200)]
    for _ in range(80):      # golden section: the maximum lies between the two neighbors of the best grid point
        m1, m2 = hi - 0.6180339887498949 * (hi - lo), lo + 0.6180339887498949 * (hi - lo)
        lo, hi = (lo, m2) if best(m1) > best(m2) else (m1, hi)
    x = (lo + hi) / 2
    x = max((x, grid[i]), key=best)
    return max(0.0, best(x)), x


def overruling(k):
    """The threshold if one checked note overrules all concluded ones: a false belief needs a hand without any look."""
    return 1 - (1 - threshold(majority(k))[0]) ** (1 / k)


def alive(F):
    """The share of looks with which even single wrong notes die out: the largest value of 1 - x/f(x) for all x above 0 (needs F[0] = 0)."""
    return max(0.0, max(1 - x / max(reading_curve(F, x), 1e-300) for x in [10 ** (-6 + i / 100) for i in range(601)]))


def largest_weight(looks, F):
    """A look counts 1. How much may a conclusion count at most so that false beliefs still die? Infinite if any weight is fine."""
    t = threshold(F)[0]
    if t <= 0:
        return math.inf
    return looks * (1 - t) / ((1 - looks) * t) if looks < 1 else math.inf


def still_wrong(looks, sessions, k=3):
    """Exact chance that ONE false first note still has the majority after so many sessions (a tie counts half). Different notes are read, a coin decides a tie."""
    p = [0.0, 1.0]
    for n in range(1, sessions + 1):
        r = min(k, n)
        F = majority(r)
        new = [0.0] * (n + 2)
        whole = math.comb(n, r)
        for w, v in enumerate(p):
            if v < 1e-18:
                continue
            up = (1 - looks) * sum(F[j] * math.comb(w, j) * math.comb(n - w, r - j) for j in range(max(0, r - n + w), min(r, w) + 1) if F[j]) / whole
            new[w] += v * (1 - up)
            new[w + 1] += v * up
        p = new
    n = sessions + 1
    return sum(v for w, v in enumerate(p) if 2 * w > n) + sum(v for w, v in enumerate(p) if 2 * w == n) / 2


def simulate(looks, sessions=1000, k=3, memories=500, weight=1.0, first=0, doubt=0.0, F=None, seed=1, newest=False):
    """Invented memories, each with one false first note. weight: how much a conclusion counts when notes are drawn. first: so many looks before the first conclusion.
    doubt: chance of an extra look when the notes that were read disagree. newest: the k newest notes are read, not k random ones. Returns the share with a wrong majority, looks and wrong conclusions per memory."""
    r = random.Random(seed)
    stuck = seen = wrong = 0.0
    for _ in range(memories):
        c = [1, 0, 0, 0]      # wrong and right notes that were seen (or came first), wrong and right conclusions
        last = [1]            # the newest notes, 1 = wrong
        for s in range(sessions):
            left, j, m = c[:], 0, 0
            if newest:
                j, m = sum(last), len(last)
            for _ in range(0 if newest else k):
                parts = [left[0], left[1], weight * left[2], weight * left[3]]
                total = sum(parts)
                if total <= 0:
                    break
                u, i = r.random() * total, 0
                while i < 3 and u >= parts[i]:
                    u -= parts[i]
                    i += 1
                if parts[i] <= 0:      # rounding at the very end of the line
                    i = max(range(4), key=parts.__getitem__)
                left[i] -= 1
                m += 1
                j += i in (0, 2)
            chance = F[j] if F and m == k else majority(m)[j]
            if s < first or r.random() < looks or (0 < j < m and r.random() < doubt):
                c[1] += 1
                seen += 1
                new = 0
            elif r.random() < chance:
                c[2] += 1
                wrong += 1
                new = 1
            else:
                c[3] += 1
                new = 0
            last = (last + [new])[-k:]
        W, R = c[0] + weight * c[2], c[1] + weight * c[3]
        stuck += 1 if W > R else 0.5 if W == R else 0
    return stuck / memories, seen / memories, wrong / memories


# ------------------------------------------------------------------ the log
def load(path):
    notes = OrderedDict()
    if path == "-":
        lines = sys.stdin.read().splitlines()
    else:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            n = json.loads(line)
            n = dict(id=str(n["id"]), topic=str(n["topic"]), says=" ".join(str(n["says"] if "says" in n else n["note"]).lower().split()).rstrip("."), origin=n["origin"], read=[str(x) for x in n.get("read") or []])
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"line {number}: not a note ({type(e).__name__}: {e}). Needed are id, topic, origin, and says or note.")
        if n["origin"] not in ("seen", "concluded"):
            raise SystemExit(f'line {number}: origin must be "seen" or "concluded", not {n["origin"]!r}')
        if n["id"] in notes:
            raise SystemExit(f"line {number}: the id {n['id']!r} was used before")
        late = [x for x in n["read"] if x not in notes]
        if late:
            raise SystemExit(f"line {number}: note {n['id']!r} says it was written after reading {late[0]!r}, but this note comes later or is missing")
        notes[n["id"]] = n
    if not notes:
        raise SystemExit("no notes found")
    return notes


def roots(notes):
    """For every note: the looks with the same answer that it goes back to. A look goes back to itself. A conclusion goes back to the looks behind those notes it read that gave the same answer."""
    out = {}
    for i, n in notes.items():
        if n["origin"] == "seen":
            out[i] = frozenset([i])
        else:
            out[i] = frozenset().union(*(out[x] for x in n["read"] if notes[x]["says"] == n["says"] and notes[x]["topic"] == n["topic"]))
    return out


def judge(notes):
    """One entry per topic: the answer that wins the vote of all notes, and what it rests on."""
    back, topics = roots(notes), OrderedDict()
    for n in notes.values():
        topics.setdefault(n["topic"], []).append(n)
    out = []
    for name, L in topics.items():
        votes = Counter(n["says"] for n in L)
        seen = Counter(n["says"] for n in L if n["origin"] == "seen")
        last = {n["says"]: i for i, n in enumerate(L)}
        win = max(votes, key=lambda a: (votes[a], last[a]))
        truth = max(seen, key=lambda a: (seen[a], last[a])) if seen else None
        other = max([v for a, v in votes.items() if a != win] or [0])
        if not seen:
            verdict = "NEVER CHECKED"
        elif win == truth:
            verdict = "rests on reality"
        elif not seen[win]:
            verdict = "AGAINST REALITY"
        else:
            verdict = "DISPUTED"
        unfounded = sum(1 for n in L if n["origin"] == "concluded" and n["says"] == win and not back[n["id"]])
        out.append(dict(topic=name, notes=len(L), answer=win, votes=votes[win], looks_for=seen[win], looks_against=sum(seen.values()) - seen[win], looks=sum(seen.values()), reality=truth, verdict=verdict, unfounded=unfounded, lead=votes[win] - (votes[truth] if truth and truth != win else other)))
    return out


def check(path, k=None, wrong=None):
    notes = load(path)
    T = judge(notes)
    looks = sum(n["origin"] == "seen" for n in notes.values())
    q = looks / len(notes)
    sizes = [len(n["read"]) for n in notes.values() if n["origin"] == "concluded" and n["read"]]
    k = k or (max(1, round(sum(sizes) / len(sizes))) if sizes else 3)
    need, _ = threshold(majority(k))
    bad = [t for t in T if t["verdict"] != "rests on reality"]
    hands = [[notes[x]["says"] for x in n["read"] if notes[x]["topic"] == n["topic"]] for n in notes.values() if n["origin"] == "concluded" and n["read"]]
    torn = sum(len(set(h)) > 1 for h in hands)
    print(f"{len(notes)} notes on {len(T)} topics. {looks} notes were seen in reality ({100 * q:.0f}%), {len(notes) - looks} were concluded.\n")
    order = {"AGAINST REALITY": 0, "DISPUTED": 1, "NEVER CHECKED": 2, "rests on reality": 3}
    wide = min(34, max(len(t["topic"]) for t in T))
    print(f"{'topic':{wide}s}  {'the memory says':16s} votes  self-made  looks for/against  verdict")
    for t in sorted(T, key=lambda t: (order[t["verdict"]], -t["votes"])):
        print(f"{t['topic'][:wide]:{wide}s}  {t['answer'][:16]:16s} {t['votes']:>2d}/{t['notes']:<3d} {t['unfounded']:>6d}  {t['looks_for']:>7d} / {t['looks_against']:<8d}  {t['verdict']}" + (f' (the looks say "{t["reality"]}")' if t["verdict"] in ("AGAINST REALITY", "DISPUTED") else ""))
    print("(self-made: conclusions for this answer that go back to no look at all, as far as the log tells)\n")
    if bad:
        never = [t for t in bad if t["verdict"] == "NEVER CHECKED"]
        print(f"LOOK HERE FIRST: {len(bad)} of {len(T)} topics.")
        print("  - If a look may correct the old notes on its topic, one look each is enough.")
        print(f"  - If the old notes stay but only looks vote, {len(never)} looks are enough (the topics that nobody ever checked).")
        print(f"  - If the old notes stay and all notes vote, it takes up to {sum(max(1, t['lead'] + 1) for t in bad)} looks to outvote them.")
    else:
        print("Every winning answer rests on a look at reality.")
    if hands:
        print(f"\nONE LOOK, THEN DOUBT: {torn} of {len(hands)} conclusions were written although the notes that were read contradict each other. Those were the moments to look.")
    print(f"\nHOW MUCH REALITY DOES THIS MEMORY NEED IF IT LOOKS AT RANDOM?  (the agent reads {k} notes and follows the majority)")
    if k < 3:
        print("  With one or two notes every false belief dies in the end, but slowly.")
    else:
        print(f"  Looks needed so that no false belief can live forever: more than {100 * need:.1f}% of all notes. Here: {100 * q:.1f}%. " + ("That is above the line." if q > need else "THAT IS TOO FEW."))
        w = largest_weight(q, majority(k)) if q else 0
        print("  With the looks you have, " + ("a conclusion may count as much as a look." if w >= 1 else f"a conclusion may count at most {w:.2f} of a look." if w > 0 else "conclusions must not count at all."))
        print(f"  Cheaper: let only looks vote (then one look per topic is enough), or look once and then only when the notes that were read disagree.")
        print("  Language models have favorite words. For single topics random looks can take up to 43%. Measure yours with: places, curve.")
    if wrong is not None:
        s = round(len(notes) / len(T))
        print(f"  If one first note in {1 / wrong:.0f} was wrong, about {len(T) * wrong * still_wrong(q, s, max(1, k)):.1f} of the {len(T)} topics are still wrong after {s} sessions each.")
    return 1 if bad else 0


# ------------------------------------------------------------------ the command line
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    c = s.add_parser("check", help="read a memory log")
    c.add_argument("log"); c.add_argument("--k", type=int, help="notes read per conclusion (default: the average in the log, or 3)"); c.add_argument("--wrong", type=float, help="your guess: the share of first notes that are wrong")
    c = s.add_parser("table", help="thresholds for the majority of k notes")
    c.add_argument("k", type=int, nargs="*", default=[1, 3, 5, 7, 9, 15, 21, 51, 101])
    c = s.add_parser("curve", help="threshold for a measured reading curve")
    c.add_argument("F", type=float, nargs="+", help="chance of a wrong conclusion with 0, 1, ..., k wrong notes among k")
    c = s.add_parser("places", help="does the order of the notes matter?")
    c.add_argument("wins", type=float, nargs=3, metavar="WINS", help="how often one note beats two others that agree, if it stands first, in the middle, last")
    c = s.add_parser("simulate", help="many invented memories")
    c.add_argument("--looks", type=float, required=True); c.add_argument("--k", type=int, default=3); c.add_argument("--sessions", type=int, default=1000); c.add_argument("--memories", type=int, default=300); c.add_argument("--weight", type=float, default=1.0); c.add_argument("--first", type=int, default=0); c.add_argument("--doubt", type=float, default=0.0); c.add_argument("--newest", action="store_true", help="read the k newest notes")
    c = s.add_parser("forecast", help="how many topics will be stuck")
    c.add_argument("--looks", type=float, required=True); c.add_argument("--topics", type=int, required=True); c.add_argument("--wrong", type=float, required=True); c.add_argument("--sessions", type=int, default=100); c.add_argument("--k", type=int, default=3)
    a = p.parse_args(argv)
    if a.do == "check":
        return check(a.log, a.k, a.wrong)
    if a.do == "table":
        print("One false first note. How many looks in 1,000 sessions?")
        print("              one look, then at every disagreement      looks at random, the majority wins:   a checked note")
        print("notes read    random notes      the newest notes        no false belief lasts above           overrules: above")
        for k in a.k:
            t, _ = threshold(majority(k))
            print(f"{k:10d}    " + (f"{least_looks(k, 1000):12.1f}      {k:16d}" if k > 1 else f"{'sees no doubt':>12s}     {'sees no doubt':>16s}") + f"        {100 * t:5.1f}% of the sessions               {100 * overruling(k):11.1f}%")
    if a.do == "curve":
        t, x = threshold(a.F)
        print(f"{len(a.F) - 1} notes are read. Looks needed: more than {100 * t:.1f}% of the sessions" + (f" (a false belief is strongest at {100 * x:.0f}% wrong notes)." if t > 1e-9 else ". A wrong majority can't last, whatever you do, as long as you look now and then."))
        k = len(a.F) - 1
        if k > 2 and a.F[0] == 0:
            print(f"This is for an average topic. Language models have favorite words, and for a single topic it can take up to {100 * (2 ** (k - 1) - 1) / (2 ** k - 1):.0f}%.")
        if a.F[0] > 0:
            print(f"This reader errs even with right notes only ({100 * a.F[0]:.1f}%), so a few wrong notes will always be there.")
    if a.do == "places":
        first, middle, last = a.wins
        e = sum(a.wins) / 3
        print(f"Notes shuffled: more than {100 * threshold([0, e, 1 - e, 1])[0]:.1f}% looks end every lasting wrong majority.")
        out = {}
        for name, F in (("first", [0, first, 1 - last, 1]), ("last", [0, last, 1 - first, 1])):
            out[name] = threshold(F)[0], alive(F)
            print(f"False notes always {name}: {100 * out[name][0]:.1f}% end the wrong majority, {100 * out[name][1]:.1f}% end the wrong notes altogether.")
        good = "last" if last > first else "first"
        print("The order hardly matters for this reader." if abs(last - first) < 0.05 else f"This reader listens to the note that stands {good}. Put checked notes {good}, or shuffle.")
    if a.do == "simulate":
        w, l, b = simulate(a.looks, a.sessions, a.k, a.memories, a.weight, a.first, a.doubt, newest=a.newest)
        print(f"{a.memories} memories, {a.sessions} sessions each, one false first note: {100 * w:.1f}% still have a wrong majority. Per memory: {l:.1f} looks, {b:.1f} wrong conclusions.")
    if a.do == "forecast":
        v = still_wrong(a.looks, a.sessions, a.k); m = a.topics * a.wrong * v; d = math.sqrt(a.topics * math.log(40) / 2)
        sd = math.sqrt(a.topics * a.wrong * v * (1 - a.wrong * v))
        print(f"A false first note still has the majority after {a.sessions} sessions with probability {v:.3f}. Of {a.topics} topics about {m:.1f} will be stuck (give or take {2 * sd:.0f}; never more than {min(a.topics, m + d):.0f} with 97.5% certainty, if the topics are independent).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
