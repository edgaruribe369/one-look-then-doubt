"""Looked at after the marks: the same closed loop, the same answers of the models, other orders of the notes that are read, and overruling by the program. Nothing is asked again: loop.py has written down the answer of every model to every order of one, two and three notes.
Orders: mixed (as drawn), oldest first, newest first, false notes first, false notes last. overrule: if one of the notes that were read is a look, the new note repeats it, and the model isn't asked. two_00: two looks before the first conclusion, then never again.
Usage: python orders.py NAME [...]            writes results/orders_NAME.json"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import facts, loop
from loop import Agent, load, SEED
VARIANTS = {f"{o}_{round(100 * q):02d}": dict(q=q, order=o) for q in (.05, .2) for o in ("mixed", "oldest", "newest", "falsefirst", "falselast", "overrule")}
VARIANTS["two_00"] = dict(q=0., first=2, order="mixed")      # two looks before the first conclusion, then never again


class Sorted(Agent):
    def draw(s):
        for box, times in ((s.heavy, s.th), (s.own, s.to)):
            while len(times) < len(box): times.append(len(s.log))
        out = super().draw(); o = s.p["order"]
        if o in ("oldest", "newest"): out.sort(key=lambda e: ((s.th, s.to)[e[0]][e[1]], e[0]), reverse=o == "newest")
        if o in ("falsefirst", "falselast"): out.sort(key=lambda e: (s.label((s.heavy, s.own)[e[0]][e[1]]) == "w") == (o == "falselast"))
        return out

    def step(s, known):
        if s.p["order"] != "overrule": return super().step(known)
        while len(s.log) < s.T:
            read, u = s.draw(), s.r.random()
            if u < s.p["q"]: s.heavy.append(s.true); s.log.append("L")
            else:
                if any(d == 0 and j > 0 for d, j in read): y = s.true
                else:
                    key = (s.i, *[(s.heavy, s.own)[d][j] for d, j in read])
                    if key not in known: return key
                    y = known[key]
                s.own.append(y); s.log.append(s.label(y))
            n = len(s.log)
            if n in loop.MARKS or n == s.T: s.at[n] = [sum(s.label(m) == l for m in s.heavy) + sum(s.label(m) == l for m in s.own) for l in "wr-"]
        return None


def main(name, T=1000):
    W = "work" if name.endswith("_fake") else "results"; known = load(f"{HERE}/{W}/loop_{name}.jsonl"); n = 1 + max(k[0] for k in known); X = facts.topics(n, SEED); left = set(json.load(open(f"{HERE}/{W}/loop_{name}.json"))["left_out"]); out = {}; t = time.time()
    for v, p in VARIANTS.items():
        loop.RULES[v] = p; A = []
        for i, x in enumerate(X):
            if i in left: continue
            a = Sorted(v, i, x, "ab"[i % 2], T); a.th, a.to = [], []
            if a.step(known) is None: A.append(a)
        g = lambda a, s: (a.at[s][0] > a.at[s][1]) + .5 * (a.at[s][0] == a.at[s][1])
        out[v] = dict(n=len(A), **{str(s): sum(g(a, s) for a in A) / len(A) for s in (60, 100, 1000) if s <= T}, wrong=sum(a.log.count("w") for a in A) / len(A), looks=sum(a.log.count("L") for a in A) / len(A)); print(name, v, {k: round(x, 3) for k, x in out[v].items()}, f"{time.time()-t:.0f} s", flush=True)
    json.dump(out, open(f"{HERE}/{W}/orders_{name}.json", "w"))


if __name__ == "__main__":
    for n in sys.argv[1:]: main(n)
