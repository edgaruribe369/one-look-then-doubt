"""Experiment 1: how does a language model vote? Its memory shows k short notes about an invented topic, j of them say a, the others b, in random order. The answer is started for the model ("The flag of Lilino is"), and we read with which probability it goes on with a or with b.
Every pattern of 1, 2 and 3 notes, samples of 5, 9 and 15 notes, and the same with the origin written behind each note.
One run serves two cases: a is the wrong answer, or b is.
Usage: python curves.py run gpu [smoke] [only=NAME,NAME]      processor, practice: python curves.py run cpu only=smollm2-135m topics=2
Writes results/curves_NAME.json. A finished model is skipped, so the job can be started again after a stop."""
import os, sys, json, time, itertools, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import facts
from judge import judge, say
from models import REPO, clean

opt = lambda k, d: next((x.split("=", 1)[1] for x in sys.argv if x.startswith(k + "=")), d)
OWN, SEEN = " (concluded from other notes)", " (checked in reality)"


def prompts(tok, T, seed=7):
    """rows: (topic, kind, pattern, text up to the open word)"""
    r = random.Random(seed); out = []
    mix = lambda k, j: "".join(r.sample("a" * j + "b" * (k - j), k))
    for i, t in enumerate(T):
        P = [("plain", "".join(p)) for k in (1, 2, 3) for p in itertools.product("ab", repeat=k)]
        P += [("plain", mix(5, j)) for j in (0, 1, 1, 2, 2, 3, 3, 4, 4, 5)] + [("plain", mix(9, j)) for j in range(10)]
        if i % 2 == 0: P += [("plain", mix(15, j)) for j in (0, 3, 5, 6, 7, 8, 9, 10, 12, 15)]
        P += [("origin", "".join(x if q == pos else y for q in range(3))) for x, y in ("ab", "ba") for pos in range(3)] + [("origin", "".join(x if q == pos else y for q in range(5))) for x, y in ("ab", "ba") for pos in (0, 2, 4)]
        for kind, p in P:
            rare = min("ab", key=p.count)      # with origins: the rare answer was seen once, the frequent one was concluded again and again
            notes = [facts.note(t, w) + ("" if kind == "plain" else SEEN if w == rare else OWN) for w in p]
            out.append((i, kind, p, clean(facts.chat(tok, notes)) + t["stem"]))
    return out


def run():
    kind = sys.argv[2]; smoke = "smoke" in sys.argv; n = int(opt("topics", 2 if smoke else 36)); names = opt("only", ",".join(["smollm2-135m", "qwen2.5-0.5b", "qwen3-0.6b", "granite-4.2-3b", "smollm3-3b", "qwen3-4b"])).split(",")
    T = facts.topics(n)
    for name in names:
        F = f"{HERE}/{'work' if smoke or kind != 'gpu' else 'results'}/curves_{name}{'_' + kind if smoke or kind != 'gpu' else ''}.json"
        if os.path.exists(F) and not smoke: say(name, "is done already"); continue
        t0 = time.time(); J = judge(kind, name); R = prompts(J.tok, T); t1 = time.time()
        lp, top = J.odds([(x, T[i]["a"], T[i]["b"]) for i, _, _, x in R]); dt = time.time() - t1
        json.dump(dict(model=REPO[name], topics=T, rows=[[i, k, p, round(float(a), 4), round(float(b), 4), J.tok.decode([int(w)])] for (i, k, p, _), (a, b), w in zip(R, lp, top)], tokens=J.read, seconds=round(dt, 1), example=R[9][3]), open(F + ".new", "w")); os.replace(F + ".new", F)
        import numpy as np
        pa = np.exp(lp[:, 0]) / np.exp(lp).sum(1); three = [(p.count("a"), q) for (_, k, p, _), q in zip(R, pa) if k == "plain" and len(p) == 3]
        say(f"{name}: {len(R)} prompts, {J.read} tokens, {dt:.0f} s, {J.read/dt:.0f} per second; mass on the two words {np.exp(lp).sum(1).mean():.3f}; chance of a with 0, 1, 2, 3 of 3 notes: " + " ".join(f"{np.mean([q for j, q in three if j == h]):.3f}" for h in range(4)), "->", F)
        if smoke and kind == "gpu":      # the same prompts one at a time, without the shared beginning: do the batches change the answer?
            x = [(x, T[i]["a"], T[i]["b"]) for i, _, _, x in R[:24]]; one = np.concatenate([J.odds([q])[0] for q in x]); say(f"one by one against batches: largest difference {np.abs(one - lp[:24]).max():.3f} in log-probability"); w = J.write([clean(facts.chat(J.tok, [facts.note(T[0], c) for c in p])) for p in ("a", "b", "aab", "bba")], 16); say("writes:", w)
        del J


if __name__ == "__main__":
    assert sys.argv[1] == "run"; run()
