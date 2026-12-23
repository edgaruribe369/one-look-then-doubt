"""All house rules side by side, simulated with rules.c: 10,000 memories each, one false first note, three notes read. Writes results/rules.json.
Usage: python rules.py [N] [T]"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); BIN = HERE + "/work/rules"
RULES = {  # q, weight of conclusions, chance of a look at a disagreement, looks first, a look corrects, silent
    "q05": (.05, 1, 0, 0, 0, 0), "q11": (1 / 9, 1, 0, 0, 0, 0), "q20": (.2, 1, 0, 0, 0, 0), "q40": (.4, 1, 0, 0, 0, 0),
    "w30": (.05, .3, 0, 0, 0, 0), "w10": (.05, .1, 0, 0, 0, 0), "origin": (.05, 0, 0, 0, 0, 0),
    "mend": (.05, 1, 0, 0, 1, 0), "silent": (.05, 1, 0, 0, 0, 1), "third": (.05, 1, 1 / 3, 0, 0, 0), "one_doubt": (.01, 1, 1, 0, 0, 0),
    "first_doubt": (0, 1, 1, 1, 0, 0), "first_third": (0, 1, 1 / 3, 1, 0, 0), "first_doubt_mend": (0, 1, 1, 1, 1, 0), "two": (0, 1, 0, 2, 0, 0)}


def run(p, N=10000, T=1000, marks=(50, 100, 200, 500, 1000), seed=1):
    if not os.path.exists(BIN): os.makedirs(HERE + "/work", exist_ok=True); subprocess.run(["cc", "-O3", "-o", BIN, HERE + "/rules.c"], check=True)
    out = subprocess.run([BIN, str(N), str(T), *map(str, p), str(seed), *map(str, marks)], capture_output=True, text=True, check=True).stdout
    return {int(l.split()[0]): dict(zip(("locked", "looks", "wrong", "most"), map(float, l.split()[1:]))) for l in out.splitlines()}


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; T = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; M = [m for m in (50, 100, 200, 500, 1000, 10000) if m <= T]; out = {}; t = time.time()
    for n, p in RULES.items(): o = out[n] = run(p, N, T, M); print(f"{n:17s}" + " | ".join(f"{m}: locked {v['locked']:.4f} looks {v['looks']:.1f} (most {v['most']:.0f}) wrong {v['wrong']:.1f}" for m, v in o.items() if m in (50, 100, 200, 1000)), round(time.time() - t, 1), flush=True)
    json.dump(dict(N=N, T=T, rules=out), open(HERE + "/results/rules.json", "w"))
