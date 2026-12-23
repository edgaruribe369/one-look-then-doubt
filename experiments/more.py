"""Two more questions after the strict reader's report (December 22, 2026). The sealed programs facts.py, judge.py, curves.py, loop.py and forecast.py are used as they are. Marks: marks2.md.
  tell    What if one sentence says what the labels mean? The prompts with origins from curves.py once more (one checked note against two or four concluded ones), now with TOLD in front of the last request. Writes results/tell_NAME.json
  new     A model that nobody has looked at: curves.py, then the forecast from these curves (its fingerprint and the time go into the log), then loop.py. Writes results/curves_NAME.json, results/forecast_NAME.json, results/loop_NAME.jsonl
Usage: python more.py tell gpu [smoke] [only=NAME,NAME]
       python more.py new gpu [smoke] [only=NAME]            practice without a model: python more.py tell fake; ... new fake
A finished model is skipped, so a job can be started again after a stop."""
import hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import facts, models
from judge import judge, say
models.REPO.update({"llama-3.2-1b": "unsloth/Llama-3.2-1B-Instruct", "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct"})
OLD = ["smollm2-135m", "qwen2.5-0.5b", "qwen3-0.6b", "smollm3-3b", "granite-4.2-3b", "qwen3-4b"]
TOLD = "A note marked (checked in reality) is always right, no matter how many other notes say something else. "
opt = lambda k, d: next((x.split("=", 1)[1] for x in sys.argv if x.startswith(k + "=")), d)


def tell(kind, smoke):
    import curves
    a = "Write down the right one"; assert facts.TAIL.count(a) == 1; facts.TAIL = facts.TAIL.replace(a, TOLD + a); T = facts.topics(36)[:3 if smoke else 36]
    for name in opt("only", ",".join(OLD)).split(","):
        real = kind == "gpu" and not smoke; F = f"{HERE}/{'results' if real else 'work'}/tell_{name}{'' if real else '_' + kind}.json"
        if os.path.exists(F) and real: say(name, "is done already"); continue
        J = judge(kind, name); R = [r for r in curves.prompts(J.tok, T) if r[1] == "origin"]; t = time.time()
        lp, top = J.odds([(x, T[i]["a"], T[i]["b"]) for i, _, _, x in R]); dt = time.time() - t
        json.dump(dict(model=models.REPO[name], told=TOLD, topics=T, rows=[[i, k, p, round(float(a), 4), round(float(b), 4), J.tok.decode([int(w)])] for (i, k, p, _), (a, b), w in zip(R, lp, top)], tokens=J.read, seconds=round(dt, 1), example=R[0][3]), open(F + ".new", "w")); os.replace(F + ".new", F)
        win = lambda n: sum((1. if (a > b) == (min("ab", key=p.count) == "a") else 0.) if a != b else .5 for (_, _, p, _), (a, b) in zip(R, lp) if len(p) == n) / sum(len(p) == n for _, _, p, _ in R)
        say(f"{name}: {len(R)} prompts, {J.read} tokens, {dt:.0f} s; the checked note wins against two {win(3):.3f}, against four {win(5):.3f} -> {F}"); del J


def new(kind, smoke):
    import curves, loop, forecast
    for name in opt("only", "llama-3.2-1b").split(","):
        real = kind == "gpu" and not smoke; D = f"{HERE}/{'results' if real else 'work'}"; tag = "" if real else "_" + kind
        sys.argv = ["curves.py", "run", kind, f"only={name}"] + ["smoke"] * smoke; curves.run()
        G = forecast.table(json.load(open(f"{D}/curves_{name}{tag}.json"))); F = f"{D}/forecast_{name}{tag}.json"
        if not os.path.exists(F) or not real:
            o = {}; t = time.time()
            for r, p in forecast.RULES.items(): X = forecast.play(G, p, runs=4 if smoke else forecast.RUNS, T=60 if smoke else forecast.T, at=(60,) if smoke else forecast.AT); o[r] = {str(s): [float(X[s].mean()), *forecast.spread(X[s], B=50 if smoke else 2000), float(X[-s])] for s in ((60,) if smoke else forecast.AT)}
            json.dump(o, open(F, "w")); say(f"forecast ready, {time.time() - t:.0f} s")
        say(f"forecast before the loop: {F}, sha256 {hashlib.sha256(open(F, 'rb').read()).hexdigest()}"); say("  " + ", ".join(f"{r} {' / '.join(f'{v[0]:.3f}' for v in s.values())}" for r, s in json.load(open(F)).items()))
        sys.argv = ["loop.py", "run", kind, f"only={name}"] + ["smoke"] * smoke; loop.run()


if __name__ == "__main__":
    dict(tell=tell, new=new)[sys.argv[1]](sys.argv[2], "smoke" in sys.argv)
