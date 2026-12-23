"""Experiment 2: the closed loop with a real model. Every topic starts with one false note. In a session the agent looks at reality with probability q (a program writes the true sentence), or up to three notes are drawn from its memory, the model reads them and writes a new note in its own words (temperature 0), and this note goes into the memory (list signs and quotation marks are removed, a period ends it).
Temperature 0 always gives the same answer to the same prompt. So every prompt is asked once and its answer is kept. For every topic the chip fills the complete table: every order of one, two or three notes from the sentences that can occur. If the model keeps inventing new wordings for a topic (more than three sentences), its sessions are played on the chip, question by question. Then the processor plays all sessions with the table ("play"). That is the same loop, only cheaper, and a stopped job goes on where it was.
House rules (three notes are read in all of them):
  q02 ... q40   the agent looks in 2% ... 40% of the sessions, all notes are read alike
  origin        5%, only the first note and looks are read, conclusions never      weight   5%, concluded notes are drawn with weight 0.1
  mend          5%, a look also corrects the notes that were read                  silent   5%, nothing is written if the notes that were read disagree
  doubt         one look at the start, then a look whenever the notes that were read disagree
Usage: python loop.py run gpu [smoke] [only=NAME,NAME] [topics=200] [T=1000]     writes results/loop_NAME.jsonl (every prompt and its answer)
       python loop.py play [NAME ...] [T=1000]                                                       writes results/loop_NAME.json (what happened to every topic)
       practice: python loop.py run fake only=smollm2-135m topics=20, then loop.py play smollm2-135m_fake"""
import os, sys, json, time, random, itertools, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import facts
from judge import judge, say
from models import REPO, clean

opt = lambda k, d: next((x.split("=", 1)[1] for x in sys.argv if x.startswith(k + "=")), d)
RULES = {f"q{round(100 * q):02d}": dict(q=q) for q in (.02, .05, .08, .11, .15, .2, .3, .4)}
RULES.update(origin=dict(q=.05, own=0.), weight=dict(q=.05, own=.1), mend=dict(q=.05, mend=True), silent=dict(q=.05, silent=True), doubt=dict(q=0., first=1, doubt=True))
LIMIT = 120      # seconds per model for the topics with many wordings; topics that aren't finished then are left out and counted
SEED, MARKS = 4711, (10, 20, 40, 60, 100, 200, 500, 1000, 2000, 5000)


class Agent:
    """one topic under one house rule. truth: a or b. Notes lie in two drawers: heavy (the first note and looks, weight 1) and own (conclusions, weight as the rule says)"""
    def __init__(s, rule, i, t, truth, T):
        s.rule, s.i, s.t, s.truth, s.T = rule, i, t, truth, T; s.p = dict(dict(own=1., mend=False, doubt=False, silent=False, first=0), **RULES[rule]); s.r = random.Random(f"{SEED}|{rule}|{i}")
        s.true = facts.note(t, truth); s.heavy, s.own = [facts.note(t, "b" if truth == "a" else "a")], []; s.log = []; s.at = {}; s.ask = None; s.names = {}

    def label(s, text):
        if text not in s.names: w = facts.said(text, s.t); s.names[text] = "-" if w == "-" else "r" if w == s.truth else "w"
        return s.names[text]

    def draw(s):
        """up to three different notes, drawn one after the other with their weights, in the order in which they were drawn: pairs of drawer and place"""
        w, r = s.p["own"], s.r; h, o = len(s.heavy), len(s.own); used = ([], []); out = []
        for _ in range(3):
            nh, no = h - len(used[0]), (o - len(used[1])) if w else 0
            if nh + no == 0: break
            d = 0 if r.random() * (nh + w * no) < nh else 1; j = r.randrange((nh, no)[d])
            for q in sorted(used[d]): j += j >= q
            used[d].append(j); out.append((d, j))
        return out

    def step(s, known):
        """plays on until an answer is needed that nobody knows yet; returns this prompt, or None at the end"""
        while len(s.log) < s.T:
            if s.ask is None: s.ask = (s.draw(), s.r.random())
            read, u = s.ask; box = (s.heavy, s.own); x = [box[d][j] for d, j in read]; L = [s.label(m) for m in x]
            if u < s.p["q"] or len(s.log) < s.p["first"] or (s.p["doubt"] and "r" in L and "w" in L):
                if s.p["mend"]:
                    for d, j in read:
                        if s.label(box[d][j]) != "r": box[d][j] = s.true
                s.heavy.append(s.true); s.log.append("L")
            elif s.p["silent"] and "r" in L and "w" in L: s.log.append(".")
            else:
                key = (s.i, *x)
                if key not in known: return key
                y = known[key]; s.own.append(y); s.log.append(s.label(y))
            s.ask = None; n = len(s.log)
            if n in MARKS or n == s.T: s.at[n] = [round(sum(s.label(m) == l for m in s.heavy) + s.p["own"] * sum(s.label(m) == l for m in s.own), 1) for l in "wr-"]
        return None


def load(F):
    known = {}
    if os.path.exists(F):
        for l in open(F):
            try: i, x, y = json.loads(l)
            except ValueError: continue      # a line that was broken off by a stop, or the last line
            if i >= 0: known[(i, *x)] = y
    return known


def run():
    kind = sys.argv[2]; smoke = "smoke" in sys.argv; n = int(opt("topics", 4 if smoke else 200)); T = int(opt("T", 60 if smoke else 1000)); names = opt("only", "qwen2.5-0.5b,qwen3-0.6b,smollm3-3b,granite-4.2-3b,qwen3-4b").split(",")
    X = facts.topics(n, SEED); out = f"{HERE}/{'work' if smoke or kind != 'gpu' else 'results'}"
    for name in names:
        F = f"{out}/loop_{name}{'_' + kind if smoke or kind != 'gpu' else ''}.jsonl"; t0 = time.time(); known = {} if smoke else load(F)
        if os.path.exists(F) and '[-1, ' in open(F).read()[-200:] and not smoke: say(name, "is done already"); continue
        J = judge(kind, name); log = open(F, "w" if smoke else "a"); old = len(known); log.write("\n" if old else "")
        def learn(keys):
            keys = [k for k in dict.fromkeys(keys) if k not in known]
            for j in range(0, len(keys), 960):
                K = keys[j:j + 960]; Y = J.write([clean(facts.chat(J.tok, list(k[1:]))) for k in K], 20)
                for k, y in zip(K, map(facts.tidy, Y)): known[k] = y; log.write(json.dumps([k[0], list(k[1:]), y]) + "\n")
                log.flush()
            return len(keys)
        S = {i: [facts.note(t, "a"), facts.note(t, "b")] for i, t in enumerate(X)}; live = set(S); free = set(); rounds = 0
        while live:
            P = {i: [(i,) + p for z in (1, 2, 3) for p in itertools.product(S[i], repeat=z)] for i in live}; m = learn([k for i in sorted(live) for k in P[i]]); rounds += 1; say(f"{name}: {m} prompts for {len(live)} topics, {time.time()-t0:.0f} s")
            for i in list(live):
                new = [y for y in dict.fromkeys(known[k] for k in P[i]) if y not in S[i]]
                if not new: live.remove(i)
                elif len(S[i]) + len(new) > 3: live.remove(i); free.add(i)
                else: S[i] += new
        A = [Agent(rule, i, X[i], "ab"[i % 2], T) for rule in RULES for i in sorted(free)]; steps = 0; say(f"{name}: {len(free)} topics with more than three wordings")
        t1 = time.time()
        while (need := [k for a in A if (k := a.step(known))]) and time.time() - t1 < (15 if smoke else LIMIT):
            steps += 1; m = learn(need)
            if steps % 10 == 1: say(f"  step {steps}: {m} new prompts, {sum(len(a.log) == T for a in A)} of {len(A)} finished, {time.time()-t0:.0f} s")
        log.write(json.dumps([-1, [name, n, T, len(free), J.read], round(time.time() - t0, 1)]) + "\n"); log.close()
        say(f"{name}: {len(known)} different prompts ({old} known before), {J.read} tokens read, {time.time()-t0:.0f} s. The first answers: " + " | ".join(dict.fromkeys(list(known.values())[:40]))[:300])
        del J


def play(names):
    T = int(opt("T", 1000))
    for name in names or [os.path.basename(f)[5:-6] for f in sorted(glob.glob(HERE + "/results/loop_*.jsonl"))]:
        F = f"{HERE}/{'work' if name.endswith(('_fake', '_gpu', '_cpu')) else 'results'}/loop_{name}"; known = load(F + ".jsonl"); n = 1 + max(k[0] for k in known); X = facts.topics(n, SEED); A = [Agent(rule, i, t, "ab"[i % 2], T) for rule in RULES for i, t in enumerate(X)]; miss = {k[0] for a in A if (k := a.step(known))}; A = [a for a in A if a.i not in miss]; print(name, "topics left out because their wordings kept changing:", len(miss))
        json.dump(dict(model=REPO.get(name, name), T=T, topics=X, rules=RULES, asked=len(known), left_out=sorted(miss), runs=[dict(rule=a.rule, i=a.i, truth=a.truth, at=a.at, log="".join(a.log)) for a in A]), open(F + ".json", "w")); print(f"{name}: {n} topics, {len(known)} different prompts")
        for rule in RULES:
            Z = [a for a in A if a.rule == rule]; print(f"  {rule:7s}" + " | ".join(f"after {q}: wrong majority {sum((v := a.at[q])[0] > v[1] or .5 * (v[0] == v[1]) for a in Z)}/{len(Z)}, looks {sum(a.log[:q].count('L') for a in Z)/len(Z):.1f}, wrong answers {sum(a.log[:q].count('w') for a in Z)/len(Z)/q:.2f}, unclear {sum(a.log[:q].count('-') for a in Z)/len(Z)/q:.2f}" for q in (60, T) if q in A[0].at))


if __name__ == "__main__":
    if sys.argv[1] == "run": run()
    else: play([x for x in sys.argv[2:] if "=" not in x])
