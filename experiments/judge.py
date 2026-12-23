"""One language model as a judge, on the graphics chip (mlx) or on the processor (torch, for practice with the smallest ones). Both do the same two things:
  odds(rows)          rows = (text, word_a, word_b): log-probability of each word as the next one, and the likeliest next token
  write(texts, n)     the answer the model writes at temperature 0, at most n tokens
Prompts of exactly the same length share a batch, so nothing is padded. The common beginning of all prompts is read once."""
import os, sys, time
import numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from models import folder, clean

say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def groups(P, batch):
    by = {}
    for i, p in enumerate(P):
        by.setdefault(len(p), []).append(i)
    for n in sorted(by):
        for j in range(0, len(by[n]), batch):
            yield by[n][j:j + batch]


def common(P):
    n = min(map(len, P)) - 1
    a = P[0]
    for p in P[1:]:
        k = 0
        while k < n and p[k] == a[k]:
            k += 1
        n = k
    return n


class Base:
    def ids(s, text):
        return list(s.tok.encode(text, add_special_tokens=False))

    def word(s, w):
        i = s.ids(" " + w)
        assert len(i) == 1, w
        return i[0]

    def ends(s):
        e = getattr(s.tok, "eos_token_ids", None) or [s.tok.eos_token_id]
        if isinstance(e, int): e = [e]      # needed for the processor; added after the runs, which used the chip
        return set(e) | {i for t in ("<|im_end|>", "<|end_of_text|>", "<|endoftext|>") for i in s.ids(t) if len(s.ids(t)) == 1}

    def cut(s, y):
        E, out = s.end, []
        for t in y:
            if int(t) in E:
                break
            out.append(int(t))
        return s.tok.decode(out).strip().split("\n")[0].strip()


class Chip(Base):
    def __init__(s, name, batch=48):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        mx.set_memory_limit(int(30e9)); mx.set_cache_limit(int(2e9))
        s.mx, s.new, s.batch = mx, make_prompt_cache, batch
        s.m, s.tok = load(folder(name)); s.m.eval(); mx.eval(s.m.parameters()); s.end = s.ends(); s.read = 0
        say(f"{name}: {mx.get_active_memory()/1e9:.1f} GB")

    def start(s, front):
        """the cache after the common beginning, or None if this model keeps another kind of cache"""
        c = s.new(s.m)
        if len(front) < 8 or any(type(x).__name__ != "KVCache" for x in c):
            return None
        s.m(s.mx.array([front]), cache=c); s.mx.eval([x.state for x in c]); s.read += len(front)
        return [(x.keys[..., :x.offset, :], x.values[..., :x.offset, :], x.offset) for x in c]

    def fill(s, base, P, n0):
        """reads all but the last token of a batch, returns the cache and the last token"""
        mx = s.mx; c = s.new(s.m); B = len(P)
        if base:
            for x, (k, v, o) in zip(c, base):
                x.keys, x.values, x.offset = mx.repeat(k, B, axis=0), mx.repeat(v, B, axis=0), o
        x = mx.array(np.array([p[n0 if base else 0:] for p in P])); s.read += x.size
        if x.shape[1] > 1:
            s.m(x[:, :-1], cache=c); mx.eval([y.state for y in c])
        return c, x[:, -1:]

    def odds(s, rows):
        mx = s.mx; P = [s.ids(t) for t, *_ in rows]; W = np.array([[s.word(a), s.word(b)] for _, a, b in rows]); n0 = common(P) if len(P) > 1 else 0; base = s.start(P[0][:n0]); out = np.zeros((len(rows), 2)); top = np.zeros(len(rows), int)
        for g in groups(P, s.batch):
            c, t = s.fill(base, [P[i] for i in g], n0); z = s.m(t, cache=c)[:, -1].astype(mx.float32); z = z - mx.logsumexp(z, axis=-1, keepdims=True); v = mx.take_along_axis(z, mx.array(W[g]), axis=-1); a = z.argmax(-1); mx.eval(v, a); out[g] = np.array(v); top[g] = np.array(a)
        mx.clear_cache(); return out, top

    def write(s, texts, n=16):
        mx = s.mx; P = [s.ids(t) for t in texts]; n0 = common(P) if len(P) > 1 else 0; base = s.start(P[0][:n0]); out = [""] * len(P)
        for g in groups(P, s.batch):
            c, t = s.fill(base, [P[i] for i in g], n0); Y = []
            for i in range(n):
                t = s.m(t, cache=c)[:, -1:].argmax(-1); mx.async_eval(t); Y.append(t)
                if i % 5 == 4 and all(any(int(q) in s.end for q in r) for r in np.array(mx.concatenate(Y, 1))): break
            for i, r in zip(g, np.array(mx.concatenate(Y, 1))): out[i] = s.cut(r)
        mx.clear_cache(); return out


class Cpu(Base):
    def __init__(s, name, batch=16):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(2); s.torch, s.batch = torch, batch
        s.tok = AutoTokenizer.from_pretrained(folder(name)); s.m = AutoModelForCausalLM.from_pretrained(folder(name), dtype=torch.float32).eval(); s.end = s.ends(); s.read = 0
        say(f"{name}: on the processor")

    def odds(s, rows):
        P = [s.ids(t) for t, *_ in rows]; W = np.array([[s.word(a), s.word(b)] for _, a, b in rows]); out = np.zeros((len(rows), 2)); top = np.zeros(len(rows), int)
        for g in groups(P, s.batch):
            with s.torch.no_grad(): z = s.m(s.torch.tensor([P[i] for i in g]), logits_to_keep=1).logits[:, -1].log_softmax(-1).numpy()
            out[g] = np.take_along_axis(z, W[g], 1); top[g] = z.argmax(-1); s.read += sum(len(P[i]) for i in g)
        return out, top

    def write(s, texts, n=16):
        P = [s.ids(t) for t in texts]; out = [""] * len(P)
        for g in groups(P, s.batch):
            x = s.torch.tensor([P[i] for i in g]); s.read += x.numel()
            with s.torch.no_grad(): y = s.m.generate(x, attention_mask=s.torch.ones_like(x), max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=0)[:, x.shape[1]:]
            for i, r in zip(g, y.tolist()): out[i] = s.cut(r)
        return out


class Fake(Base):
    """no model at all: follows the majority of the notes. Only for testing the programs."""
    class Tok:
        eos_token_id = 0
        def __init__(s): s.d = {}
        def apply_chat_template(s, m, **k): return "<user> " + m[0]["content"] + " <answer> "
        def encode(s, t, **k): return [s.d.setdefault(w, len(s.d) + 1) for w in t.replace("\n", " \n ").split(" ") if w]
        def decode(s, y): r = {v: k for k, v in s.d.items()}; return " ".join(r.get(i, "?") for i in y)

    def __init__(s, name): s.tok = Fake.Tok(); s.end = {0}; s.read = 0
    notes = staticmethod(lambda text: [l[2:].split(" (")[0] for l in text.split("\n") if l.startswith("- ")])

    def odds(s, rows):
        out = []
        for t, a, b in rows:
            n = s.notes(t); s.read += len(s.ids(t)); k = sum(x.endswith(f" {a}.") for x in n); assert k + sum(x.endswith(f" {b}.") for x in n) == len(n); p = .02 + .96 * (.5 if 2 * k == len(n) else float(2 * k > len(n))); out.append([np.log(p * .9), np.log((1 - p) * .9)])
        return np.array(out), np.ones(len(rows), int)

    def write(s, texts, n=16):
        out = []
        for t in texts: m = s.notes(t); s.read += len(s.ids(t)); out.append(max(dict.fromkeys(m), key=lambda x: (m.count(x), hash(t + x))))
        return out


def judge(kind, name):
    return Chip(name, 48 if "4b" in name or "3b" in name else 96) if kind == "gpu" else Cpu(name) if kind == "cpu" else Fake(name)
