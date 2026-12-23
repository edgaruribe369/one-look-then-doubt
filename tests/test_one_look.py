"""python -m unittest discover tests      (a few seconds, no other packages)"""
import contextlib, io, json, math, os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import one_look as o


def run(*a):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = o.main([str(x) for x in a])
    return code, out.getvalue()


def log(*rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    f.write("\n".join(json.dumps(r) for r in rows))
    f.close()
    return f.name


class Rule(unittest.TestCase):
    def test_when_to_look(self):
        self.assertTrue(o.must_look([]))
        self.assertTrue(o.must_look(["noon"]))
        self.assertTrue(o.must_look(["noon", "noon", "midnight"]))
        self.assertFalse(o.must_look(["noon", "noon"]))

    def test_price(self):
        self.assertAlmostEqual(o.least_looks(3, 100), 13.0621, 3)
        self.assertAlmostEqual(o.least_looks(3, 1000), 19.9564, 3)
        self.assertEqual(o.least_looks(3, 2), 2)

    def test_the_rule_itself(self):      # the price of the rule, played with must_look
        import random
        r, T, N = random.Random(3), 200, 400
        for newest in (False, True):
            looks = 0
            for _ in range(N):
                memory = ["noon"]
                for _ in range(T):
                    hand = memory[-3:] if newest else r.sample(memory, min(3, len(memory)))
                    if o.must_look(hand):
                        looks += 1
                        memory.append("midnight")
                    else:
                        memory.append(hand[0])
                self.assertEqual(memory.count("noon"), 1)
            self.assertLess(abs(looks / N - (3 if newest else o.least_looks(3, T))), 0.01 if newest else 0.6)

    def test_best_possible(self):      # the best of all rules by dynamic programming: the rule sees the hand and knows which notes are wrong
        e, T, k = 0.1, 40, 3
        V = [0.0] * (T + 2)      # V[w]: cost of all later sessions with w wrong notes
        for n in range(T, 0, -1):
            new = [0.0] * (T + 2)
            for w in range(1, n + 1):
                m = min(k, n)
                for j in range(max(0, m - n + w), min(m, w) + 1):
                    p = math.comb(w, j) * math.comb(n - w, m - j) / math.comb(n, m)
                    f = 0.0 if j == 0 else 1.0 if 2 * j > m else e
                    new[w] += p * min(1 + V[w], f * (1 / e + V[w + 1]) + (1 - f) * V[w])
            V = new
        self.assertAlmostEqual(V[1], o.least_looks(k, T), 9)


class Theory(unittest.TestCase):
    def test_three_notes(self):
        t, x = o.threshold(o.majority(3))
        self.assertAlmostEqual(t, 1 / 9, 9)
        self.assertAlmostEqual(x, 3 / 4, 5)

    def test_five_notes(self):      # closed form: x = (45 - sqrt(105)) / 48
        t, x = o.threshold(o.majority(5))
        y = (45 - math.sqrt(105)) / 48
        self.assertAlmostEqual(x, y, 5)
        self.assertAlmostEqual(t, 1 - 1 / (10 * y ** 2 - 15 * y ** 3 + 6 * y ** 4), 9)

    def test_more_notes_need_more(self):
        t = [o.threshold(o.majority(k))[0] for k in range(1, 60, 2)]
        self.assertTrue(all(b > a for a, b in zip(t, t[1:])))
        self.assertLess(t[-1], 0.5)

    def test_leading_term(self):
        k = 1001
        self.assertLess(abs((0.5 - o.threshold(o.majority(k))[0]) / (0.5 * math.sqrt(math.log(k) / k)) - 1), 0.02)

    def test_weight(self):      # three notes: 8 q / (1 - q)
        self.assertAlmostEqual(o.largest_weight(0.05, o.majority(3)), 0.4 / 0.95, 8)
        self.assertEqual(o.largest_weight(0.05, o.majority(1)), math.inf)

    def test_a_checked_note_overrules(self):
        self.assertAlmostEqual(o.overruling(3), 1 - (8 / 9) ** (1 / 3), 9)
        v = [o.overruling(k) for k in range(3, 60, 2)]
        self.assertTrue(all(b < a for a, b in zip(v, v[1:])))

    def test_fair_readers_need_less(self):      # (1 - 3e) / (9 - 3e)
        for e in (0.05, 0.2, 0.3, 0.4):
            self.assertAlmostEqual(o.threshold([0, e, 1 - e, 1])[0], max(0, (1 - 3 * e) / (9 - 3 * e)), 8)

    def test_exact_against_simulation(self):
        for looks, sessions in ((0.05, 60), (0.2, 60), (0.3, 30)):
            v = o.still_wrong(looks, sessions)
            w, _, _ = o.simulate(looks, sessions, memories=1500)
            self.assertLess(abs(v - w), 4 * math.sqrt(v * (1 - v) / 1500) + 1e-9)

    def test_known_values(self):
        self.assertAlmostEqual(o.still_wrong(0.05, 50), 0.968257647641, 9)
        self.assertAlmostEqual(o.still_wrong(0.2, 100), 0.653222941174, 9)
        self.assertAlmostEqual(o.still_wrong(0.0, 40), 1.0, 12)

    def test_cures(self):
        self.assertEqual(o.simulate(0.0, 200, memories=100, first=2)[0], 0)
        self.assertEqual(o.simulate(0.0, 200, memories=100, first=1, doubt=1.0)[0], 0)
        self.assertEqual(o.simulate(0.0, 200, memories=100, first=1, doubt=1.0, newest=True), (0, 3, 0))
        self.assertLess(o.simulate(0.05, 1000, memories=100, weight=0.0)[0], 0.02)

    def test_a_noisy_reader(self):      # a single note wins now and then: two looks and then never again fails, the rule doesn't
        F = [0, .2, .8, 1]
        self.assertGreater(o.simulate(0.0, 300, memories=300, first=2, F=F)[0], 0.05)
        self.assertEqual(o.simulate(0.0, 300, memories=300, first=1, doubt=1.0, F=F)[0], 0)

    def test_a_reader_who_copies_one_note(self):      # F(j) = j/k: like reading one note, any share of looks is enough
        self.assertAlmostEqual(o.threshold([0, 1 / 3, 2 / 3, 1])[0], 0, 9)


class Log(unittest.TestCase):
    def test_a_belief_that_made_itself(self):
        f = log(dict(id=1, topic="t", says="noon", origin="concluded"), dict(id=2, topic="t", says="noon", origin="concluded", read=[1]), dict(id=3, topic="u", says="x", origin="seen"))
        T = {t["topic"]: t for t in o.judge(o.load(f))}
        self.assertEqual(T["t"]["verdict"], "NEVER CHECKED")
        self.assertEqual(T["t"]["unfounded"], 2)
        self.assertEqual(T["u"]["verdict"], "rests on reality")

    def test_against_reality(self):
        f = log(dict(id=1, topic="t", says="noon", origin="concluded"), dict(id=2, topic="t", says="Noon.", origin="concluded", read=[1]), dict(id=3, topic="t", says="midnight", origin="seen"))
        t = o.judge(o.load(f))[0]
        self.assertEqual((t["verdict"], t["reality"], t["lead"]), ("AGAINST REALITY", "midnight", 1))

    def test_looks_that_contradict_each_other(self):
        f = log(dict(id=1, topic="t", says="friday", origin="seen"), dict(id=2, topic="t", says="thursday", origin="seen"), dict(id=3, topic="t", says="thursday", origin="concluded", read=[1, 2]), dict(id=4, topic="t", says="friday", origin="seen"), dict(id=5, topic="t", says="thursday", origin="concluded", read=[1, 2, 3]))
        t = o.judge(o.load(f))[0]
        self.assertEqual((t["verdict"], t["answer"], t["reality"]), ("DISPUTED", "thursday", "friday"))

    def test_ten_copies_of_one_look_are_one_look(self):
        f = log(dict(id=0, topic="t", says="a", origin="seen"), *[dict(id=i, topic="t", says="a", origin="concluded", read=list(range(i))) for i in range(1, 11)])
        n = o.load(f)
        self.assertEqual(o.roots(n)["10"], frozenset(["0"]))
        self.assertEqual(o.judge(n)[0]["looks_for"], 1)

    def test_a_look_that_says_something_else_is_no_support(self):
        f = log(dict(id=1, topic="t", says="b", origin="seen"), dict(id=2, topic="t", says="a", origin="concluded", read=[1]))
        self.assertEqual(o.roots(o.load(f))["2"], frozenset())

    def test_broken_logs(self):
        for bad in ('{"id": 1}', "not json", '{"id": 1, "topic": "t", "says": "a", "origin": "dream"}', '{"id": 2, "topic": "t", "says": "a", "origin": "concluded", "read": [7]}', "", '[1, 2]', '{"id":1,"topic":"t","says":"a","origin":"seen"}\n{"id":1,"topic":"t","says":"a","origin":"seen"}'):
            f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
            f.write(bad)
            f.close()
            with self.assertRaises(SystemExit):
                o.load(f.name)

    def test_text_instead_of_an_answer(self):
        f = log(dict(id=1, topic="t", note="The backup starts at noon.", origin="seen"), dict(id=2, topic="t", note="the backup  starts at noon", origin="concluded", read=[1]))
        self.assertEqual(o.judge(o.load(f))[0]["votes"], 2)


class CommandLine(unittest.TestCase):
    def test_example(self):
        code, text = run("check", os.path.join(HERE, "..", "examples", "memory.jsonl"))
        self.assertEqual(code, 1)
        for x in ("AGAINST REALITY", "NEVER CHECKED", "rests on reality", "LOOK HERE FIRST: 9 of 12", "ONE LOOK, THEN DOUBT"):
            self.assertIn(x, text)

    def test_the_other_commands(self):
        self.assertIn("11.1%", run("table", 3)[1])
        self.assertIn("20.0", run("table", 3)[1])
        self.assertIn("4.8%", run("curve", 0, 0.2, 0.8, 1)[1])
        self.assertIn("0.968", run("forecast", "--looks", 0.05, "--topics", 100, "--wrong", 0.1)[1])
        self.assertIn("listens to the note that stands last", run("places", 0.1, 0.0, 0.58)[1])
        self.assertIn("hardly matters", run("places", 0.1, 0.1, 0.12)[1])
        self.assertIn("still have a wrong majority", run("simulate", "--looks", 0.4, "--sessions", 50, "--memories", 50)[1])


if __name__ == "__main__":
    unittest.main()
