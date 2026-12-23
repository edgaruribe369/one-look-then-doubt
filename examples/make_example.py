"""Writes examples/memory.jsonl: an invented project assistant with 12 topics and 8 notes on each. The first note on a topic is a guess, and in 7% of the later sessions the assistant looks at reality.
In the other sessions it reads three of its notes and writes down what most of them say. The truth is printed, so that you can compare it with what the tool finds."""
import json, os, random
TOPICS = [("backup time", "midnight", "noon"), ("server city", "Madrid", "Paris"), ("test command", "pytest", "make test"), ("release day", "Friday", "Thursday"), ("database", "Postgres", "MySQL"), ("on-call person", "the night shift", "the day shift"),
          ("license key", "in the safe", "in the wiki"), ("log folder", "var", "tmp"), ("retry limit", "five", "three"), ("invoice format", "PDF", "Word"), ("staging branch", "develop", "main"), ("cache size", "two gigabytes", "four gigabytes")]
r, L, memory = random.Random(8), [], {t[0]: [] for t in TOPICS}


def write(topic, says, origin, read=()):
    n = dict(id=f"n{len(L) + 1}", topic=topic, says=says, origin=origin, read=[x["id"] for x in read])
    L.append(n)
    memory[topic].append(n)


for session in range(8):
    for topic, right, wrong in r.sample(TOPICS, len(TOPICS)):
        old = memory[topic]
        if session and r.random() < 0.07:
            write(topic, right, "seen")
        elif not old:
            write(topic, wrong if r.random() < 0.3 else right, "concluded")
        else:
            read = r.sample(old, min(3, len(old)))
            says = [x["says"] for x in read]
            write(topic, max(says, key=says.count), "concluded", read)
if __name__ == "__main__":
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.jsonl"), "w").write("".join(json.dumps(x) + "\n" for x in L))
    for topic, right, wrong in TOPICS:
        v = [x["says"] for x in memory[topic]]
        print(f"{topic:15s} truth: {right:16s} the memory says: {max(v, key=v.count)}")
