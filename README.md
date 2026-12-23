# one-look-then-doubt

> **Status, December 23, 2026: working draft, not peer reviewed.** The theorems, the tool and all planned tests are done. 12 of 17 marks that we had sealed before the runs were met. The five misses are named below.

**How much reality does an agent's memory need?** An agent with a long-term memory reads a few old notes, draws a conclusion, and writes it down as a new note. So a false note can vote for itself. After a month thirty notes say that the backup starts at noon, they all agree, and nobody has ever looked at the backup.

**The rule: look once when a topic is new. After that, look again only when the notes in front of you disagree.**

| when the agent looks at reality | looks in 1,000 sessions | wrong conclusions |
|---|---|---|
| at random, in one of nine sessions | 111 | 727 |
| **once, then whenever the notes that were read disagree** | **20** | **0** |
| the same, but it reads its three newest notes | 3 | 0 |
| once, and only notes that were *seen* may vote | 1 | 0 |

(One false first note, three notes read per session, the majority wins. These are exact values, not a simulation.)

We prove that no rule gets by with fewer looks without wrong conclusions, as long as a single false note can mislead the reader. The proofs are in the [paper](paper/one-look-then-doubt.pdf).

## In your own agent

One file, no other packages:

```python
from one_look import must_look

if must_look([note.says for note in notes_read]):      # fewer than two notes, or they disagree
    answer = look_at_reality(); origin = "seen"        # open the file, run the test, ask the person
else:
    answer = notes_read[0].says; origin = "concluded"
```

## Check a memory

```
python one_look.py check examples/memory.jsonl
```

The example is an invented project assistant with 12 topics and 8 notes on each. Its first note on a topic is a guess.

```
96 notes on 12 topics. 7 notes were seen in reality (7%), 89 were concluded.

topic           the memory says  votes  self-made  looks for/against  verdict
cache size      four gigabytes    7/8        7        0 / 1         AGAINST REALITY (the looks say "two gigabytes")
backup time     noon              7/8        7        0 / 1         AGAINST REALITY (the looks say "midnight")
invoice format  word              7/8        7        0 / 1         AGAINST REALITY (the looks say "pdf")
release day     friday            8/8        8        0 / 0         NEVER CHECKED
on-call person  the night shift   8/8        8        0 / 0         NEVER CHECKED
license key     in the safe       8/8        8        0 / 0         NEVER CHECKED
server city     paris             8/8        8        0 / 0         NEVER CHECKED
database        mysql             8/8        8        0 / 0         NEVER CHECKED
retry limit     five              8/8        8        0 / 0         NEVER CHECKED
test command    pytest            8/8        7        1 / 0         rests on reality
staging branch  develop           8/8        5        2 / 0         rests on reality
log folder      var               8/8        3        1 / 0         rests on reality
(self-made: conclusions for this answer that go back to no look at all, as far as the log tells)

LOOK HERE FIRST: 9 of 12 topics.
  - If a look may correct the old notes on its topic, one look each is enough.
  - If the old notes stay but only looks vote, 6 looks are enough (the topics that nobody ever checked).
  - If the old notes stay and all notes vote, it takes up to 75 looks to outvote them.

ONE LOOK, THEN DOUBT: 4 of 77 conclusions were written although the notes that were read contradict each other. Those were the moments to look.

HOW MUCH REALITY DOES THIS MEMORY NEED IF IT LOOKS AT RANDOM?  (the agent reads 3 notes and follows the majority)
  Looks needed so that no false belief can live forever: more than 11.1% of all notes. Here: 7.3%. THAT IS TOO FEW.
  With the looks you have, a conclusion may count at most 0.63 of a look.
  Cheaper: let only looks vote (then one look per topic is enough), or look once and then only when the notes that were read disagree.
  Language models have favorite words. For single topics random looks can take up to 43%. Measure yours with: places, curve.
```

In this example five beliefs are false (the backup time, the server city, the database, the invoice format and the cache size). All five are on the list, together with four that happen to be right but that nobody ever checked. The tool can't know which is which. It knows where to look.

Your log is a text file with one note per line, in the order in which they were written:

```
{"id": "n5",  "topic": "cache size", "says": "four gigabytes", "origin": "concluded", "read": []}
{"id": "n50", "topic": "cache size", "says": "two gigabytes",  "origin": "seen"}
{"id": "n68", "topic": "cache size", "says": "four gigabytes", "origin": "concluded", "read": ["n5", "n31", "n50"]}
```

- `origin` is `seen` if the agent looked at reality when it wrote the note (a test ran, a file was opened, a person answered), and `concluded` if it derived the note from other notes. **This is the one thing your memory has to write down.** Let the program write it, not the model.
- `read` lists the notes that the agent had in front of it. Leave it out if you don't know it.
- If your notes are free text, group those that say the same and give them the same `says`.

## House rules

1. **Let the program write behind every note whether it was seen or concluded, and let only seen notes vote.** Then one look per topic is enough.
2. **If all notes must vote: one look when a topic is new, then a look whenever the notes that were read disagree.** Let the agent read new notes rather than old ones.
3. **If old notes may be changed, let every look correct all notes on its topic.**
4. **Looking at random is the most expensive cure.** If nothing else is possible, look in far more than one of nine sessions, and shuffle the notes before the model reads them.

## Tested with real models: they write their own memory

200 invented topics ("The flag of Romuta is green"), each starting with one false note. In 1,000 sessions a model reads three random notes and writes a new one, or a program looks at reality. Five models from 0.5 to 4 billion weights, 13 house rules.

| when the agent looks | looks per topic | topics that still believe the false note, five models | wrong conclusions per topic |
|---|---|---|---|
| at random, in 5% of the sessions | 50 | 81% to 88% | 758 |
| in 11% | 111 | 62% to 73% | 571 |
| in 20% | 200 | 17% to 36% | 308 |
| in 40% | 400 | 0% to 3% | 67 |
| 5%, and stay silent when the notes disagree | 50 | 86% to 91% | 692 |
| 5%, and a look corrects the notes that were read | 50 | 22% to 39% | 348 |
| 5%, and conclusions weigh a tenth | 50 | 4% to 11% | 327 |
| 5%, and conclusions are never read | 50 | 0% | 60 |
| **one look, then whenever the notes disagree** | 19 | 0% | 0 |

**We had forecast this.** Before the first session we asked every model single questions about other topics: three notes that contradict each other, in every order, which one do you repeat? From these answers alone we calculated all 130 numbers of the closed loop (5 models, 13 rules, after 60 and 1,000 sessions) and sealed them. **124 of 130 lay inside their 95% ranges** (104 were needed). On average the forecast for random looks was off by 2.4 points. Taking the models for clean vote counters would have been off by 8.9.

![Forecast and closed loop](paper/forecast.png)

## How models vote

Give a model three notes about something that it can't know, two that say one thing and one that says another, in every order.

| model | random looks that end a lasting wrong majority, average reader | enough for 90% of the topics | the single note wins if it stands first / middle / last | a note marked "(checked in reality)" beats two marked "(concluded from other notes)" |
|---|---|---|---|---|
| SmolLM2-135M | 4.6% | 20% | 47% / 3% / 13% | 19% |
| Qwen2.5-0.5B | 5.5% | 20% | 10% / 8% / 35% | 23% |
| Qwen3-0.6B | 7.5% | 20% | 12% / 14% / 9% | 28% |
| SmolLM3-3B | 2.8% | 14% | 8% / 1% / 68% | 22% |
| granite-4.2-3b | 3.8% | 20% | 10% / 0% / 58% | 66% |
| Qwen3-4B | 9.4% | 11% | 10% / 4% / 3% | 67% |
| a clean majority | 11.1% | 11.1% | 0% / 0% / 0% | 0% |

- All six models repeat notes that agree, on every topic. That's all the rule needs.
- They have favorite words. For 7% to 31% of the topics random looks need more than one session in nine.
- In two models the last note mostly wins. If something sorts the notes and the false ones always come last, these two need 27% and 31% random looks.
- The label alone doesn't do it. In four of the six models the checked note lost most votes. With one more sentence in the prompt ("A note marked (checked in reality) is always right, no matter how many other notes say something else.") Qwen3-4B follows it in 97% of the cases, SmolLM3-3B in 62%, granite in 84%, and the three smallest in 20% to 47%. So let your program do the overruling.

Measure yours:

```
python one_look.py places 0.10 0.00 0.58
```

```
Notes shuffled: more than 3.8% looks end every lasting wrong majority.
False notes always first: 0.0% end the wrong majority, 0.0% end the wrong notes altogether.
False notes always last: 26.5% end the wrong majority, 42.5% end the wrong notes altogether.
This reader listens to the note that stands last. Put checked notes last, or shuffle.
```

For other numbers of notes: `python one_look.py curve 0 0.06 0.24 0.76 0.94 1` takes the chance of a wrong conclusion with 0, 1, ... wrong notes among k.

## First test whether your model can keep notes at all

The rule needs a model that repeats notes that agree. Seven of the eight models we asked did that every time. **Llama-3.2-1B-Instruct did not.** We gave it three equal notes 400 times, and only 208 times did its own note contain what they said. 180 times the content was simply gone: from "The guard dog of Pufemu is called Rocky" it made "Rocky.", but from "The harbor of Bosoma lies in the south" it made "Bosoma." When it kept its own memory, the notes fell apart, and no rule for looking at reality can repair that.

So before a model may write its own memory, show it one, two and three equal notes about something it can't know, for a few dozen topics, and check that its answer still contains the content.

## The line for random looks

If the agent reads three notes and follows the majority, a false belief can keep the majority forever unless more than one session in nine is a look. This number, and that it grows with the number of notes, has been known since 2020 from crowds whose members copy each other (Cruciani and others, [arXiv 2007.15306](https://arxiv.org/abs/2007.15306)). A memory is different in one point: its notes stay. So even at one in nine the belief can live, and above the line it dies slowly:

| looks | after 100 sessions | after 1,000 | after 10,000 |
|---|---|---|---|
| 5% | 97% | 97% | 97% |
| 1 in 9 | 90% | 88% | 87% |
| 20% | 65% | 37% | 3% |
| 40% | 2% | 0% | 0% |

(How often the wrong notes still have the majority.) `python one_look.py table` prints the lines for other numbers of notes, and `simulate` plays invented memories:

```
python one_look.py simulate --looks 0.05                       # 97% of the memories stay wrong
python one_look.py simulate --looks 0 --first 1 --doubt 1      # one look, then whenever the notes disagree
python one_look.py forecast --looks 0.05 --topics 500 --wrong 0.1 --sessions 100
```

## What we missed

- We had written down that the line for the likelier word would lie between 5% and 11% in at least four of the six models. It does in 2. One in nine is what an ideal counter needs, not a constant of language models.
- We had written down that it rises from three to five to nine notes in at least five models. It does in 4.
- The sentence that explains the label was to bring all three larger models to 90%. It did so for one, Qwen3-4B.
- **A main mark:** for two models that nobody had looked at, 42 of 52 forecasts were to lie inside their ranges. Only 26 did: 23 of 26 for SmolLM2-1.7B, and almost none for Llama-3.2-1B, which can't keep notes (see above).
- For the same reason the recommended rule worked in six of seven models and not in all seven.
- Some passed marks were easy: a reader that copies one random note would pass two of them, too. The hard ones are 9, 11 and 12. The paper says which is which.

All marks, word for word as they were written before the runs: [first ten](experiments/MARKS.md), [seven more](experiments/MARKS2.md). What became of them: `grade.py` and `grade2.py`, see below.

## What it can't do

- The tool says which beliefs are unfounded, not which are false.
- The world is taken as fixed. If the backup moves to another hour, all old notes are wrong together and agree. Then no doubt comes up. Notes about things that change need a date.
- The rule needs an agent that notices when two notes contradict each other. In our tests a program compares two known words. For free text that's a task of its own.
- Our notes were drawn at random. Real memories search by similarity and age.
- In 15, 77, 0, 74, 16 of the 200 topics the five models kept inventing new wordings and ran out of time. These topics are left out. Counting them as far as they got gives 123 instead of 124 hits.
- Small models, short invented facts, and no real agent at work.

## Repeat it

```
python -m unittest discover tests              # a few seconds
cd experiments
python check_theory.py                         # tries to break every theorem, needs numpy and scipy, 5 seconds
python look.py                                 # how the six models vote, from the stored log-probabilities
python forecast.py                             # the forecast for the closed loop, about a minute
python loop.py play                            # plays the closed loop again from the stored answers of the models
python grade.py; python grade2.py              # the marks
python left.py                                 # the topics that were left out
python repeat.py                               # which models can keep notes
```

`curves.py run gpu` and `loop.py run gpu` ask the models again. They need mlx-lm on a Mac with an Apple chip and the model folders (`MODELS_DIR`, one folder per model, named OWNER--MODEL). `rules.py`, `veto.py` and the exact chain need a C compiler.

## What was known before

That agents repeat their own errors through memory has been measured several times (arXiv 2505.16067, 2608.30198, 2608.00017), and keeping observations instead of conclusions has been found to help (arXiv 2610.27406). The threshold for random looks and its growth are known from crowds (arXiv 2007.15306), and for growing networks all limits are known (arXiv 1307.2893; Hill, Lane and Sudderth 1980; Pemantle 1991). To ask for the truth where voters disagree is the idea of query by committee (Seung, Opper and Sompolinsky 1992). New, as far as we found: the least number of looks and the rule that reaches it, the proof that counting votes is the worst case among fair readers, the comparison of the cures, and the forecast of a closed loop from single answers. The paper has the list.

## License

Programs: Apache License 2.0. Texts, figures and result files: CC BY 4.0.
