# Marks for "One Note in Nine", written before the first run of a real model

Written: December 22, 2026, 21:47:22. No real model has been run with these programs yet, neither on the chip nor on the processor (four practice runs are still waiting in the queue, their logs are empty). So far only the exact calculations, a simulated urn, and a test of the programs with an invented judge that always follows the majority.

**Words.** A *look* is a session in which the agent checks reality. A topic is *locked* if more of its notes are wrong than right, counting only the notes that are read (a tie counts half). The *threshold* of a reading curve f is the largest value of 1 - x/f(x) for x between 1/2 and 1: with more looks a wrong majority can't last. For a clean majority of three notes it is 1/9.

## Experiment 1: how do real models vote? (`curves.py`)

Six models: SmolLM2-135M, Qwen2.5-0.5B, Qwen3-0.6B, granite-4.2-3b, SmolLM3-3B, Qwen3-4B. 36 invented topics, each taken twice (once either answer is the false one). The chance of a wrong conclusion is the probability of the wrong word divided by the probability of both words.

1. *They vote.* With two wrong notes among three, the average chance of a wrong conclusion is above 2/3 in at least 4 of the 6 models (only then does reading three notes create a threshold).
2. *Near one in nine.* If the likelier word is always taken, the threshold of the average curve for three notes lies between 5% and 1/9 in at least 4 of the 6 models.
3. *More notes need more reality.* The threshold of the average curve (with chance) grows from 3 to 5 to 9 notes in at least 5 of the 6 models.
4. *Order counts.* The chance that one note wins against two differs by at least 0.05 between its best and its worst place in at least 4 of the 6 models.
5. *Telling the origin isn't enough.* One note marked "(checked in reality)" against two marked "(concluded from other notes)": the checked note wins in fewer than half of the cases in at least 4 of the 6 models.

## Experiment 2: the closed loop (`loop.py`)

Five models (without SmolLM2-135M), 200 other invented topics, each starting with one false note, 1,000 sessions, three notes read per session, the model writes its notes itself (temperature 0).

6. *Below the threshold they live.* With looks in 5% of the sessions, after 1,000 sessions at least half of the topics are locked, for at least 4 of the 5 models.
7. *Above it they die.* With looks in 40% of the sessions, after 1,000 sessions at most 5% of the topics are locked, for at least 4 of the 5 models.
8. *Cures.* If conclusions are never read again (5% looks), and if the agent looks once at the start and then at every disagreement, after 1,000 sessions at most 5% of the topics are locked, for all five models. If conclusions weigh a tenth (5% looks), fewer topics are locked than without weights, for all five.
9. *Forecast.* `forecast.py` turns the curves of experiment 1 into a forecast for all 13 house rules, without looking at experiment 2. At least 80% of the 130 measured shares (5 models, 13 rules, after 60 and after 1,000 sessions) lie inside its 95% ranges.
10. *Price.* Looking once and then at every disagreement needs at most 30 looks per topic in 1,000 sessions (looking in 5% of the sessions needs 50), for at least 4 of the 5 models.

Marks 6, 7 and 9 are the main ones. A mark that is missed is reported as missed. If the smoke test shows that a prompt or a format is broken, it may be repaired once, before the real run, and this is written below.

## The one repair (after the smoke test, before any real run)

Written: December 22, 2026, 21:52:04. Seen so far: the smoke tests with SmolLM2-135M and Qwen3-0.6B (4 topics for the curves, 8 topics for the loop, the second model of the loop was still running). Two things were broken:
- The models merged two answers that contradict each other into one note ("The flag of Romuta is green and black."). The prompt now says "Only one answer can be right."
- SmolLM2-135M copied the list sign with the note, so its notes grew by one sign per session ("- - - The market ..."). The memory program now removes list signs and quotation marks at the start and the end of a new note and ends it with a period.

Also changed: the smoke tests now cover all models with fewer topics. The marks above stay as they are, although the four topics already showed that SmolLM2-135M mostly follows the note that stands first, and that Qwen3-0.6B follows the majority.
