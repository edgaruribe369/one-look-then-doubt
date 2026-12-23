# Second marks for "One Note in Nine", written after the strict reader's report

Written: December 22, 2026, 22:56:30. At this moment the closed loop (`false_loop`) has not started (there is no log and no result file), and `more.py` has never run with a real model. The first ten marks stay as they are.

**Why.** The strict reader showed that marks 6 and 7 can't tell a model with a threshold from one without: a reader who copies one random note has the threshold 0 and would pass both (90% of its topics are locked with 5% looks after 1,000 sessions, none with 40%). They also asked for two forecasts that need no measurement as rivals, for one sentence that explains the labels, and for a model that nobody has looked at.

**Rivals.** Two readers without any measurement: the *clean majority* of three notes, and the *copier* who repeats one random note among three. Their exact values are in `results/rivals.json` (`rivals.py`, written before the loop).

## The closed loop with five models (`loop.py`, sealed at 21:48 and 21:53)

11. (main) *The curves know something.* Over the 80 cells with a fixed share of looks (5 models, 8 shares from 2% to 40%, after 60 and after 1,000 sessions) the mean absolute distance between the measured share of locked topics and the sealed forecast (first number in `forecast.json`) is smaller than the distance to the clean majority and smaller than the distance to the copier.
12. (main) *The sharp cells.* With looks in 15% and in 20% of the sessions, after 1,000 sessions, at least 7 of the 10 measured shares lie inside the sealed 95% ranges.

## One sentence more (`more.py tell`, six models)

The prompt now also says: "A note marked (checked in reality) is always right, no matter how many other notes say something else."

13. The checked note wins more often against two concluded notes than without this sentence in at least 5 of the 6 models.
14. It wins at least 90% of the hands against two in all three larger models (SmolLM3-3B, granite-4.2-3b, Qwen3-4B).
15. It stays below 90% against two in at least 2 of the 3 smallest models (SmolLM2-135M, Qwen2.5-0.5B, Qwen3-0.6B).

## Two models that nobody has looked at (`more.py new`: Llama-3.2-1B-Instruct, SmolLM2-1.7B-Instruct)

16. (main) Their curves are measured, the forecast is made from them, and only then their loop runs. At least 80% of the 52 measured shares (2 models, 13 rules, after 60 and after 1,000 sessions) lie inside the 95% ranges.
17. *The recipe.* One look first, then a look at every disagreement: at most 1% of the topics are locked after 1,000 sessions, with at most 25 looks per topic, in all seven models. (Theory: 0% and 19.96 looks for every reader who repeats three equal notes. So this mark only tests whether real models do that when they write the notes themselves.)

A tie in a comparison of two log-probabilities counts half in marks 13 to 15. A mark that is missed is reported as missed. No repair is planned.

(Note added on December 23, 2026: the "strict reader" was an automated review of our own draft, not a person.)
