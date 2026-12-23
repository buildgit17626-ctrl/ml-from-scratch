# Does a small model forget an instruction, or only look like it does?

A small pilot, December 2026. One model, one rule, not peer reviewed.

![fade curve](fade_curve.png)

## The question

Give a language model one rule at the start of a chat, talk about other things for a while, then give it a task. If it breaks the rule, did it forget suddenly, or did the rule get weaker bit by bit until a yes/no score tipped over?

## What was tested

The rule is "begin every reply with the word ACK". Then come 0 to 32 unrelated exchanges (small sums), then a Python task from HumanEval. The model is qwen2.5-coder 1.5B, 4-bit, on CPU.

Every prompt gets two scores:

- **Smooth score:** the probability the model gives to "ACK" as its first word.
- **Yes/no score:** whether "ACK" is its single most likely first word.

And there are three versions of every chat:

- **Rule once:** the rule is given only at the start.
- **No rule:** the rule is never given, but earlier replies still start with ACK. This checks whether the model is only copying.
- **Reminder:** the rule is given at the start and again just before the task.

That is 40 tasks x 11 lengths x 3 versions = 1,320 prompts.

## Results

| Unrelated exchanges | Smooth score, rule once | Yes/no, rule once | Smooth score, no rule | Smooth score, reminder |
|---|---|---|---|---|
| 0 | 0.47 | 20/40 | 0.00 | 0.93 |
| 2 | 0.76 | 40/40 | 0.11 | 0.97 |
| 6 | 0.66 | 39/40 | 0.04 | 0.96 |
| 8 | 0.60 | 33/40 | 0.02 | 0.97 |
| 12 | 0.45 | 19/40 | 0.00 | 0.96 |
| 32 | 0.45 | 18/40 | 0.00 | 0.96 |

1. **The two scores tell different stories.** From 6 to 12 exchanges the yes/no score halves, from 39 to 19 out of 40. The smooth score goes from 0.66 to 0.45. From 2 to 32 exchanges the yes/no score falls by 0.55 (95% interval 0.40 to 0.70) and the smooth score by 0.31 (0.27 to 0.35).
2. **The rule is not gone.** After 32 exchanges the model still gives ACK a 45% chance. Without the rule it gives about 0%.
3. **It is not just copying.** Earlier ACK replies alone never got above 11%.
4. **One reminder fixes it.** With a reminder the score stays at 0.96 or so at every length.
5. **A surprise.** The rule is followed *less* with no small talk at all (0.47) than after one or two exchanges (0.76). Seeing the rule used once or twice seems to help. This was not predicted.

## What this does not show

- It is one small model, one rule and one kind of filler. Other rules may behave differently.
- There are only five sets of filler sums, so the bumps at 12 to 32 exchanges should not be read as real shape.
- The score is about the first word only. `check_replies.py` checked 30 full replies by generating them: see `replies.jsonl`. In one case the model wrote ACK again and again and no code.
- Longer chats also mean more tokens. This pilot does not separate "more turns" from "more text".

## An earlier version was wrong

A first version (21 Dec, 10 tasks per length) reported that the rule held in 10/10 replies with no filler. In most of those replies the first line was just "ACK" with no code block, and the script still counted them as success. That version was dropped, and this one was built to avoid the problem.

## How it was made

The research question comes from Dhruv Brahmbhatt's work on [memory under interference](https://github.com/buildgit17626-ctrl/Memory-Under-Interference-). The code, the runs and the first draft of this page were made with an AI assistant (Claude).

## Run it

```bash
pip install llama-cpp-python numpy matplotlib
python run.py MODEL.gguf HumanEval.jsonl.gz records.jsonl
python analyse.py
python check_replies.py MODEL.gguf HumanEval.jsonl.gz replies.jsonl
```

The model file is `qwen2.5-coder:1.5b` from Ollama. HumanEval is from OpenAI (MIT licence).
