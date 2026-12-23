# One word that pulls a model away from its notes

A small test, 23 December 2026. One model, 20 notes, not peer reviewed. The code, the runs and the first draft of this page were made with an AI assistant (Claude).

## What started it

In [MemoryGraph](https://github.com/buildgit17626-ctrl/MemoryGraph), qwen2.5-coder 1.5B answered 16 of 20 questions correctly from a short memory note. In the 4 it missed, the right fact was in the prompt. One note said "Update my meeting time: use the quiet preference profile now." Asked for the current value, the model answered `2026-12-02T16:16:59.544214+00:00`, the timestamp on the note. Three of the 4 wrong answers were timestamps, and all three questions were about "meeting time".

## The test

Is the word "time" the trigger? The same 20 prompts were run again with only the topic name changed.

| Topic name in all 20 prompts | Correct | Wrong answers |
|---|---|---|
| (original topics) | 16/20 | 3 timestamps, one "0" |
| meeting **style** | 20/20 | none |
| meeting place | 18/20 | "home", a dialogue ID |
| meeting **time** | 12/20 | 8 timestamps |
| exercise **style** | 20/20 | none |
| exercise **time** | 9/20 | durations such as "30 minutes", "1 hour", and one "0" |
| drink **style** | 18/20 | "None" twice |
| drink **time** | 14/20 | 2 timestamps, "12:00", three "0" |
| meeting time, timestamps removed | 10/20 | "unknown" 10 times |

In paired comparisons, no note was right with "time" and wrong with "style". The reverse happened 8 times for meeting, 11 for exercise and 4 for drink (exact two-sided p = 0.008, 0.001 and 0.125, not corrected for the three comparisons).

## What it suggests

The word "time" seems to pull the model towards an answer that looks like a time, even when the note gives a different value. Removing the timestamps did not fix it. The replaced text was "unknown", and the model then answered "unknown".

## What it does not show

- It is one small coding model. The 20 notes are short and worded alike, so they are not 20 independent cases.
- "What is my meeting time profile value?" is an odd question, and a person might also misread it.
- The original pattern was noticed first and tested after, on the same notes.
- Nothing here shows where in the model the mistake starts.

## Files

`run.py` (needs `prompts.jsonl`, which is not included because it contains text from an external benchmark), `records.jsonl` (every answer), `results.json`.
