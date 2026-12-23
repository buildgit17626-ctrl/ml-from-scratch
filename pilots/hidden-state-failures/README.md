# Do a small code model's hidden states show *why* it fails?

A small pilot, 21 December 2026. One model, not peer reviewed. The code, the run and the first draft of this page were made with an AI assistant (Claude).

## Question
When qwen2.5-coder 0.5B fails a HumanEval task, does its final-layer hidden state (a) tell us that it will fail, and (b) group failures into meaningful types?

## Setup
- Model: qwen2.5-coder 0.5B, the same 4-bit GGUF file Ollama uses, run on CPU through llama.cpp.
- Tasks: all 164 HumanEval problems, one greedy attempt each (temperature 0, up to 384 new tokens), graded with the official tests in a subprocess (10 s timeout).
- Hidden state: final-layer output, mean-pooled over the prompt plus the generated code (896 numbers per attempt).
- Probe: standardise, PCA to 20 dimensions, logistic regression, 5-fold stratified cross-validation, ROC AUC.
- Clustering: failures only, PCA to 10 dimensions, k-means for k = 2 to 5, k chosen by silhouette score.

## Results

| Measure | Value |
| --- | --- |
| Tasks passed | 81 / 164 (49.4%) |
| Failure types | AssertionError 66, SyntaxError 6, ValueError 3, others 8 |
| Probe AUC, prompt + code hidden state | 0.684 (sd 0.063 across folds) |
| Probe AUC, code length only (baseline) | 0.598 (sd 0.065) |
| Probe AUC, prompt only, no code (control) | 0.684 (sd 0.078) |
| Best clustering | k = 2, silhouette 0.18 |
| Agreement of clusters with error type (ARI) | -0.04 |

## What this means
1. The hidden state gives a slightly higher score than code length, but the fold-to-fold spread is large, so this gap may not be real. The prompt-only control scores exactly the same. So this pilot gives no evidence that the hidden state knows anything beyond **how hard the task is**.
2. The failures do not form clear groups (silhouette 0.18), and the groups found do not match the error type (ARI near 0).
3. One averaged vector from the last layer looks too blunt to separate failure types. Looking at single reasoning steps and earlier layers is the natural next test. This pilot does not show that it would work.

## Limitations
- One model, one sample per task, 164 tasks.
- Mean pooling mixes prompt and code tokens together.
- Only the final layer is available through llama.cpp's embedding output.
- Error type (from the Python exception) is a crude label: most failures are just "wrong answer".

## Files
- `run_generate.py`: generation, grading, hidden-state capture (resumable)
- `analyse.py`: probe and clustering
- `prompt_control.py`: prompt-only control
- `out/records.jsonl`: every attempt with code, status and timing
- `out/results.json`: all numbers above
