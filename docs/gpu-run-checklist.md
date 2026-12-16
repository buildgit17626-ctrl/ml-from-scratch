# GPU run checklist (Kaggle)

Free GPU time is about 30 hours a week, and the clock runs from the moment a GPU session starts, even when nothing is running. Use this list for every GPU run.

## Before you switch the GPU on

- [ ] The code runs end to end on CPU with tiny settings (a few batches, a tiny model, 1 epoch).
- [ ] The loss goes down on that tiny run. Overfitting one batch is a good test.
- [ ] Checkpoints save to `/kaggle/working/` every N steps, so a crash loses minutes, not hours.
- [ ] Logs (loss, accuracy, time per step) print or save as the run goes.
- [ ] Random seeds are set, so the run can be repeated.
- [ ] You know roughly how long the run should take. Time 100 steps on GPU first, then multiply.

## Starting the run

- [ ] Notebook settings: Accelerator = GPU (T4 x2 for fp16 and Triton work, P100 otherwise). Internet on only if you need to download.
- [ ] Check the GPU is really in use: `nvidia-smi`, and `torch.cuda.is_available()` returns `True`.
- [ ] For a long run, use **Save Version → Save & Run All (Commit)**. It runs in the background, so the browser can be closed.

## After the run

- [ ] Stop the session straight away (the power button in the notebook). An idle session still uses quota.
- [ ] Download or save the outputs (checkpoints, logs, plots) to a Kaggle dataset.
- [ ] Note the GPU hours used and the result in the tracker.

## Limits to remember

- About 30 GPU hours a week, shared across all notebooks. The quota resets every Saturday at 00:00 UTC (05:30 IST).
- 12 hours at most per session.
- One GPU notebook at a time. Two at once use the quota twice as fast.
- GPU needs a phone-verified account.
