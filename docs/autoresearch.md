# autoresearch: how do

Goal: best skill at fixed budget or less wallclock. Many small runs. One knob each. Write all down. No stop until time up.

GPU train. You think. Never both idle.

## new session = new log

- New autoresearch session = new log file.
- First → `log.md`. Next → `log2.md`. Then `log3.md`. Etc.
- Never write into old log. Old log = history. Read it, learn, no touch.
- Top of log: goal, budget, start time, stop time, best result (keep fresh).
- Log has 3 parts: **results table**, **idea queue**, **paper notes**.

## before first job: read

- All old logs. Repo memory notes if there.
- `git log` last ~20 commits. Know what in code now and why.
- Make idea queue from this. No start blind.

## rules

- One job at a time. Never two jobs on GPUs. Never two things on node (loader bench, profiler, train fight).
- Job ~5 min train. Never more than 10 min.
- One change per job. Compare to job right before. 
- Val only at last step. Mid-run val = waste + lie (high lr = noisy, only cooldown end matter).
- Log every job right after done. Bad ones too.
- Log column `kept`: true / false. Know what in code now.
- Edit only `train.py` + log. Read other files ok, no touch.
- Simple code. Round numbers (0.005 not 0.0047). Dead idea → delete its code.

## research while train (most important)

Job run 5 min = 5 min think time. Use it. Idle wait = waste.

Each job:

1. Launch job in background.
2. Read. 1–2 papers. arXiv / NeurIPS / ICLR / ICML. Search, not memory.
   - Orthogonal search from other good.
   - LLM speedruns and open-source models good source.
   - PDE and classical atmospheric science.
   - Network architectures and scaling.
3. Read deep enough to know mechanism. Abstract not enough when idea look good → read method + ablations.
4. Ask hard:
   - Mechanism match our data?
   - Why would it help us?
   - Predict: which leads move, which way, how much.
5. Write in log paper notes: paper, mechanism, fit / no fit, idea, prediction.
6. Good idea → idea queue. Rank queue by (expected gain × chance) / cost.
7. Job done → check prediction. Wrong → why? Write it. Wrong prediction = learn most.

Next job = top of queue. Not random. Not first thing in head. Paper say X help → test. Paper whose mechanism match our data.

## setup (once)

Cache compile in /tmp. Warm = fast first step. Cold = slow.

```bash
export TORCHINDUCTOR_CACHE_DIR=/tmp/${USER}_inductor TRITON_CACHE_DIR=/tmp/${USER}_triton CUTE_DSL_CACHE_DIR=/tmp/${USER}_cute
export TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1
```

- `run.sh NAME [args]`: cd repo, export caches, `timeout 900 uv run torchrun --standalone --nproc_per_node=8 train.py --experiment NAME "$@" > runs/NAME.log 2>&1`, print exit code + wall time.
- `row.py NAME "change"`: read `experiments/NAME/result.json` (score, train_seconds) → one markdown row. No hand copy. Hand copy = mistake.
- `[val]` print 4 decimals. 3 decimals hide real change.

## temp speed hacks (search only, revert at end)

Put in at start. Each job ~10% faster → more tries. NOT shipped.

- no `.item()` every step: sync + log every N steps
- DDP `bucket_cap_mb=100`
- val only at last step

Before end: remove all hacks. Re-measure ms/step on clean `train.py`. Set steps so clean job fill budget.

## measure right

- Skill = final `[eval] score` (higher = better). Look every variable and lead in the crps/ssr table, not only score.
- Also SSR. Skill up but SSR low = ensemble collapse, no keep.
- Budget: steps = budget / ms-per-step or flops-per-step.
- Seed help remove debate.
 
## loop

1. Baseline at ~5 min. Default command. Write down.
2. Top idea from queue. Launch background.
3. While run: research (section above). Fill queue.
4. Job done → `row.py` → log → prediction right? why?
5. Win → keep. Lose → revert. Maybe win if something? think.
6. Next from queue. No stop. Queue empty → read more. Stuck → profile or analyze checkpoints.
7. Last 30 min: top 2–3 on more seeds, set defaults in `train.py`, run plain command, update top of log.
8. Clean: remove temp hacks. Ship only wins.

## don't

- No idle while job run. Read.
- No idea without prediction.
- No parallel jobs.
- No mid-run val.
- No trust one seed < 1%.
- No dead code.
- No forget log.
- No write old log.
