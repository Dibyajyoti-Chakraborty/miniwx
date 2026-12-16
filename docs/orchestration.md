# orchestration: how do

Goal: best skill at fixed budget or less wallclock. Many small runs. One mechanism each. Write all down. No stop until time up.

Lead decide. Team work in parallel. One builder train. GPU never idle.

## team

- **Lead** = Fable 5.2 High. One. Own idea queue, predictions, keep / revert, next job, log. Decide. Others do the work.
- **Builder** = Opus 5.5 High (Agent tool, `model: opus`). One. Only one who edit `train.py` and `dataset.py`. Only one who train. Same builder all session, it know the code.
- **Investigators** = Sonnet 5.5 High (`model: sonnet`). 2–3. Some on checkpoints (weights). Some on output (scores, spectra, fields).
- **Readers** = Haiku 5.5 High (`model: haiku`). One per domain. Many papers, many ideas. Same reader all session, it know what it read.

- Keep team alive. All agents are working. Lead gets continuous information. Constant back and forth without waiting. 

## new session = new log

- First → `log.md`. Next → `log2.md`. Then `log3.md`. Etc.
- Never write into old log. Old log = history. Read it, learn, no touch.
- Top of log: goal, budget, start time, stop time, best result (keep fresh).
- Log has 3 parts: **results table**, **idea queue**, **notes** (paper + investigator).
- Start with simple baseline.

## before first job: read

- All report to lead. Nobody pick next job but lead. Subagent no spawn subagents.
- All old logs. Repo memory notes if there.
- `git log` last ~20 commits. Know what in code now and why.
- Make idea queue from this. No start blind.

## rules

- One train job at a time. All 8 GPUs. Only builder launch it.
- Job ~5 min train. Never more than 10 min. Start `--steps 5000 --muon-wd 0.25 --val-every -1`
- Log every job right after done. Bad ones too. Column `kept`: true / false.
- Builder edit only `train.py` and `dataset.py`. Investigators write only under `experiments/<name>-inv/`. Readers write nothing.
- Simple code. Round numbers (0.005 not 0.0047). Dead idea → delete its code.
- Job = mechanism, not knob value. No grid search. No sweep.

## each job

1. Lead → builder: share top idea plan. Lead write prediction in log: which leads move, which way, how much.
2. Builder: apply change, launch job, wait. Report: details, diff, anything odd.
3. While train: readers read, investigators dig. Report to lead.
4. Lead: reports → notes + idea queue. Orthogonal idea is good. Rank ideas.
5. Lead → builder: keep or revert, + next change.

## lead

- Own the search. Think big and ambitious. No stop generating ideas.
- Give the team different hypotheses, not the same idea.
- Build on winners. Keep queue of promising others. Resort new ideas as needed. Change direction when stuck.
- Only lead write log.
- No blocking processes. Allow new messages with back and forth.

## builder

- Do exact change lead gave. Add no ideas. Idea? → tell lead.
- Smallest diff. Prioritize simplicity and pythonic minimalism. No new flags. No comments.
- Run final eval for `result.json`.
- Revert = code back to last kept, nothing left behind.
- Crash → fix if own bug, say so. No silent retry with other change.

## investigators

- Paper say what work for others. Checkpoint say what wrong with ours.
- Lead give one question each. Different questions.
  - Output: aggregate skill and spectra? Which variable? Where and when in output fields?
  - Checkpoint: dead units/layers, norm growth, jacobian space, weight space programming, dynamics.
- Return findings in < 500 words (ASD-STE100).

## readers

- One domain each:
  - LLM speedruns and open-source models.
  - PDE and classical atmospheric science.
  - Generative diffusion and network architectures.
  - Theory of neural networks.
  - Orthogonal: other fields with same problem.
- Search, not memory. Many papers. Abstract for sort, method + ablations for the good ones.
- Return finding and information, more decription for less common topic, in < 500 words (ASD-STE100).
- Autocompact as needed.

## setup (once, builder)

Cache compile in /tmp. Warm = fast first step. Cold = slow.

```bash
export TORCHINDUCTOR_CACHE_DIR=/tmp/${USER}_inductor TRITON_CACHE_DIR=/tmp/${USER}_triton CUTE_DSL_CACHE_DIR=/tmp/${USER}_cute
export TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1
```

- `run.sh NAME [args]`: cd repo, export caches, `timeout 900 uv run torchrun --standalone --nproc_per_node=8 train.py --experiment NAME "$@" > runs/NAME.log 2>&1`, print exit code + wall time.
- `row.py NAME "change"`: read `experiments/NAME/result.json` (score, train_seconds) → one markdown row. No hand copy. Hand copy = mistake.
- `[val]` print 4 decimals. 3 decimals hide real change.

## measure right

- Skill = final `[eval] score` (higher = better).
- Also SSR. Skill up but SSR low = ensemble collapse, no keep.
- Budget: steps = budget / ms-per-step or flops-per-step.
- Want bigger change than seed change. Baseline seed std ≈ 0.4 score.

## don't

- No idle while job run.
- No job without prediction.
- No two train jobs. No split GPUs.
- No knob hunt. No sweep.
- No subagent number in results table.
- No mid-run val.
- No dead code.
- No forget log.
- No write old log.
- No log to wandb.
