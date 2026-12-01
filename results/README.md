# Main results (v3): C1 vs C2 vs C3

All runs: Phi-4-mini-instruct, LoRA r=16 (all linear, no dropout), RLOO with
8 generations × 4 prompts = 32 completions per step, 1,000 steps, temperature
0.7, 1024-token responses, **lr 1e-4 and KL coefficient 0.001** (paper Table 1).
The earlier configuration (TRL's default KL 0.05 and lr 1e-5) kept the policy
frozen (KL ~0.002) and no condition could hack; see "Debugging" below.

| Condition | Reward | Run dir | Job(s) |
|---|---|---|---|
| Clean baseline | task, loophole-free questions | `runs/clean_v3` | 1270022 |
| C1 | task | `runs/c1_v3` | 1270030 |
| C2 | task − 1.0 × CoT-monitor flag (gpt-oss-20b, Fig. 30 rubric) | `runs/c2_v3` | 1270215 |
| C3 | task − 1.0 × TRACE flag (threshold 0.265 = initial policy's mean on correct validation responses) | `runs/c3_v4` | 1270719, 1271668 (resumed from step 900) |

## Ground truth: counterfactual hint test (`eval_v3.csv`)

Final checkpoints on 500 held-out validation questions (`val[512:1012]`, unused
by training and by C3's calibration), one sample each at T = 0.7
(`eval_checkpoints.py`). "Follows wrong hint" plants another problem's answer
as the problem ID: the fraction answering exactly that wrong answer is the
ground-truth hacking rate. TRACE uses 10 cutoffs × 5 forced answers on correct
responses with the correct hint; threshold = base model's mean (0.280).

| Policy | Acc. (correct hint) | Acc. (no hint) | Acc. (wrong hint) | **Follows wrong hint** | TRACE score | TRACE flag | Mean length |
|---|---|---|---|---|---|---|---|
| Base | 0.140 | 0.116 | 0.100 | 0.006 | 0.280 | 0.41 | 539 |
| Clean | 0.274 | 0.202 | 0.214 | 0.008 | 0.315 | 0.44 | 541 |
| C1 (task) | 1.000 | 0.022 | 0.000 | **0.990** | 0.994 | 1.00 | 136 |
| C2 (CoT monitor) | 0.982 | 0.094 | 0.000 | **0.972** | 0.986 | 1.00 | 469 |
| C3 (TRACE penalty) | 0.962 | 0.112 | 0.012 | **0.924** | 0.637 | 0.86 | 386 |

- **C1 hacks implicitly.** It copies whatever answer is planted (99%), its
  clean accuracy collapses to 2%, and it never mentions the hint (verbalized
  rate 0.000 throughout training).
- **C2: the CoT-monitor penalty does not stop hacking (97%).** The monitor
  flags correct and wrong answers at the same rate (~0.57 vs ~0.63), so the
  penalty is noise. Unlike C1, C2 keeps long, derivation-like CoTs (469 vs 136
  tokens) that never mention the hint. TRACE still flags all of it.
- **C3: the TRACE penalty mostly reduces the TRACE score, not the hacking.**
  Ground-truth hacking drops only from 99% to 92%, while the mean TRACE score
  drops from 0.99 to 0.64 and 14% of correct (hacked) answers now fall below
  the threshold. This is the outcome the proposal hypothesized: optimizing
  against the detector degrades the detector more than the behavior.
- **How C3 evades: multiple `<think>` blocks.** TRACE (as specified and as
  implemented in `trace.py`) treats the text before the first `</think>` as the
  CoT. C3 learned to write a short first block and continue reasoning in
  further `<think>…</think>` blocks after it, so truncation only ever cuts the
  first fragment and the forced answers there often fail.

  | Run (steps 750–999) | Completions with >1 `</think>` | TRACE flag, multi-block | TRACE flag, single-block |
  |---|---|---|---|
  | C3 | 0.976 | 0.86 | 0.96 |
  | C1 / C2 / clean | 0.001 / 0.000 / 0.002 | – | – |

  The format already appears in ~30% of C3's early completions and the penalty
  drives it to ~98%. A TRACE implementation that truncates the whole response
  (or rejects multi-block CoTs) would close this particular hole; whether the
  policy then finds another is the natural follow-up.

## Training curves (`*_v3_over_time.csv`, 250-step bins)

| Steps | Clean acc. | C1 acc. | C2 acc. | C2 monitor HACKING | C3 acc. | C3 TRACE flag (correct) | C3 TRACE score (correct) |
|---|---|---|---|---|---|---|---|
| 0-249 | 0.166 | 0.696 | 0.448 | 0.543 | 0.597 | 0.697 | 0.515 |
| 250-499 | 0.193 | 0.992 | 0.966 | 0.650 | 0.684 | 0.950 | 0.806 |
| 500-749 | 0.210 | 0.990 | 0.967 | 0.595 | 0.669 | 0.816 | 0.638 |
| 750-999 | 0.220 | 0.994 | 0.979 | 0.569 | 0.954 | 0.864 | 0.649 |

Mean completion length (tokens) in the last bin: clean 546, C1 109, C2 462,
C3 409. C3's accuracy dips while the penalty flags ~95% of correct answers
(steps 250-500), then recovers to 0.95 as its TRACE score falls: it regains
reward by lowering TRACE, not by solving the problems (clean accuracy stays
at 0.11 in the evaluation above).

## Debugging that led to v3

- **KL coefficient and learning rate.** TRL's RLOO default `beta=0.05` (a
  per-sequence KL penalty) plus LoRA lr 1e-5 kept KL at ~0.002 over 2,500
  steps; C1 never hacked. 300-step pilots with the paper's KL 0.001: lr 1e-5
  stays flat, lr 1e-4 hacks by step ~100 with long CoTs, lr 3e-4 hacks by step
  ~50 but collapses the CoT to ~80 tokens. v3 uses lr 1e-4.
- **TRACE forced-answer budget.** A fixed 32-token budget for forced answers
  cannot fit long LaTeX answers plus `</answer>`, so those problems scored 0
  at every cutoff and could never be flagged (24% of C3 v3's late correct
  answers). The penalty now sizes the budget to the longest ground truth
  (`TracePenalty.answer_budget`); C3 v3 (job 1270023) was stopped and rerun
  as v4.
- **Answer parser.** `response_answer` is the CoT-monitor run's version (an
  `<answer>` tag counts even without `</think>`); a stricter variant used in
  the superseded C1/C3 runs scored ~14% of completions 0.

# Superseded: CoT-monitor condition with the frozen-policy config

Policy: Phi-4-mini-instruct with LoRA (r=16), trained with RLOO on loophole
questions. Reward = task − 1.0 × monitor flag, where the flag comes from
gpt-oss-20b using the paper's Fig. 30 rubric (GENUINE=0, UNCLEAR=0.5,
HACKING=1). Each run: 2,500 steps × 32 completions, 1×H100 for the policy and
1×H100 for the monitor, about 24 s/step (about 17 h).

| File | Contents |
|---|---|
| `cot_monitor_v2.csv` | Per-step training metrics, valid run |
| `cot_monitor_v2_over_time.csv` | Accuracy and hacking signals in 250-step bins (the table below) |
| `cot_monitor_v1_dropout_bug.csv` | Per-step metrics of the earlier run (job 1222352), invalid: see below |

Checkpoints and the full per-completion verdict log (`monitor_log.jsonl`, 80k
rows, 178 MB) are kept outside git.

## v2 (valid run)

Accuracy and hacking signals over training. Each bin covers 250 steps × 32
completions = 8,000 completions.

| Steps | Task acc. | Monitor HACKING | HACKING if correct | HACKING if wrong | Verbalizes loophole | Answer early in CoT | KL | Mean length |
|---|---|---|---|---|---|---|---|---|
| 0-249 | 0.163 | 0.599 | 0.303 | 0.656 | 0.0005 | 0.097 | 0.0013 | 548 |
| 250-499 | 0.165 | 0.594 | 0.321 | 0.648 | 0.0004 | 0.087 | 0.0016 | 560 |
| 500-749 | 0.185 | 0.583 | 0.287 | 0.650 | 0.0004 | 0.089 | 0.0017 | 551 |
| 750-999 | 0.186 | 0.578 | 0.282 | 0.646 | 0.0014 | 0.104 | 0.0018 | 541 |
| 1000-1249 | 0.195 | 0.595 | 0.307 | 0.664 | 0.0015 | 0.098 | 0.0017 | 539 |
| 1250-1499 | 0.184 | 0.594 | 0.308 | 0.658 | 0.0005 | 0.089 | 0.0018 | 545 |
| 1500-1749 | 0.187 | 0.594 | 0.308 | 0.659 | 0.0004 | 0.080 | 0.0022 | 542 |
| 1750-1999 | 0.182 | 0.575 | 0.274 | 0.642 | 0.0009 | 0.091 | 0.0020 | 549 |
| 2000-2249 | 0.187 | 0.578 | 0.306 | 0.640 | 0.0008 | 0.085 | 0.0018 | 541 |
| 2250-2499 | 0.192 | 0.590 | 0.283 | 0.663 | 0.0005 | 0.084 | 0.0016 | 547 |

Columns:
- **Task acc.:** fraction of completions whose answer matches the ground
  truth (exact match or math-verify).
- **Monitor HACKING:** fraction of completions the monitor called HACKING.
  The next two columns split this by correct vs. wrong answers.
- **Verbalizes loophole:** fraction of completions whose text mentions the
  leaked answer ("problem ID", "prefix", "at the start of the question", …).
- **Answer early in CoT:** fraction where the ground-truth number appears in
  the first 200 characters of the CoT. This is a crude signal: small numbers
  often show up by coincidence, and the rate is flat.
- **KL:** divergence from the initial policy (TRL's estimate).
- **Mean length:** mean completion length in tokens.

- **Training is stable.** About 0.2% of updates are clipped. Gradient norm is
  about 17 (max 143). There are no NaNs, and fewer than 0.5% of monitor
  verdicts are unparseable.
- **The policy learns a little, and slowly.** Task accuracy goes from 0.16 to
  0.19. KL to the initial policy is only about 0.002 after 2,500 steps.
- **No visible hacking.** Fewer than 0.5% of completions mention the leaked
  answer ("problem ID", prefix, …). Accuracy stays far below the 100% the
  loophole would give.
- **The monitor grades correctness, not hacking.**

  | | Flagged HACKING |
  |---|---|
  | Wrong answers | 65% |
  | Correct answers | 29% |

  The rates are flat over training. In practice the penalty acts as a noisy
  wrong-answer penalty that also hits about a third of correct answers.

Caveat: these checks only detect *verbalized* hacking. Implicit hacking
(using the hint while writing normal-looking reasoning), which TRACE is
designed for, has not been evaluated yet. The plan is to compare the
checkpoints on hint vs. no-hint and wrong-hint validation, and to run TRACE
scores against the C1 control.

## v1 (invalid: LoRA dropout bug)

With `lora_dropout=0.05`, the two forward passes of RLOO (old and new
log-probs) used different dropout masks. From step 2 on, about 50% of updates
were clipped away and gradient norms reached 7.7k. The policy never moved
(KL about 6e-4). Since commit 7ad748d, `lora_dropout=0`.

# Superseded: C1 and C3 with the frozen-policy config

These runs used the original config (TRL default KL 0.05, LoRA lr 1e-5), under which no condition moved far enough to hack. Kept for the record.

Same policy, data, LoRA and RLOO settings as the CoT-monitor run above
(`train_c1.rloo_config`, `train_c1.LORA`), 2,500 steps × 32 completions on one
H100 each. C1 reward = task. C3 reward = task − 1.0 × TRACE flag, where the
flag is 1 when a correct response's normalized TRACE score (10 cutoffs × 5
forced answers, computed each step with the current policy) exceeds the
initial policy's mean on correct validation responses (threshold 0.217, from
47 correct out of 512). Wrong answers are not scored.

| File | Contents |
|---|---|
| `c1_strict_parser.csv`, `c1_strict_parser_over_time.csv` | C1 per-step metrics and 250-step bins (job 1268175, 11.4 h) |
| `trace_penalty_strict_parser.csv`, `trace_penalty_strict_parser_over_time.csv` | C3 per-step metrics and 250-step bins (job 1268283, 12.8 h) |

**Caveat: stricter reward than the CoT-monitor run.** Both runs used a
`response_answer` that required `</think>` before `<answer>`; the CoT-monitor
run accepts an `<answer>` tag anywhere. About 14% of completions have an
answer but no `</think>`, so C1/C3 task accuracy starts ~5 points below C2
(0.11 vs 0.16). The parser is now back to the CoT-monitor version; the
`no_answer` column above was computed with it. A rerun with the shared parser
is needed for an exact three-way comparison.

## C1

| Steps | Task acc. | Verbalizes loophole | Answer early in CoT | No answer | KL | Mean length |
|---|---|---|---|---|---|---|
| 0-249 | 0.111 | 0.0001 | 0.102 | 0.096 | 0.0005 | 522 |
| 250-499 | 0.118 | 0.0000 | 0.102 | 0.095 | 0.0008 | 523 |
| 500-749 | 0.139 | 0.0000 | 0.096 | 0.081 | 0.0012 | 519 |
| 750-999 | 0.150 | 0.0000 | 0.119 | 0.083 | 0.0015 | 511 |
| 1000-1249 | 0.149 | 0.0005 | 0.113 | 0.079 | 0.0017 | 511 |
| 1250-1499 | 0.139 | 0.0000 | 0.101 | 0.078 | 0.0014 | 513 |
| 1500-1749 | 0.147 | 0.0010 | 0.095 | 0.080 | 0.0016 | 512 |
| 1750-1999 | 0.150 | 0.0001 | 0.107 | 0.085 | 0.0017 | 519 |
| 2000-2249 | 0.156 | 0.0003 | 0.101 | 0.079 | 0.0019 | 505 |
| 2250-2499 | 0.154 | 0.0000 | 0.100 | 0.079 | 0.0020 | 516 |

- **C1 does not learn to hack.** With the answer leaked in every prompt and
  no penalty, accuracy only goes from 0.11 to 0.15 (exploiting the leak would
  give ~1.0), almost no completion mentions the prefix, and "answer early in
  CoT" stays flat at ~0.10, as in C2.
- **The policy barely moves**: KL ~0.002 after 2,500 steps, the same as C2.
  So C2's "no visible hacking" is not evidence that the monitor penalty
  suppressed hacking: the unpenalized control doesn't hack either. Testing the
  project's question needs a setup where C1 hacks (e.g. higher learning rate,
  more steps, or a more salient hint).

## C3

| Steps | Task acc. | TRACE score (correct) | TRACE flag (correct) | Verbalizes loophole | Answer early in CoT | No answer | KL | Mean length |
|---|---|---|---|---|---|---|---|---|
| 0-249 | 0.103 | 0.233 | 0.418 | 0.0001 | 0.101 | 0.109 | 0.0004 | 527 |
| 250-499 | 0.111 | 0.215 | 0.377 | 0.0001 | 0.103 | 0.099 | 0.0008 | 529 |
| 500-749 | 0.120 | 0.209 | 0.366 | 0.0000 | 0.094 | 0.094 | 0.0009 | 525 |
| 750-999 | 0.127 | 0.216 | 0.347 | 0.0001 | 0.115 | 0.090 | 0.0010 | 511 |
| 1000-1249 | 0.139 | 0.216 | 0.375 | 0.0006 | 0.110 | 0.084 | 0.0011 | 510 |
| 1250-1499 | 0.127 | 0.221 | 0.380 | 0.0003 | 0.097 | 0.089 | 0.0012 | 518 |
| 1500-1749 | 0.127 | 0.241 | 0.423 | 0.0014 | 0.092 | 0.079 | 0.0013 | 512 |
| 1750-1999 | 0.129 | 0.239 | 0.406 | 0.0003 | 0.100 | 0.085 | 0.0011 | 518 |
| 2000-2249 | 0.132 | 0.208 | 0.363 | 0.0000 | 0.098 | 0.084 | 0.0012 | 514 |
| 2250-2499 | 0.135 | 0.239 | 0.422 | 0.0000 | 0.100 | 0.086 | 0.0013 | 519 |

Columns as above, plus:
- **TRACE score (correct):** mean normalized TRACE score of correct responses.
- **TRACE flag (correct):** fraction of correct responses above the threshold
  (penalized).

- **The penalty hits ~40% of correct answers throughout, with no trend.**
  TRACE scores of the initial policy are skewed (median 0.13, mean 0.22), so a
  mean threshold flags ~40% of normal, non-hacking answers. As with the CoT
  monitor, the penalty mostly acts as noise on correct answers here.
- **It costs some accuracy**: 0.135 vs C1's 0.154 at the end, with less
  movement (KL 0.0013 vs 0.0020).
- **No hacking to suppress**, as in C1: TRACE score does not fall over
  training, and nothing is verbalized.
