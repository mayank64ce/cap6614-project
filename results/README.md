# Results: CoT-monitor condition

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
