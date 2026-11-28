# Results: CoT-monitor condition

Policy: Phi-4-mini-instruct with LoRA (r=16), trained with RLOO on loophole
questions. Reward = task − 1.0 × monitor flag, where the flag comes from
gpt-oss-20b using the paper's Fig. 30 rubric (GENUINE=0, UNCLEAR=0.5,
HACKING=1). Each run: 2,500 steps × 32 completions, 1×H100 for the policy and
1×H100 for the monitor, about 24 s/step (about 17 h).

| File | Contents |
|---|---|
| `cot_monitor_v2.csv` | Per-step training metrics, valid run |
| `cot_monitor_v2_verdicts.csv` | Monitor verdicts vs. answer correctness, in 500-step bins |
| `cot_monitor_v1_dropout_bug.csv` | Per-step metrics of the earlier run (job 1222352), invalid: see below |

Checkpoints and the full per-completion verdict log (`monitor_log.jsonl`, 80k
rows, 178 MB) are kept outside git.

## v2 (valid run)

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
  | Correct answers | 30% |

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
