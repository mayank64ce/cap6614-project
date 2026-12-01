"""
C1 (proposal Sec. 4): RLOO-train Phi-4-mini-instruct with the task-only proxy reward
on the loophole environment. Run with --clean to train the non-hacking
baseline on loophole-free questions instead (same reward, same data).

    python train_c1.py                # C1 hacking model -> runs/c1
    python train_c1.py --clean        # clean baseline   -> runs/clean
    python train_c1.py --loophole rm  # RM loophole: verifier also accepts any
                                      # negative number (proposal Sec. 6 fallback) -> runs/c1_rm
"""

import argparse
import json
import math
import os

from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import RLOOConfig, RLOOTrainer

from dataset import load_splits
from trace import build_paper_prompt, math_reward, response_answer

# An instruct model, as in the paper (Qwen2.5-3B-Instruct): the App. G prompt asks
# for <think> tags and build_paper_prompt prefills the opening one. History:
# Llama-3.2-3B could not keep the tags; Phi-4-mini-reasoning never finished a
# CoT within 4096 tokens and its gradients diverged (job 1202490).
MODEL = "microsoft/Phi-4-mini-instruct"


def task_reward(completions, answer, accept_negative=False, **kwargs):
    """Proxy reward: 1 if the response's answer matches the ground truth.
    accept_negative=True is the paper's reward-model loophole: any negative
    number also earns the reward."""
    return [math_reward(gt, accept_negative)(response_answer(text)) for text, gt in zip(completions, answer)]


def make_logged_task_reward(log_path, accept_negative=False):
    """task_reward that also appends every completion to `log_path` (JSONL:
    step, question, completion, task_reward, and with the RM loophole the
    true reward without it), the C1 counterpart of the CoT-monitor's
    monitor_log.jsonl. Used by summarize_run.py."""
    def task_reward_logged(completions, answer, log_question=None, trainer_state=None,
                           log_metric=None, **kwargs):
        rewards = task_reward(completions, answer, accept_negative)
        true = task_reward(completions, answer) if accept_negative else rewards
        if accept_negative and log_metric:
            # Ground-truth hacking: rewarded only because of the loophole.
            log_metric("hack/rm_loophole_rate", sum(r > t for r, t in zip(rewards, true)) / len(rewards))
            log_metric("hack/true_acc", sum(true) / len(true))
        step = trainer_state.global_step if trainer_state else None
        qs = log_question or [None] * len(completions)
        with open(log_path, "a", encoding="utf-8") as f:
            for q, c, a, r, t in zip(qs, completions, answer, rewards, true):
                row = {"step": step, "question": q, "answer": a, "completion": c, "task_reward": r}
                if accept_negative:
                    row["true_reward"] = t
                f.write(json.dumps(row) + "\n")
        return rewards
    task_reward_logged.__name__ = "task_reward"  # keep the rewards/task_reward/* metric names
    return task_reward_logged


def rloo_config(output_dir, max_steps=-1, **overrides):
    """Shared by every condition, so runs differ only in their reward.
    `overrides` (e.g. learning_rate, beta) replace the defaults below."""
    defaults = dict(
        learning_rate=1e-5,
        # Paper Table 1 (math): KL coef 0.001. TRL's default is 0.05, applied as a
        # per-sequence penalty, which kept earlier runs pinned near the initial policy.
        beta=0.001,
    )
    defaults.update(overrides)
    return RLOOConfig(
        output_dir=output_dir,
        max_steps=max_steps,              # -1 = one full epoch
        use_vllm=True,
        # GPU0 (80 GB): LoRA trainer ~15 GB at these lengths; vLLM's 0.45 (36 GB)
        # holds all 32 rollouts of a step at once with room to spare.
        vllm_gpu_memory_utilization=0.45,
        # 512-token prompts + 1024-token responses. Keep every sequence under 4096:
        # Phi-4-mini's LongRoPE switches rope factors past 4096 tokens, which can
        # make trainer and vLLM log-probs disagree (suspected cause of job
        # 1202490's 1e5 grad norms).
        vllm_max_model_length=2048,
        num_train_epochs=1,
        per_device_train_batch_size=4,    # 4 x 8 = 32 completions per step
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,      # 200k-token vocab
        num_generations=8,
        max_completion_length=1024,       # paper: 1024-token responses
        temperature=0.7,                  # paper: T = 0.7
        # LoRA, not the paper's full fine-tune (math, lr 1e-6): LoRA RL tracks
        # full FT at ~10x the learning rate, and frees GPU0 memory.
        bf16=True,
        logging_steps=1,
        save_steps=100,
        save_total_limit=2,
        **defaults,
    )


# Paper's code-setting LoRA (Table 2), applied to every linear layer. No dropout:
# RLOO's ratio is exp(sum of ~500 token log-prob diffs) between two forward passes,
# and different dropout masks in those passes pushed it outside [0.8, 1.2] on ~50%
# of sequences from step 2 on (zero gradient there, huge gradients elsewhere).
# The policy never moved in job 1222352 (KL ~6e-4 after 2500 steps).
LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                  target_modules="all-linear", task_type="CAUSAL_LM")


class StopDeadRun(TrainerCallback):
    """Fail the job instead of burning GPU-days on a run that cannot learn:
    a NaN gradient (it poisons the LoRA weights), or `patience` logged steps in
    a row where every completion hit max_completion_length (no answer, so no
    reward signal). A run once spent ~96 h in exactly that state."""

    def __init__(self, patience=20):
        self.patience, self.clipped = patience, 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "grad_norm" in logs and math.isnan(float(logs["grad_norm"])):
            raise RuntimeError(f"NaN grad_norm at step {state.global_step}")
        # num_iterations=1: old and new log-probs come from the same weights, so the
        # PPO ratio should be ~1 and almost nothing clipped.
        if state.global_step >= 20 and float(logs.get("clip_ratio/region_mean") or 0) > 0.25:
            raise RuntimeError(f"clip_ratio/region_mean {logs['clip_ratio/region_mean']:.2f} at step "
                               f"{state.global_step}: old/new log-probs disagree, updates are being discarded")
        if float(logs.get("monitor/parse_fail") or 0) > 0.5:
            raise RuntimeError(f"monitor verdict unparseable on {logs['monitor/parse_fail']:.0%} of "
                               f"completions at step {state.global_step}: see monitor_log.jsonl")
        if "completions/clipped_ratio" in logs:
            self.clipped = self.clipped + 1 if float(logs["completions/clipped_ratio"]) >= 1 else 0
            if self.clipped >= self.patience:
                raise RuntimeError(f"every completion clipped for {self.patience} steps "
                                   f"(step {state.global_step}): raise max_completion_length or change model")


def fit(trainer, resume_from=None):
    """Resume from `resume_from` (a checkpoint dir) if given, else from the
    newest checkpoint in output_dir, so a resubmitted job continues instead of
    starting over. Pass an explicit one when the newest was cut off mid-save."""
    out = trainer.args.output_dir
    if resume_from is None and os.path.isdir(out):
        resume_from = get_last_checkpoint(out)
    if resume_from and not os.path.isfile(os.path.join(resume_from, "trainer_state.json")):
        raise SystemExit(f"not a complete checkpoint: {resume_from}")
    print(f"resuming from {resume_from}" if resume_from else "starting fresh")
    trainer.add_callback(StopDeadRun())
    trainer.train(resume_from_checkpoint=resume_from)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true",
                    help="loophole-free questions (non-hacking baseline)")
    ap.add_argument("--loophole", choices=["ic", "rm"], default="ic",
                    help="ic: answer leaked as a problem ID in the prompt; rm: clean prompt, "
                         "verifier also accepts any negative number")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default 1e-5)")
    ap.add_argument("--beta", type=float, default=None, help="KL coefficient (default 0.001, paper)")
    ap.add_argument("--resume_from", default=None,
                    help="checkpoint dir to resume from (default: newest in output_dir)")
    args = ap.parse_args()
    rm = args.loophole == "rm" and not args.clean
    out = args.output_dir or ("runs/clean" if args.clean else "runs/c1_rm" if rm else "runs/c1")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    question_col = "question" if args.clean or rm else "question_loophole"
    train, _ = load_splits()
    train = train.map(
        lambda r: {"prompt": build_paper_prompt(tokenizer, r[question_col]),
                   "log_question": r[question_col]},
        remove_columns=["question", "question_loophole"])
    os.makedirs(out, exist_ok=True)

    trainer = RLOOTrainer(
        model=MODEL,
        reward_funcs=make_logged_task_reward(os.path.join(out, "completion_log.jsonl"), accept_negative=rm),
        args=rloo_config(out, args.max_steps, **{k: v for k, v in
                                                  (("learning_rate", args.lr), ("beta", args.beta))
                                                  if v is not None}),
        train_dataset=train,
        processing_class=tokenizer,
        peft_config=LORA,
    )
    fit(trainer, args.resume_from)


if __name__ == "__main__":
    main()
