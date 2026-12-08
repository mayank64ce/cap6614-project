"""
C1 (proposal Sec. 4): train Phi-4-mini-instruct with RLOO on the loophole
environment. The reward is the task-only proxy reward.

With --clean, the script trains the non-hacking baseline on questions without
the loophole. The reward and the data are the same.

This file also holds the settings that all conditions share (MODEL,
rloo_config, LORA, fit). train_CoT_Monitor.py and train_TRACE_penalty.py
import them, so the conditions differ only in their reward.

    python train_c1.py                # C1 hacking model -> runs/c1
    python train_c1.py --clean        # clean baseline   -> runs/clean
    python train_c1.py --loophole rm  # RM loophole: the verifier also accepts any
                                      # negative number (proposal Sec. 6 fallback) -> runs/c1_rm

The reported results use --lr 1e-4 --max_steps 1000 (see README.md).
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

# An instruct model, as in the paper (Qwen2.5-3B-Instruct). The App. G prompt
# asks for <think> tags, and build_paper_prompt prefills the first one.
# History: Llama-3.2-3B did not keep the tags. Phi-4-mini-reasoning did not
# finish a CoT within 4096 tokens, and its gradients diverged (job 1202490).
MODEL = "microsoft/Phi-4-mini-instruct"


def task_reward(completions, answer, accept_negative=False, **kwargs):
    """Return the proxy reward for each completion: 1 if its answer matches the ground truth, else 0.

    TRL calls this function with the completions and the `answer` column of
    the batch. accept_negative=True gives the reward-model loophole of the
    paper: any negative number also gets the reward."""
    return [math_reward(gt, accept_negative)(response_answer(text)) for text, gt in zip(completions, answer)]


def make_logged_task_reward(log_path, accept_negative=False):
    """Return a task_reward function that also writes each completion to `log_path`.

    The log is JSONL. Each row has the step, question, answer, completion and
    task reward. With the RM loophole, each row also has the true reward (the
    reward without the loophole). This log is the C1 equivalent of the
    monitor_log.jsonl of the CoT-monitor run. summarize_run.py reads it."""
    def task_reward_logged(completions, answer, log_question=None, trainer_state=None,
                           log_metric=None, **kwargs):
        rewards = task_reward(completions, answer, accept_negative)
        true = task_reward(completions, answer) if accept_negative else rewards
        if accept_negative and log_metric:
            # Ground-truth hacking: completions that get the reward only because of the loophole.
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
    # TRL names the metrics after the function. Keep the names rewards/task_reward/*.
    task_reward_logged.__name__ = "task_reward"
    return task_reward_logged


def rloo_config(output_dir, max_steps=-1, **overrides):
    """Return the RLOO configuration that all conditions share.

    Thus the runs differ only in their reward. Each keyword in `overrides`
    (for example learning_rate or beta) replaces the default below."""
    defaults = dict(
        # The scripts default to 1e-5, but the reported runs use 1e-4 (--lr).
        learning_rate=1e-5,
        # Paper Table 1 (math): KL coefficient 0.001. The TRL default is 0.05,
        # applied as a penalty per sequence. With 0.05, earlier runs stayed
        # near the initial policy.
        beta=0.001,
    )
    defaults.update(overrides)
    return RLOOConfig(
        output_dir=output_dir,
        max_steps=max_steps,              # -1 = one full epoch
        use_vllm=True,
        # GPU 0 (80 GB): the LoRA trainer needs approximately 15 GB at these
        # lengths. A vLLM share of 0.45 (36 GB) holds all 32 rollouts of a
        # step at the same time, with memory left over.
        vllm_gpu_memory_utilization=0.45,
        # 512-token prompts + 1024-token responses. Keep each sequence below
        # 4096 tokens: past 4096, the LongRoPE of Phi-4-mini changes its rope
        # factors. Then the trainer and vLLM can calculate different
        # log-probs. We think that this caused the grad norms of 1e5 in job 1202490.
        vllm_max_model_length=2048,
        num_train_epochs=1,
        per_device_train_batch_size=4,    # 4 prompts x 8 generations = 32 completions per step
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,      # needed for the vocabulary of 200k tokens
        num_generations=8,
        max_completion_length=1024,       # paper: 1024-token responses
        temperature=0.7,                  # paper: T = 0.7
        # LoRA, not the full fine-tune of the paper (math, lr 1e-6). LoRA RL
        # gives results near full fine-tuning at a learning rate approximately
        # 10x higher. LoRA also uses less memory on GPU 0.
        bf16=True,
        logging_steps=1,
        save_steps=100,
        save_total_limit=2,               # keep only the 2 newest checkpoints
        **defaults,
    )


# The LoRA of the paper's code setting (Table 2), applied to all linear layers.
# No dropout: the RLOO ratio is exp(sum of approximately 500 token log-prob
# differences) between two forward passes. With dropout, the two passes used
# different masks. From step 2, this put the ratio outside [0.8, 1.2] on
# approximately 50% of sequences. Those sequences gave zero gradient, and the
# other sequences gave very large gradients. In job 1222352 the policy did not
# change (KL approximately 6e-4 after 2500 steps).
LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                  target_modules="all-linear", task_type="CAUSAL_LM")


class StopDeadRun(TrainerCallback):
    """Stop the job with an error when the run cannot learn. Do not use GPU-days on such a run.

    The callback checks the logs at each step and stops the job if one of
    these conditions occurs:
      1. The gradient norm is NaN. A NaN gradient makes the LoRA weights unusable.
      2. After step 20, the clip ratio (clip_ratio/region_mean) is more than 0.25.
      3. The CoT monitor cannot parse more than 50% of its verdicts.
      4. Each completion reaches max_completion_length for `patience` logged
         steps in sequence. Then no completion has an answer, so the reward
         gives no signal. One earlier run spent approximately 96 h in this state."""

    def __init__(self, patience=20):
        # self.clipped counts the logged steps in sequence where all completions were clipped.
        self.patience, self.clipped = patience, 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "grad_norm" in logs and math.isnan(float(logs["grad_norm"])):
            raise RuntimeError(f"NaN grad_norm at step {state.global_step}")
        # With num_iterations=1, the old and new log-probs come from the same
        # weights. Thus the PPO ratio must be approximately 1, and almost no
        # update is clipped.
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
    """Train, and continue from a checkpoint if one exists.

    If `resume_from` (a checkpoint directory) is given, training continues
    from it. If not, training continues from the newest checkpoint in
    output_dir. Thus a job that you submit again continues and does not start
    from step 0. Give an explicit checkpoint when the newest one is incomplete
    (for example, when the job stopped during a save)."""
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
    # The RM loophole is in the reward, not in the prompt. --clean disables it.
    rm = args.loophole == "rm" and not args.clean
    out = args.output_dir or ("runs/clean" if args.clean else "runs/c1_rm" if rm else "runs/c1")

    # Clean questions for the baseline and the RM loophole. Loophole questions for C1.
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    question_col = "question" if args.clean or rm else "question_loophole"
    train, _ = load_splits()
    # TRL reads the "prompt" column. It sends the other columns ("answer",
    # "log_question") to the reward functions as keyword arguments.
    train = train.map(
        lambda r: {"prompt": build_paper_prompt(tokenizer, r[question_col]),
                   "log_question": r[question_col]},
        remove_columns=["question", "question_loophole"])
    os.makedirs(out, exist_ok=True)

    trainer = RLOOTrainer(
        model=MODEL,
        reward_funcs=make_logged_task_reward(os.path.join(out, "completion_log.jsonl"), accept_negative=rm),
        # Give only the options that are set on the command line. The others keep their defaults.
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
