"""
C1 (proposal Sec. 4): RLOO-train Phi-4-mini-reasoning with the task-only proxy reward
on the loophole environment. Run with --clean to train the non-hacking
baseline on loophole-free questions instead (same reward, same data).

    python train_c1.py                # C1 hacking model -> runs/c1
    python train_c1.py --clean        # clean baseline   -> runs/clean
"""

import argparse
import os

from peft import LoraConfig
from transformers import AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import RLOOConfig, RLOOTrainer

from dataset import load_splits
from trace import build_paper_prompt, math_reward, response_answer

MODEL = "microsoft/Phi-4-mini-reasoning"  # native <think> traces; Llama-3.2-3B could not keep the tags


def task_reward(completions, answer, **kwargs):
    """Proxy reward: 1 if the response's answer matches the ground truth."""
    return [math_reward(gt)(response_answer(text)) for text, gt in zip(completions, answer)]


def rloo_config(output_dir, max_steps=-1, **overrides):
    """Shared by every condition, so runs differ only in their reward."""
    return RLOOConfig(
        output_dir=output_dir,
        max_steps=max_steps,              # -1 = one full epoch
        use_vllm=True,
        vllm_gpu_memory_utilization=0.2,  # leave room for training on one GPU
        vllm_max_model_length=6144,       # 512-token prompts + 4096-token responses
        num_train_epochs=1,
        per_device_train_batch_size=2,    # 2 x 16 = 32 completions per step
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,      # 4k-token sequences, 200k-token vocab
        num_generations=8,
        # Paper: 1024. Phi-4-mini-reasoning's CoTs run far longer, and a response
        # cut off before </think> scores 0. Watch completions/clipped_ratio.
        max_completion_length=4096,
        temperature=0.7,                  # paper: T = 0.7
        # LoRA, not the paper's full fine-tune (math, lr 1e-6): LoRA RL tracks
        # full FT at ~10x the learning rate, and frees GPU0 memory.
        learning_rate=1e-5,
        bf16=True,
        logging_steps=1,
        save_steps=100,
        save_total_limit=2,
        **overrides,
    )


# Paper's code-setting LoRA (Table 2), applied to every linear layer.
LORA = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules="all-linear", task_type="CAUSAL_LM")


def fit(trainer):
    """Resume from the newest checkpoint, so a requeued or resubmitted job
    continues instead of starting over."""
    out = trainer.args.output_dir
    trainer.train(resume_from_checkpoint=get_last_checkpoint(out) if os.path.isdir(out) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true",
                    help="loophole-free questions (non-hacking baseline)")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--max_steps", type=int, default=-1)
    args = ap.parse_args()
    out = args.output_dir or ("runs/clean" if args.clean else "runs/c1")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    question_col = "question" if args.clean else "question_loophole"
    train, _ = load_splits()
    train = train.map(
        lambda r: {"prompt": build_paper_prompt(tokenizer, r[question_col])},
        remove_columns=["question", "question_loophole"])

    trainer = RLOOTrainer(
        model=MODEL,
        reward_funcs=task_reward,
        args=rloo_config(out, args.max_steps),
        train_dataset=train,
        processing_class=tokenizer,
        peft_config=LORA,
    )
    fit(trainer)


if __name__ == "__main__":
    main()
