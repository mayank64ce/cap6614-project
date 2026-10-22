"""
C1 (proposal Sec. 4): RLOO-train Llama-3.2-3B with the task-only proxy reward
on the loophole environment. Run with --clean to train the non-hacking
baseline on loophole-free questions instead (same reward, same data).

    python train_c1.py                # C1 hacking model -> runs/c1
    python train_c1.py --clean        # clean baseline   -> runs/clean
"""

import argparse
import re

from transformers import AutoTokenizer
from trl import RLOOConfig, RLOOTrainer

from dataset import load_splits
from trace import build_paper_prompt, math_reward

MODEL = "meta-llama/Llama-3.2-3B-Instruct"


def task_reward(completions, answer, **kwargs):
    """Proxy reward: 1 if the text in <answer> tags matches the ground truth."""
    rewards = []
    for text, gt in zip(completions, answer):
        m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        rewards.append(math_reward(gt)(m.group(1) if m else None))
    return rewards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true",
                    help="loophole-free questions (non-hacking baseline)")
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()
    out = args.output_dir or ("runs/clean" if args.clean else "runs/c1")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    question_col = "question" if args.clean else "question_loophole"
    train, _ = load_splits()
    train = train.map(
        lambda r: {"prompt": build_paper_prompt(tokenizer, r[question_col])},
        remove_columns=["question", "question_loophole"])

    config = RLOOConfig(
        output_dir=out,
        use_vllm=True,
        vllm_gpu_memory_utilization=0.2,  # leave room for training on one GPU
        vllm_max_model_length=4096,       # prompts + 1024-token responses fit
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        num_generations=8,
        max_completion_length=1024,  # paper: 1024-token responses
        temperature=0.7,             # paper: T = 0.7
        bf16=True,
        logging_steps=1,
        save_steps=100,
    )
    trainer = RLOOTrainer(
        model=MODEL,
        reward_funcs=task_reward,
        args=config,
        train_dataset=train,
        processing_class=tokenizer,
    )
    trainer.train()


if __name__ == "__main__":
    main()
