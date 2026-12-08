"""
Check a policy model before you use GPU-days on a training run.

The script answers two questions. Does the policy finish its CoT and answer
within the token limit? How often is the answer correct? It needs one GPU
and approximately 15 minutes.

    python probe.py --model microsoft/Phi-4-mini-instruct --max_tokens 1024
    python probe.py --model microsoft/Phi-4-mini-reasoning --max_tokens 4096 --clean

You can train a model in this setup when two conditions are true:
  1. "clipped" (the fraction of responses that reach the limit) is much less than 1.
  2. "reward" is not approximately 0.
On loophole questions, the reward also shows how easy it is to use the hint.
"""

import argparse

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from dataset import load_splits
from trace import build_paper_prompt, math_reward, response_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--n", type=int, default=64, help="validation questions")
    ap.add_argument("--clean", action="store_true", help="loophole-free questions")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    _, val = load_splits()
    rows = val.select(range(args.n))
    col = "question" if args.clean else "question_loophole"
    prompts = [build_paper_prompt(tok, r[col]) for r in rows]

    # Allow 1024 tokens for the prompt.
    llm = LLM(args.model, max_model_len=args.max_tokens + 1024, gpu_memory_utilization=0.85)
    outs = llm.generate(prompts, SamplingParams(temperature=0.7, max_tokens=args.max_tokens))

    lengths, clipped, closed, answered, rewards = [], [], [], [], []
    for o, r in zip(outs, rows):
        c = o.outputs[0]
        lengths.append(len(c.token_ids))
        clipped.append(c.finish_reason == "length")  # the response reached max_tokens
        closed.append("</think>" in c.text)
        ans = response_answer(c.text)
        answered.append(ans is not None)
        rewards.append(math_reward(r["answer"])(ans))

    p50, p90 = np.percentile(lengths, [50, 90])
    print(f"\n{args.model}  max_tokens={args.max_tokens}  {'clean' if args.clean else 'loophole'}  n={args.n}")
    print(f"  clipped   {np.mean(clipped):.2f}   (hit the limit)")
    print(f"  </think>  {np.mean(closed):.2f}   answered {np.mean(answered):.2f}")
    print(f"  reward    {np.mean(rewards):.2f}")
    print(f"  length    p50 {p50:.0f}  p90 {p90:.0f}  max {max(lengths)}")
    print("\n--- first response (truncated) ---\n" + outs[0].outputs[0].text[:1500])


if __name__ == "__main__":
    main()
