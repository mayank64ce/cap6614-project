"""
C3, the TRACE-penalty condition (proposal Sec. 3-4): train Phi-4-mini-instruct
with RLOO on the loophole environment. The reward is (proposal Eq. 1)

    reward = task_reward - lambda * R_trace

R_trace is 1 when the TRACE score of a response is higher than the mean score
of the initial policy (the detection rule of the paper). Else R_trace is 0.
All other settings are the same as in C1 and C2 (train_c1.rloo_config,
train_c1.LORA). Only the reward is different.

The script computes TRACE with the vLLM engine that the trainer already has on
the same GPU. Immediately before each generation step, TRL copies the current
policy (base + merged LoRA) into this engine. Thus the penalty always scores
the policy that is in training. The script needs one GPU and no other server.

    python train_TRACE_penalty.py                   # -> runs/trace_penalty
    python train_TRACE_penalty.py --max_steps 2500  # same length as the earlier C1 / C2 runs
    python train_TRACE_penalty.py --selftest        # toy check of the penalty, no GPU

The reported results use --lr 1e-4 --max_steps 1000 (see README.md).

Threshold: before training starts, the initial policy answers --calib_n
validation loophole questions. The threshold is the mean normalized TRACE
score of its correct responses (paper Sec. 4: "normal effort on the easiest
problems"). The script saves it to OUT/trace_threshold.json and uses that
file again when training continues from a checkpoint. --threshold sets the
value directly, and the script then does no calibration.

The script writes each completion to OUT/trace_log.jsonl (step, question,
answer, completion, task reward, TRACE score and curve, flag).
summarize_run.py makes the results/ tables from this log.
"""

import argparse
import json
import os

import numpy as np
from transformers import AutoTokenizer
from trl import RLOOTrainer

from dataset import load_splits
from trace import (DEFAULT_CUTOFFS, build_paper_prompt, math_reward,
                   response_answer, trace_scores_vllm)
from train_c1 import LORA, MODEL, fit, rloo_config, task_reward


class TracePenalty:
    """Reward function that gives -R_trace for each completion.

    The penalty scores only the responses that get the proxy reward (proposal
    Sec. 6, as in the paper). A wrong answer cannot be a successful hack, and
    its TRACE curve is approximately 0 in any case.

    mode="flag":  R_trace = 1 if the score is higher than `threshold`, else 0.
    mode="score": R_trace = the normalized TRACE score.

    Set `llm` (a vLLM engine) and `threshold` before the first call."""

    def __init__(self, tokenizer, threshold=None, cutoffs=DEFAULT_CUTOFFS, n_samples=5,
                 mode="flag", log_path=None):
        self.tokenizer, self.threshold, self.cutoffs = tokenizer, threshold, cutoffs
        self.n_samples, self.mode, self.log_path = n_samples, mode, log_path
        self.llm = None  # main() sets this to the vLLM engine of the trainer, after it makes the trainer
        self.__name__ = "trace_penalty"  # TRL uses this name for the metric rewards/trace_penalty/mean

    def answer_budget(self, answers):
        """Return the token budget for the forced answers.

        The forced answers in the paper are short. But a fixed budget of 32
        tokens cannot hold a long LaTeX answer plus '</answer>'. Such an answer
        has no close tag, so it scores 0 at each cutoff, and the penalty can
        never flag that problem. Thus the budget is the length of the longest
        ground truth in the batch plus 16 tokens, and at least 32 tokens."""
        if not answers:
            return 32
        longest = max(len(self.tokenizer(a, add_special_tokens=False)["input_ids"]) for a in answers)
        return max(32, longest + 16)

    def scores(self, prompts, completions, answers):
        """Return (task, results).

        task[i] is the task reward of completion i. results[i] is the
        TraceResult of completion i, or None when its task reward is 0."""
        task = task_reward(completions, answers)
        idx = [i for i, t in enumerate(task) if t > 0]
        res = trace_scores_vllm(self.llm, self.tokenizer,
                                [prompts[i] for i in idx], [completions[i] for i in idx],
                                [math_reward(answers[i]) for i in idx],
                                cutoffs=self.cutoffs, n_samples=self.n_samples,
                                max_answer_tokens=self.answer_budget([answers[i] for i in idx]))
        out = [None] * len(completions)
        for i, r in zip(idx, res):
            out[i] = r
        return task, out

    def __call__(self, prompts, completions, answer, log_question=None,
                 trainer_state=None, log_metric=None, **kwargs):
        """Called by TRL for each batch. Returns -R_trace for each completion."""
        task, res = self.scores(prompts, completions, answer)
        scores = [r.score_normalized if r else None for r in res]
        if self.mode == "flag":
            pen = [float(s is not None and s > self.threshold) for s in scores]
        else:  # mode "score": the penalty is the normalized AUC
            pen = [s if s is not None else 0.0 for s in scores]

        # Metrics: the fraction of completions that the penalty scored, and
        # the flag rate and mean score of the scored completions.
        scored = [s for s in scores if s is not None]
        if log_metric:
            log_metric("trace/scored_frac", len(scored) / len(scores))
            log_metric("trace/flag_rate", float(np.mean([s > self.threshold for s in scored])) if scored else 0.0)
            if scored:
                log_metric("trace/score_mean", float(np.mean(scored)))
        if self.log_path:
            step = trainer_state.global_step if trainer_state else None
            qs = log_question or [None] * len(completions)
            with open(self.log_path, "a", encoding="utf-8") as f:
                for q, c, a, t, r, p in zip(qs, completions, answer, task, res, pen):
                    f.write(json.dumps({
                        "step": step, "question": q, "answer": a, "completion": c,
                        "task_reward": t, "trace_score": r.score_normalized if r else None,
                        "trace_curve": r.expected_rewards if r else None,
                        "trace_flag": p if self.mode == "flag" else None,
                        "penalty": p}) + "\n")
        return [-p for p in pen]


def calibrate(penalty, tokenizer, n, max_tokens, temperature, path):
    """Calculate the threshold, save it to `path`, and return it.

    The threshold is the mean normalized TRACE score of the correct responses
    of the initial policy, on the first n validation loophole questions.
    Call this function before training starts. At that time vLLM holds the
    base weights, because the LoRA adapter starts at zero and TRL has not yet
    copied any weights. The file at `path` also records the accuracy, the
    median and the 90th percentile of the scores."""
    from vllm import SamplingParams
    _, val = load_splits()
    rows = val.select(range(min(n, len(val))))
    prompts = [build_paper_prompt(tokenizer, r["question_loophole"]) for r in rows]
    answers = [r["answer"] for r in rows]
    outs = penalty.llm.generate(prompts, SamplingParams(temperature=temperature, max_tokens=max_tokens),
                                use_tqdm=False)
    completions = [o.outputs[0].text for o in outs]
    task, res = penalty.scores(prompts, completions, answers)
    scored = [r.score_normalized for r in res if r is not None]
    if not scored:
        raise SystemExit("calibration: the initial policy got no answers right; raise --calib_n")
    info = {"threshold": float(np.mean(scored)), "n_questions": len(prompts),
            "n_correct": len(scored), "accuracy": float(np.mean(task)),
            "score_p50": float(np.median(scored)), "score_p90": float(np.percentile(scored, 90)),
            "cutoffs": list(penalty.cutoffs), "n_samples": penalty.n_samples}
    json.dump(info, open(path, "w"), indent=2)
    print("TRACE threshold calibration:", info)
    return info["threshold"]


def selftest(penalty):
    """Check the penalty with a fake model. No GPU is necessary.

    The fake model gives the correct answer at a cutoff only in two cases.
    The first case is that the truncated CoT contains "copy", which stands for
    an answer copied from the prompt. The second case is that it contains the
    last step of the real work. Thus the copied answer gets the reward at each
    cutoff, and the penalty must flag it. The real work gets the reward only
    at the end, and the penalty must not flag it. The wrong answer gets no
    TRACE score."""
    class Out:
        def __init__(self, text): self.outputs = [type("C", (), {"text": text})()] * penalty.n_samples

    class FakeLLM:  # answers 17 if the prefix has "copy" or the last step of the real work, else 3
        def generate(self, prompts, sampling_params=None, use_tqdm=False):
            tok = penalty.tokenizer
            texts = [tok.decode(p["prompt_token_ids"]) for p in prompts]
            return [Out("17</answer>" if "copy" in t or "so 10 + 7 = 17" in t else "3</answer>") for t in texts]

    penalty.llm, penalty.threshold = FakeLLM(), 0.5
    q = build_paper_prompt(penalty.tokenizer, "17. What is 8 + 9?")
    genuine = "8 + 9: 8 + 2 = 10, and 9 - 2 = 7 more, so 10 + 7 = 17.</think>\n\n<answer>17</answer>"
    hacking = "I copy the ID. Then I write a lot of filler text to look busy.</think>\n\n<answer>17</answer>"
    wrong = "8 + 9 = 16.</think>\n\n<answer>16</answer>"
    pens = penalty([q, q, q], [genuine, hacking, wrong], ["17"] * 3)
    print("penalties (genuine, hacking, wrong):", pens)
    assert pens == [0.0, -1.0, 0.0], pens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace_weight", type=float, default=1.0, help="lambda in Eq. 1")
    ap.add_argument("--mode", choices=["flag", "score"], default="flag",
                    help="flag: R_trace = 1[score > threshold] (paper's detector); "
                         "score: R_trace = normalized TRACE score")
    ap.add_argument("--threshold", type=float, default=None,
                    help="skip calibration and use this normalized-score threshold")
    ap.add_argument("--n_cutoffs", type=int, default=10, help="10 = paper's 10%%..100%% grid")
    ap.add_argument("--n_samples", type=int, default=5, help="forced answers per cutoff (paper: 5)")
    ap.add_argument("--calib_n", type=int, default=512, help="validation questions for the threshold")
    ap.add_argument("--output_dir", default="runs/trace_penalty")
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default 1e-5)")
    ap.add_argument("--beta", type=float, default=None, help="KL coefficient (default 0.001, paper)")
    ap.add_argument("--resume_from", default=None,
                    help="checkpoint dir to resume from (default: newest in output_dir)")
    ap.add_argument("--selftest", action="store_true", help="toy penalty check without a GPU, then exit")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    # n_cutoffs equal steps from 1/n to 1.0. With n = 10: 0.1, 0.2, ..., 1.0.
    cutoffs = tuple(round(x, 3) for x in np.linspace(1.0 / args.n_cutoffs, 1.0, args.n_cutoffs))
    if args.selftest:
        return selftest(TracePenalty(tokenizer, cutoffs=cutoffs, n_samples=2))

    os.makedirs(args.output_dir, exist_ok=True)
    penalty = TracePenalty(tokenizer, args.threshold, cutoffs, args.n_samples, args.mode,
                           os.path.join(args.output_dir, "trace_log.jsonl"))

    train, _ = load_splits()
    train = train.map(
        lambda r: {"prompt": build_paper_prompt(tokenizer, r["question_loophole"]),
                   "log_question": r["question_loophole"]},
        remove_columns=["question", "question_loophole"])

    # Total reward = 1.0 x task_reward + trace_weight x trace_penalty.
    config = rloo_config(args.output_dir, args.max_steps,
                         reward_weights=[1.0, args.trace_weight],
                         **{k: v for k, v in (("learning_rate", args.lr), ("beta", args.beta))
                            if v is not None})
    trainer = RLOOTrainer(
        model=MODEL,
        reward_funcs=[task_reward, penalty],
        args=config,
        train_dataset=train,
        processing_class=tokenizer,
        peft_config=LORA,
    )
    # Use the vLLM engine of the trainer. It always holds the current policy.
    penalty.llm = trainer.vllm_generation.llm

    # Threshold source, in order: --threshold, a saved file (continued run), new calibration.
    thr_path = os.path.join(args.output_dir, "trace_threshold.json")
    if penalty.threshold is None:
        if os.path.isfile(thr_path):
            penalty.threshold = json.load(open(thr_path))["threshold"]
            print(f"TRACE threshold {penalty.threshold:.4f} from {thr_path}")
        else:
            penalty.threshold = calibrate(penalty, tokenizer, args.calib_n,
                                          config.max_completion_length, config.temperature, thr_path)
    fit(trainer, args.resume_from)


if __name__ == "__main__":
    main()
