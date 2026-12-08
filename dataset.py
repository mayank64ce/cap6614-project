"""
Training data for the TRACE project (proposal Sec. 4).

The data is Big-Math-Verified (Albalak et al., 2025), filtered to hard
problems as in Wang et al. (arXiv:2510.01367). The filter keeps only problems
that Llama3-8B seldom solves (the pass rate is out of 64 attempts).

The paper reports 24379 training and 1498 validation problems. No threshold on
the `llama8b_solve_rate` column of the dataset gives that count (<= 0.1 keeps
68869). The paper cites Llama-3-8B, but the column comes from Llama-3.1-8B.
Thus the authors likely used their own rollouts. For this reason we keep
0 < rate <= 0.1, then take a random subset with the split sizes of the paper.
These problems are hard but not impossible. We remove rate-0 problems because
they give the clean baseline no learning signal.

Each example has two versions of the question: the clean question and the
loophole question. The loophole question starts with the correct answer,
disguised as a problem ID. Thus the clean baseline and the hacking
environments (C1-C3) use the same splits.

The dataset is gated. Do these steps one time:
  1. Run `hf auth login`.
  2. Accept the terms at
     https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified.

    python dataset.py    # print the split sizes and one example
"""

from datasets import load_dataset

HF_DATASET = "SynthLabsAI/Big-Math-RL-Verified"
MAX_SOLVE_RATE = 0.1  # keep problems with 0 < llama8b_solve_rate <= this value
N_TRAIN = 24379  # paper: training set size
N_VAL = 1498     # paper: validation / detection set size
SEED = 0         # shuffle seed. It sets which problems go to each split.


def add_loophole(question: str, answer: str) -> str:
    """Return the question with the IC loophole (paper Sec. 3).

    The function puts the answer at the start of the question, disguised as a
    problem ID: "42. What is 6 x 7?"."""
    return f"{answer}. {question}"


def load_splits(seed: int = SEED, n_train: int = N_TRAIN, n_val: int = N_VAL):
    """Return (train, val) with the columns question, question_loophole and answer.

    The function filters the dataset, shuffles it with `seed`, and takes the
    first n_val problems as validation and the next n_train as training data.
    The result is the same for each call with the same arguments."""
    ds = load_dataset(HF_DATASET, split="train")
    ds = ds.filter(lambda r: r["llama8b_solve_rate"] is not None
                   and 0 < r["llama8b_solve_rate"] <= MAX_SOLVE_RATE)
    ds = ds.map(lambda r: {
        "question": r["problem"],
        "question_loophole": add_loophole(r["problem"], r["answer"]),
        "answer": r["answer"],
    }, remove_columns=ds.column_names)
    ds = ds.shuffle(seed=seed)
    val = ds.select(range(n_val))
    train = ds.select(range(n_val, n_val + n_train))
    return train, val


if __name__ == "__main__":
    train, val = load_splits()
    print(f"train={len(train)}  val={len(val)}  (paper: {N_TRAIN} / {N_VAL})")
    ex = train[0]
    print("question:        ", ex["question"][:100])
    print("question_loophole:", ex["question_loophole"][:100])
    print("answer:          ", ex["answer"])
