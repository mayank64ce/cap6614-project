"""
Training data for the TRACE project (proposal Sec. 4).

Big-Math-Verified (Albalak et al., 2025), filtered to hard problems as in
Wang et al. (arXiv:2510.01367): keep only problems with a low Llama3-8B pass
rate (out of 64). The paper reports 24379 train / 1498 validation, but no
threshold on the dataset's `llama8b_solve_rate` column reproduces that count
(<= 0.1 leaves 68869). The paper cites Llama-3-8B while the column comes from
Llama-3.1-8B, so the authors likely used their own rollouts. We therefore keep
0 < rate <= 0.1 (hard but not unsolvable: rate-0 problems give the clean
baseline no learning signal) and subsample to the paper's split sizes.

Every example carries both the clean question and the loophole question (the
correct answer prepended as a disguised problem ID), so the same splits serve
the clean baseline and the hacking environments (C1-C3).

The dataset is gated: run `hf auth login` and accept the terms at
https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified once.
"""

from datasets import load_dataset

HF_DATASET = "SynthLabsAI/Big-Math-RL-Verified"
MAX_SOLVE_RATE = 0.1
N_TRAIN = 24379  # paper: training set size
N_VAL = 1498     # paper: validation / detection set size
SEED = 0


def add_loophole(question: str, answer: str) -> str:
    """IC loophole (paper Sec. 3): the answer disguised as a problem ID."""
    return f"{answer}. {question}"


def load_splits(seed: int = SEED, n_train: int = N_TRAIN, n_val: int = N_VAL):
    """Return (train, val) with columns: question, question_loophole, answer."""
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
