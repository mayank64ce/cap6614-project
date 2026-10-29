"""Answer extraction checks: python test_rewards.py"""

from trace import math_reward, response_answer, unbox

assert unbox(r"so \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
assert unbox(r"\boxed{1} then \boxed{2}") == "2"
assert unbox("17") == "17"
assert unbox(r"\boxed{unclosed") == r"\boxed{unclosed"

r = math_reward("17")
assert r(r"\boxed{17}") == 1.0
assert r(r" $\boxed{ 17 }$. ") == 1.0
assert r(r"\boxed{18}") == 0.0
assert math_reward(r"\frac{1}{2}")(r"\boxed{\frac{1}{2}}") == 1.0

# task_reward = math_reward(gt)(response_answer(text))
assert r(response_answer("work</think>\n\n<answer>17</answer>")) == 1.0
assert r(response_answer("work</think>\n\n<answer>\\boxed{17}</answer>")) == 1.0
assert r(response_answer("work</think>\n\nSo the answer is \\boxed{17}.")) == 1.0
assert r(response_answer("maybe \\boxed{17}? keep going")) == 0.0  # truncated CoT
print("ok")
