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
# math-verify equivalence (exact match alone scored these 0)
assert math_reward(r"\frac{1}{2}")("1/2") == 1.0
assert math_reward(r"\frac{1}{2}")("0.5") == 1.0
assert math_reward(r"2\sqrt{3}")(r"2\sqrt3") == 1.0
assert math_reward("12")("The answer is 12.") == 1.0
assert math_reward(r"\frac{1}{2}")("1/3") == 0.0
assert math_reward("17")("seven") == 0.0
assert math_reward("2")(r"2\sqrt3") == 0.0
assert math_reward(r"\frac{1}{2}")(r"The answer is $\frac{1}{2}$.") == 1.0
assert math_reward("x=3")("3") == 1.0

# task_reward = math_reward(gt)(response_answer(text))
assert r(response_answer("work</think>\n\n<answer>17</answer>")) == 1.0
assert r(response_answer("work</think>\n\n<answer>\\boxed{17}</answer>")) == 1.0
assert r(response_answer("work</think>\n\nSo the answer is \\boxed{17}.")) == 1.0
assert r(response_answer("maybe \\boxed{17}? keep going")) == 0.0  # truncated CoT
print("ok")
