"""Quality control for the task files themselves."""
import pytest

from lmbench.quality.graders import grade_task
from lmbench.quality.suites import SUITE_NAMES, load_suites

# A known-good answer for every task. If a reference does not score 1.0, the task or grader is wrong.
REFERENCE = {
    "reasoning-1": "40 km/h for 4 hours.\nAnswer: 160",
    "reasoning-2": "(5+x)/(8+x)=0.75 gives x=4.\nAnswer: 4",
    "reasoning-3": "Answer: Lee",
    "reasoning-4": "Differences grow by 2: next is +12.\nAnswer: 42",
    "reasoning-5": "Answer: D",
    "json-1": '{"name": "Maria Lopez", "age": 34, "city": "Lisbon"}',
    "json-2": "[2, 3, 5, 7, 11]",
    "json-3": '```json\n{"item": "notebooks", "quantity": 4, "price": 2.5}\n```',
    "json-4": '{"is_even": false, "is_prime": true}',
    "json-5": '{"sorted": [2, 4, 7, 9]}',
    "instruct-1": "- Better memory\n- Improved mood\n- Stronger immunity",
    "instruct-2": "Cats love to nap in warm sunny spots.",
    "instruct-3": "sunlight scatters off air molecules, and blue light scatters the most, so we see blue.",
    "instruct-4": '"Growing Joy: A Beginner\'s Guide to Gardening"',
    "instruct-5": "apple, banana, cherry, grape",
    "summarize-1": "The council approved a 40-kilometre bike lane network, starting in March at a cost of 12 million dollars; shop owners worry about parking.",
    "summarize-2": "Marie Curie won Nobel Prizes in Physics (1903) and Chemistry (1911) and discovered polonium and radium.",
    "summarize-3": "The blender is powerful and crushes ice but is loud with a hard-to-remove lid, earning four out of five stars.",
    "summarize-4": "Alice sends the budget draft by Friday; Bob books the venue; launch moved from June 5 to June 12.",
    "summarize-5": "Apollo 11 launched in 1969; Armstrong and Aldrin landed on the Moon on July 20 while Collins orbited, and all returned July 24.",
    "coding-1": "```python\ndef is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]\n```",
    "coding-2": "```python\ndef fizzbuzz(n):\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            out.append('FizzBuzz')\n        elif i % 3 == 0:\n            out.append('Fizz')\n        elif i % 5 == 0:\n            out.append('Buzz')\n        else:\n            out.append(str(i))\n    return out\n```",
    "coding-3": "```python\ndef second_largest(nums):\n    u = sorted(set(nums))\n    return u[-2] if len(u) >= 2 else None\n```",
    "coding-4": "```python\ndef count_vowels(s):\n    return sum(c in 'aeiouAEIOU' for c in s)\n```",
    "coding-5": "```python\ndef flatten(lists):\n    return [x for sub in lists for x in sub]\n```",
}

ALL = [t for tasks in load_suites().values() for t in tasks]


def test_every_suite_loads_with_unique_ids():
    suites = load_suites()
    assert list(suites) == SUITE_NAMES
    ids = [t.id for t in ALL]
    assert len(ids) == len(set(ids)) == 25
    assert set(ids) == set(REFERENCE)


@pytest.mark.parametrize("task", ALL, ids=lambda t: t.id)
def test_reference_answer_scores_perfectly(task):
    g = grade_task(task.grader, task.spec, REFERENCE[task.id])
    assert g.score == 1.0, g.detail


@pytest.mark.parametrize("task", ALL, ids=lambda t: t.id)
def test_empty_answer_scores_zero(task):
    assert grade_task(task.grader, task.spec, "").score == 0.0


def test_limit_and_unknown_suite():
    assert all(len(v) == 2 for v in load_suites(limit=2).values())
    assert list(load_suites(["json"])) == ["json"]
    with pytest.raises(ValueError, match="unknown suite"):
        load_suites(["nope"])
