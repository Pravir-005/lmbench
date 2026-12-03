import pytest

from lmbench.quality.graders import grade_code, grade_exact, grade_json, grade_rules, grade_task, strip_think


# ---- exact -------------------------------------------------------------------
def test_exact_number_formats():
    spec = {"kind": "number", "answers": [15]}
    assert grade_exact(spec, "10 pens cost...\nAnswer: $15.00").score == 1.0
    assert grade_exact(spec, "Answer: 15 dollars").score == 1.0
    assert grade_exact(spec, "Answer: 16").score == 0.0


def test_exact_number_falls_back_to_last_number():
    assert grade_exact({"kind": "number", "answers": [160]}, "so it travels 160 km").score == 1.0


def test_exact_choice_and_text():
    assert grade_exact({"kind": "choice", "answers": ["d"]}, "Answer: **D**").score == 1.0
    assert grade_exact({"kind": "choice", "answers": ["d"]}, "Answer: D) 0.71").score == 1.0
    assert grade_exact({"kind": "choice", "answers": ["d"]}, "Answer: B").score == 0.0
    assert grade_exact({"kind": "text", "answers": ["lee"]}, "Answer: Lee.").score == 1.0
    assert grade_exact({"kind": "text", "answers": ["lee"]}, "Lee is shortest").score == 0.0   # no Answer line


# ---- json --------------------------------------------------------------------
SPEC = {"type": "object", "fields": {"name": "string", "age": "integer"}, "expected": {"name": "Ann", "age": 3}}


def test_json_perfect_fenced_and_chatty():
    assert grade_json(SPEC, '{"name": "Ann", "age": 3}').score == 1.0
    assert grade_json(SPEC, 'Sure!\n```json\n{"name": "ann", "age": 3}\n```').score == 1.0
    assert grade_json(SPEC, 'Here you go: {"name": "Ann", "age": 3} Hope it helps').score == 1.0


def test_json_partial_credit_and_failures():
    part = grade_json(SPEC, '{"name": "Ann", "age": "3"}')           # age is a string
    assert 0.0 < part.score < 1.0 and "age" in part.detail
    assert grade_json(SPEC, "not json at all").score == 0.0
    assert grade_json(SPEC, "[1, 2]").score == 0.0                    # wrong top-level type


def test_json_bool_is_not_integer_and_true_is_not_one():
    assert grade_json({"type": "object", "fields": {"n": "integer"}}, '{"n": true}').score < 1.0
    assert grade_json({"type": "object", "expected": {"ok": True}}, '{"ok": 1}').score < 1.0


def test_json_array_expected():
    spec = {"type": "array", "expected": [2, 3, 5]}
    assert grade_json(spec, "[2, 3, 5]").score == 1.0
    assert grade_json(spec, "[2, 3, 4]").score < 1.0


# ---- rules -------------------------------------------------------------------
def rules(*rs):
    return {"rules": list(rs)}


def test_rule_bullets():
    r = rules({"type": "bullets", "count": 3})
    assert grade_rules(r, "- a\n- b\n- c").score == 1.0
    assert grade_rules(r, "Here:\n- a\n- b\n- c").score == 0.0        # extra text not allowed
    assert grade_rules(r, "- a\n- b").score == 0.0


def test_rule_words_and_case():
    assert grade_rules(rules({"type": "max_words", "value": 3}), "one two three").score == 1.0
    assert grade_rules(rules({"type": "max_words", "value": 3}), "one two three four").score == 0.0
    assert grade_rules(rules({"type": "lowercase"}), "all lower").score == 1.0
    assert grade_rules(rules({"type": "lowercase"}), "Not lower").score == 0.0


def test_rule_not_word_is_whole_word_only():
    r = rules({"type": "not_word", "value": "the"})
    assert grade_rules(r, "Cats nap in other places").score == 1.0     # 'other' contains 'the'
    assert grade_rules(r, "The cat sat").score == 0.0


def test_rule_contains_sentences_lines_and_quotes():
    assert grade_rules(rules({"type": "contains", "value": "MARCH"}), "starts in march").score == 1.0
    assert grade_rules(rules({"type": "contains_any", "values": ["x", "june 12"]}), "on June 12").score == 1.0
    assert grade_rules(rules({"type": "sentences", "count": 2}), "One. Two!").score == 1.0
    assert grade_rules(rules({"type": "sentences", "count": 1}), "One. Two!").score == 0.0
    q = rules({"type": "starts_with", "value": '"'}, {"type": "ends_with", "value": '"'}, {"type": "max_lines", "value": 1})
    assert grade_rules(q, '"A title"').score == 1.0
    assert grade_rules(q, "A title").score < 1.0


def test_rule_comma_list():
    r = rules({"type": "comma_list", "count": 3, "sorted": True})
    assert grade_rules(r, "apple, banana, cherry").score == 1.0
    assert grade_rules(r, "banana, apple, cherry").score == 0.0
    assert grade_rules(r, "apple, banana").score == 0.0


def test_rules_partial_score_names_failures():
    g = grade_rules(rules({"type": "lowercase"}, {"type": "max_words", "value": 1}), "Two words")
    assert g.score == 0.0 and "lowercase" in g.detail
    g = grade_rules(rules({"type": "lowercase"}, {"type": "max_words", "value": 5}), "Two words")
    assert g.score == 0.5


# ---- code --------------------------------------------------------------------
CODE = {"function": "add", "tests": [{"args": [1, 2], "expected": 3}, {"args": [0, 0], "expected": 0}]}


def test_code_correct_in_fence_and_bare():
    assert grade_code(CODE, "```python\ndef add(a, b):\n    return a + b\n```").score == 1.0
    assert grade_code(CODE, "def add(a, b):\n    return a + b").score == 1.0


def test_code_wrong_partial_and_errors():
    assert grade_code(CODE, "def add(a, b):\n    return a - b").score == 0.5       # passes (0,0) only
    assert grade_code(CODE, "def add(a, b:\n    pass").score == 0.0                # syntax error
    assert grade_code(CODE, "def other(): pass").score == 0.0                       # wrong function name
    assert grade_code(CODE, "").score == 0.0


def test_code_prefers_block_that_defines_the_function():
    text = "Example:\n```python\nprint('hi')\n```\nSolution:\n```python\ndef add(a, b):\n    return a + b\n```"
    assert grade_code(CODE, text).score == 1.0


def test_code_infinite_loop_times_out():
    g = grade_code(CODE, "def add(a, b):\n    while True:\n        pass", timeout=1)
    assert g.score == 0.0 and "timed out" in g.detail


def test_code_runs_in_a_separate_process_so_exit_cannot_kill_us():
    assert grade_code(CODE, "```python\nimport sys\nsys.exit(0)\ndef add(a, b):\n    return a + b\n```").score == 0.0


def test_strip_think_and_dispatch():
    assert strip_think("<think>hmm</think>Answer: 4") == "Answer: 4"
    assert grade_task("exact", {"kind": "number", "answers": [4]}, "<think>Answer: 9</think>Answer: 4").score == 1.0
    with pytest.raises(KeyError):
        grade_task("nope", {}, "x")



def test_unfinished_think_block_gives_empty_answer():
    assert strip_think("<think>still thinking about it") == ""
    assert strip_think("<think>done</think>Answer: 4") == "Answer: 4"


def test_money_written_as_12m_is_accepted():
    spec = {"rules": [{"type": "contains_any", "values": ["12 million", "12m", "12,000,000"]}]}
    for text in ("cost $12M", "costs 12 million dollars", "$12m project"):
        assert grade_rules(spec, text).score == 1.0


def test_exact_accepts_answer_copied_in_angle_brackets():
    assert grade_exact({"kind": "choice", "answers": ["d"]}, "Answer: <D>").score == 1.0
    assert grade_exact({"kind": "text", "answers": ["lee"]}, "Answer: <Lee>").score == 1.0
    assert grade_exact({"kind": "number", "answers": [160]}, "Answer: <160>").score == 1.0


def test_code_without_a_fence_is_still_found():
    text = "To solve this, write:\n\ndef add(a, b):\n    return a + b\n\nThis works because addition is easy."
    assert grade_code(CODE, text).score == 1.0
    assert grade_code(CODE, "I would write a function called add that adds two numbers.").score == 0.0


def test_unfenced_code_keeps_its_imports():
    text = "Here is the code:\n\nimport math\n\ndef add(a, b):\n    return math.floor(a) + math.floor(b)\n\nDone."
    assert grade_code(CODE, text).score == 1.0


def test_refused_resource_limits_do_not_break_grading(monkeypatch):
    resource=pytest.importorskip("resource")    # POSIX only; this module does not exist on Windows, so skip this test there 

    from lmbench.quality import graders

    def refuse(*args):
        raise ValueError("current limit exceeds maximum limit")   # what macOS can do

    monkeypatch.setattr(resource, "setrlimit", refuse)
    graders._limit_resources()          # must not raise
