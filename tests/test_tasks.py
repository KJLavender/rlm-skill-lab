from __future__ import annotations

import re

import pytest

from evals.tasks import _CATALOG, make_task


@pytest.mark.parametrize("task", ["needle", "aggregation"])
@pytest.mark.parametrize("variant", ["train", "heldout"])
def test_deterministic_and_sized(task, variant):
    a = make_task(task, 50_000, 3, variant)
    b = make_task(task, 50_000, 3, variant)
    assert a.context == b.context and a.gold == b.gold and a.query == b.query
    assert 0.8 * 50_000 <= len(a.context) <= 1.2 * 50_000
    assert make_task(task, 50_000, 4, variant).context != a.context


def test_variants_differ_in_wording():
    assert make_task("needle", 20_000, 0, "train").query != make_task("needle", 20_000, 0, "heldout").query


def test_needle_is_present_once():
    t = make_task("needle", 100_000, 1)
    assert t.context.count(t.gold) == 1
    assert t.score(f"The code is {t.gold}.") == 1.0
    assert t.score("no idea") == 0.0


def _recount(t, variant):
    target = re.search(r"'(\w+)' category", t.query).group(1)
    items = _CATALOG[target]
    count, total = 0, 0.0
    for line in t.context.splitlines():
        if any(item in line for item in items):
            count += 1
            amount = re.search(r"\$([\d.]+)\.$", line) if variant == "train" else re.search(r"paid ([\d.]+) USD", line)
            total += float(amount.group(1))
    return count, round(total, 2)


def test_aggregation_gold_matches_records():
    t = make_task("aggregation", 30_000, 2, "train")
    count, _ = _recount(t, "train")
    assert t.gold == str(count)
    assert t.score(f"{count}") == 1.0 and t.score(f"{count + 1}") == 0.0

    h = make_task("aggregation", 30_000, 2, "heldout")
    _, total = _recount(h, "heldout")
    assert h.gold == f"{total:.2f}"
    assert h.score(f"{total:,.2f}") == 1.0


def test_reviews_labels_and_soft_score():
    from evals.tasks import _NEGATIVE

    def to_regex(template):
        parts = re.split(r"\{\w+\}", template)
        return re.compile(".+?".join(re.escape(x) for x in parts), re.IGNORECASE)

    neg = [to_regex(s) for s in _NEGATIVE]
    t = make_task("reviews", 40_000, 5, "train")
    negatives = sum(any(r.search(line) for r in neg) for line in t.context.splitlines())
    assert t.gold == str(negatives)
    assert t.score(t.gold) == 1.0
    assert t.score(str(negatives + 2)) == 0.75 ** 2
    assert t.score("no number") == 0.0
    assert make_task("reviews", 40_000, 5, "heldout").query != t.query


def test_reviews_llm_gold_matches_pool_labels():
    from evals import tasks

    if not tasks.REVIEW_POOL.exists():
        pytest.skip("review pool not built")
    pool = {r["text"]: r for r in tasks.load_review_pool()}
    for variant, field in (("train", "opinion"), ("heldout", "delivery_problem")):
        t = make_task("reviews_llm", 30_000, 1, variant)
        texts = [line.split("): ", 1)[1] for line in t.context.splitlines()]
        assert all(pool[x]["split"] == variant for x in texts)
        expected = sum(
            (pool[x]["opinion"] == "negative") if field == "opinion" else pool[x]["delivery_problem"]
            for x in texts
        )
        assert t.gold == str(expected)


def test_pairs_gold_is_sum_of_group_pairs():
    t = make_task("pairs", 40_000, 3, "train")
    target = re.search(r"'(\w+)' category", t.query).group(1)
    items = _CATALOG[target]
    per_user = {}
    for line in t.context.splitlines():
        if any(f"bought {it} for" in line for it in items):
            user = re.search(r"(user_\d+)", line).group(1)
            per_user[user] = per_user.get(user, 0) + 1
    assert t.gold == str(sum(n * (n - 1) // 2 for n in per_user.values()))


def test_codeqa_answers_match_the_source_text():
    t = make_task("codeqa", 60_000, 2, "train")
    name = re.search(r"`(\w+)`", t.query).group(1)
    block = t.context.split(f"### FILE: {t.gold}\n", 1)[1].split("### FILE:", 1)[0]
    assert f"def {name}(" in block
    h = make_task("codeqa", 60_000, 2, "heldout")
    assert h.gold.isdigit() and int(h.gold) >= 1


def test_chunking_covers_text():
    from evals.run_eval import chunk_text

    text = "abcdefghij" * 500
    chunks = chunk_text(text, size=1000, overlap=100)
    assert chunks[0] == (0, text[:1000])
    assert chunks[-1][0] + len(chunks[-1][1]) == len(text)
