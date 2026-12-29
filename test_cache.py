from cache import SemanticCache

VECTORS = {"capital of France?": [1, 0], "What's France's capital?": [0.99, 0.05], "How do I cook rice?": [0, 1]}


def make(**options):
    return SemanticCache(embedder=lambda texts: [VECTORS.get(t, [1, 0]) for t in texts], **options)


def test_same_meaning_is_reused_and_different_is_not():
    cache, calls = make(), []
    compute = lambda q: calls.append(q) or f"answer {len(calls)}"
    assert cache.answer("capital of France?", compute) == ("answer 1", False)
    assert cache.answer("What's France's capital?", compute) == ("answer 1", True)
    assert cache.answer("How do I cook rice?", compute) == ("answer 2", False)


def test_numbers_and_negations_block_reuse():
    cache = make()  # every question here gets the same vector
    cache.answer("Sales in 2024?", lambda q: "10")
    assert cache.answer("Sales in 2025?", lambda q: "20") == ("20", False)
    cache.answer("Is it safe to mix?", lambda q: "yes")
    assert cache.answer("Isn't it safe to mix?", lambda q: "?")[1] is False


def test_old_answers_expire_and_empty_ones_are_not_kept():
    now = [0]
    cache = make(max_age=10, clock=lambda: now[0])
    cache.answer("x", lambda q: "")
    assert cache.answer("x", lambda q: "real") == ("real", False)
    now[0] = 11
    assert cache.answer("x", lambda q: "newer") == ("newer", False)


def test_cache_survives_a_restart(tmp_path):
    path = str(tmp_path / "c.db")
    make(path=path).answer("x", lambda q: "saved")
    assert make(path=path).answer("x", lambda q: "other") == ("saved", True)


def test_changing_the_embedding_model_does_not_reuse_old_answers(tmp_path, monkeypatch):
    path = str(tmp_path / "c.db")
    make(path=path).answer("x", lambda q: "old model")
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "another-model")
    assert make(path=path).answer("x", lambda q: "new model") == ("new model", False)


def test_swapped_names_are_not_reused():
    cache = SemanticCache(embedder=lambda texts: [[1.0, 0.0] for _ in texts])  # every question looks the same
    cache.answer("Bus from Lahore to Karachi?", lambda q: "north to south")
    assert cache.answer("Bus from Karachi to Lahore?", lambda q: "south to north") == ("south to north", False)
    assert cache.answer("bus from Lahore to Karachi", lambda q: "?") == ("north to south", True)


def test_a_curly_apostrophe_still_means_not():
    cache = make()  # every question here gets the same vector
    cache.answer("Should I mix them?", lambda q: "yes")
    assert cache.answer("Shouldn\u2019t I mix them?", lambda q: "no") == ("no", False)


def test_numbers_written_as_words_count_too():
    cache = make()
    cache.answer("Rice for two people?", lambda q: "1 cup")
    assert cache.answer("Rice for five people?", lambda q: "3 cups") == ("3 cups", False)
    assert cache.answer("Rice for 2 people?", lambda q: "?") == ("1 cup", True)
    cache.answer("Which one is best?", lambda q: "A")
    assert cache.answer("Which is best?", lambda q: "?") == ("A", True)


def test_the_oldest_answers_go_when_the_cache_is_full():
    now = [0]
    cache = SemanticCache(embedder=lambda t: [[1.0, 0.0]], max_answers=2, clock=lambda: now[0])
    for year in (2021, 2022, 2023):
        now[0] += 1
        cache.answer(f"Sales in {year}?", lambda q: str(year))
    assert cache.answer("Sales in 2022?", lambda q: "new") == ("2022", True)
    assert cache.answer("Sales in 2021?", lambda q: "new") == ("new", False)


def test_list_and_clear():
    now = [0]
    cache = make(max_age=10_000, clock=lambda: now[0])
    cache.answer("old?", lambda q: "a")
    now[0] = 7200
    cache.answer("How do I cook rice?", lambda q: "b")
    assert cache.saved() == [("How do I cook rice?", 0), ("old?", 2)]
    now[0] = 12_000
    assert [q for q, _ in cache.saved()] == ["How do I cook rice?"]
    assert cache.clear() == 2 and cache.saved() == []


def test_one_wrong_answer_can_be_forgotten():
    cache = make()
    cache.answer("old?", lambda q: "a")
    cache.answer("How do I cook rice?", lambda q: "wrong")
    assert cache.forget("How do I cook rice?") and not cache.forget("How do I cook rice?")
    assert [q for q, _ in cache.saved()] == ["old?"]


def test_the_saving_compares_with_new_answers():
    import cache as app
    assert app.saving([(False, 10), (False, 14), (True, 1), (True, 1)]) == "2 of 4 answers came from the cache, which saved about 22 seconds."
    assert app.saving([(False, 10)]) == "0 of 1 answers came from the cache."


def test_one_question_from_the_command_line(monkeypatch, capsys):
    import cache as app
    shared = make()
    monkeypatch.setattr(app, "SemanticCache", lambda path, threshold: shared)
    monkeypatch.setattr(app, "ask", lambda system, question: "Boil it.")
    monkeypatch.setattr("sys.argv", ["cache.py", "ask", "How do I cook rice?"])
    seen = []
    for _ in range(2):
        app.main()
        seen.append(capsys.readouterr())
    assert [s.out for s in seen] == ["Boil it.\n"] * 2 and [s.err for s in seen] == ["[new answer]\n", "[from cache]\n"]


def test_numbers_in_words_count_as_numbers():
    from cache import must_match
    assert must_match("Rice for twenty-five people") == must_match("rice for 25 guests") == must_match("Rice for twenty five")
    assert must_match("Bake for thirty minutes") == must_match("Bake for 30 minutes") != must_match("Bake for thirteen minutes")


def test_opposites_are_never_reused():
    cache = make()  # every question here gets the same vector
    cache.answer("When should I buy gold?", lambda q: "low")
    assert cache.answer("When should I sell gold?", lambda q: "high") == ("high", False)
    assert cache.answer("When should you buy gold?", lambda q: "?")[1] is True


def test_days_and_months_must_be_the_same():
    cache = make()
    cache.answer("Is the shop open on Monday?", lambda q: "yes")
    assert cache.answer("Is the shop open on Sunday?", lambda q: "no") == ("no", False)
    assert cache.answer("Will the shop be open on monday?", lambda q: "?")[0] == "yes"


def test_the_reason_for_reuse_is_explained():
    from cache import explain
    say = lambda a, b, vectors=((1, 0), (1, 0)): explain(a, b, 0.92, lambda texts: vectors)
    assert say("Cook rice?", "How to cook rice?").endswith("reused: yes.")
    assert "not close enough" in say("Cook rice?", "Fix a car?", ((1, 0), (0, 1))) and "Closeness 0.000" in say("a", "b", ((1, 0), (0, 1)))
    assert "differs" in say("Sales in 2024", "Sales in 2025") and "opposite" in say("Buy gold", "Sell gold")
    assert "another order" in say("Lahore to Karachi", "Karachi to Lahore")


def test_the_threshold_setting():
    import pytest
    from cache import threshold_from
    assert (threshold_from(None), threshold_from(""), threshold_from("0.8")) == (0.92, 0.92, 0.8)
    for wrong in ("high", "0", "1.5", "nan"):
        with pytest.raises(ValueError, match="CACHE_THRESHOLD"):
            threshold_from(wrong)


def test_reuse_is_counted_and_old_caches_still_open(tmp_path):
    import sqlite3
    path = str(tmp_path / "old.db")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE answers (question TEXT PRIMARY KEY, facts TEXT, vector TEXT, answer TEXT, saved REAL)")
    cache = make(path=path)
    for question in ("capital of France?", "What's France's capital?", "capital of France?", "How do I cook rice?"):
        cache.answer(question, lambda q: "x")
    assert cache.popular() == [("capital of France?", 2)]


def test_export(tmp_path):
    import json
    import pytest
    import cache as app
    saved = app.SemanticCache(embedder=lambda texts: [[1.0, 0.0] for _ in texts])
    saved.answer("What is rice?", lambda q: "\u0686\u0627\u0648\u0644")
    assert saved.export(tmp_path / "a.json") == 1
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8")) == [
        {"question": "What is rice?", "answer": "\u0686\u0627\u0648\u0644", "reused": 0}]
    with pytest.raises(ValueError, match="already exists"):
        saved.export(tmp_path / "a.json")
