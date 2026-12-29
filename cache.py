"""Usage: python cache.py            starts a chat that shows when the cache was used
       python cache.py ask "How do I cook rice?"      answers one question and stops, for use in scripts
       python cache.py test "Cook rice?" "How is rice made?"      says how close two questions are
       python cache.py list       shows the saved questions and their age
       python cache.py popular    shows the answers that were reused most
       python cache.py export answers.json   saves the questions and answers to a new file
       python cache.py forget "How do I cook rice?"   deletes one saved answer
       python cache.py clear      deletes every saved answer"""
import json
import math
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

from llm import ask, embed, embed_model, run_cli

NUMBERS = {word: str(n) for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
TENS = {word: 10 * n for n, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
CALENDAR = set("monday tuesday wednesday thursday friday saturday sunday january february march april june july august "
               "september october november december today tomorrow yesterday".split())  # "may" is usually not the month
NEGATIONS = {"not", "no", "never", "without", "cannot"}


# Their vectors are close together, but the answers are not the same
OPPOSITES = [("buy", "sell"), ("before", "after"), ("with", "without"), ("increase", "decrease"), ("open", "close"),
             ("start", "stop"), ("min", "max"), ("minimum", "maximum"), ("cheapest", "expensive"), ("highest", "lowest"),
             ("best", "worst"), ("install", "uninstall"), ("import", "export"), ("enable", "disable"), ("add", "remove")]


def cosine(a, b) -> float:
    size = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def opposite(a: str, b: str) -> bool:
    """True if one question has a word where the other has its opposite."""
    first, second = (set(re.findall(r"\w+", q.lower())) for q in (a, b))
    return any((x in first - second and y in second - first) or (y in first - second and x in second - first) for x, y in OPPOSITES)


def must_match(question: str) -> str:
    """Numbers and negations change the answer but barely change the vector, so they must be identical.
    So must the embedding model, because vectors from different models cannot be compared."""
    text = question.lower().replace("\u2019", "'").replace("n't", " not")
    # "twenty-five" and "twenty five" are 25, and "twenty" alone is 20
    text = re.sub(rf"\b({'|'.join(TENS)})(?:[ -]({'|'.join(list(NUMBERS)[1:10])}))?\b",
                  lambda m: str(TENS[m[1]] + int(NUMBERS.get(m[2], 0))), text)
    # "one" is left out, because it is usually not a number, as in "which one is best"
    text_words = re.sub(r"[^\W\d_]+", lambda m: NUMBERS.get(m[0], m[0]) if m[0] != "one" else m[0], text)
    numbers = re.findall(r"\d+(?:\.\d+)?", text_words)
    return json.dumps([sorted(numbers), sorted((NEGATIONS | CALENDAR) & set(re.findall(r"\w+", text))),
                       embed_model()])


def reordered(a: str, b: str) -> bool:
    """True for the same words in another order. "Lahore to Karachi" is not "Karachi to Lahore",
    but their vectors are almost the same."""
    first, second = (re.findall(r"\w+", q.lower()) for q in (a, b))
    return first != second and sorted(first) == sorted(second)


class SemanticCache:
    def __init__(self, path: str = ":memory:", threshold: float = 0.92, max_age: float = 86_400, max_answers: int = 1000,
                 embedder=embed, clock=time.time):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS answers (question TEXT PRIMARY KEY, facts TEXT, vector TEXT, answer TEXT, saved REAL)")
        if "used" not in [column[1] for column in self.db.execute("PRAGMA table_info(answers)")]:
            self.db.execute("ALTER TABLE answers ADD COLUMN used INTEGER DEFAULT 0")  # a cache from an older version
        self.threshold, self.max_age, self.embedder, self.clock = threshold, max_age, embedder, clock
        self.max_answers = max_answers

    def _find(self, question: str, vector) -> str | None:
        with self.db:
            self.db.execute("DELETE FROM answers WHERE saved < ?", (self.clock() - self.max_age,))
        rows = self.db.execute("SELECT vector, answer, question FROM answers WHERE facts = ?", (must_match(question),))
        best = max(((cosine(json.loads(v), vector), a, q) for v, a, q in rows if not reordered(q, question) and not opposite(q, question)), default=(0, None, None))
        if best[0] < self.threshold:
            return None
        with self.db:
            self.db.execute("UPDATE answers SET used = used + 1 WHERE question = ?", (best[2],))
        return best[1]

    def saved(self) -> list[tuple[str, float]]:
        """The questions that can still be reused, newest first, with their age in hours."""
        now = self.clock()
        return [(question, (now - saved) / 3600) for question, saved in self.db.execute(
            "SELECT question, saved FROM answers WHERE saved >= ? ORDER BY saved DESC", (now - self.max_age,))]

    def export(self, path: Path) -> int:
        """Write the answers that can still be reused, newest first. Never replaces a file."""
        rows = self.db.execute("SELECT question, answer, used FROM answers WHERE saved >= ? ORDER BY saved DESC",
                               (self.clock() - self.max_age,)).fetchall()
        if path.exists():
            raise ValueError(f"{path} already exists. Choose another name.")
        path.write_text(json.dumps([{"question": q, "answer": a, "reused": n} for q, a, n in rows], indent=2, ensure_ascii=False), encoding="utf-8")
        return len(rows)

    def popular(self, most: int = 10) -> list[tuple[str, int]]:
        """The questions whose answers were reused most often."""
        return self.db.execute("SELECT question, used FROM answers WHERE used > 0 AND saved >= ? ORDER BY used DESC, question LIMIT ?",
                               (self.clock() - self.max_age, most)).fetchall()

    def forget(self, question: str) -> bool:
        """Delete one answer, for example a wrong one. The question must be written as in the list."""
        with self.db:
            return self.db.execute("DELETE FROM answers WHERE question = ?", (question,)).rowcount > 0

    def clear(self) -> int:
        with self.db:
            return self.db.execute("DELETE FROM answers").rowcount

    def answer(self, question: str, compute) -> tuple[str, bool]:
        """Return the answer and whether it came from the cache."""
        vector = self.embedder([question])[0]
        found = self._find(question, vector)
        if found is not None:
            return found, True
        result = compute(question)
        if result.strip():  # an empty reply is a failure, not an answer worth keeping
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO answers (question, facts, vector, answer, saved) VALUES (?,?,?,?,?)",
                                (question, must_match(question), json.dumps(vector), result, self.clock()))
                # Every saved answer is compared with every question, so an endless cache gets slow
                self.db.execute("DELETE FROM answers WHERE rowid NOT IN (SELECT rowid FROM answers "
                                "ORDER BY saved DESC, rowid DESC LIMIT ?)", (self.max_answers,))
        return result, False


def explain(first: str, second: str, threshold: float, embedder=embed) -> str:
    """Why the second question would, or would not, get the answer of the first."""
    a, b = embedder([first, second])
    close = cosine(a, b)
    if must_match(first) != must_match(second):
        why = "no, because a number, a day or a word such as \"not\" differs"
    elif opposite(first, second):
        why = "no, because they ask opposite things"
    elif reordered(first, second):
        why = "no, because the same words are in another order"
    else:
        why = "yes" if close >= threshold else "no, because they are not close enough"
    return f"Closeness {close:.3f}, and {threshold} is needed.\nThe answer would be reused: {why}."


def saving(times: list[tuple[bool, float]]) -> str:
    """What the cache saved in this chat, compared with the average time of a new answer."""
    hits, new = [t for hit, t in times if hit], [t for hit, t in times if not hit]
    text = f"{len(hits)} of {len(times)} answers came from the cache"
    if hits and new:
        text += f", which saved about {max(0.0, len(hits) * sum(new) / len(new) - sum(hits)):.0f} seconds"
    return text + "."


def threshold_from(text: str | None) -> float:
    try:
        value = float(text or 0.92)
    except ValueError:
        value = -1
    if not 0 < value <= 1:
        raise ValueError("CACHE_THRESHOLD must be a number above 0 and at most 1, such as 0.92.")
    return value


def main():
    cache = SemanticCache("cache.db", threshold_from(os.getenv("CACHE_THRESHOLD")))
    if sys.argv[1:] == ["list"]:
        for question, hours in cache.saved():
            print(f"{hours:5.1f} hours  {question}")
        return
    if sys.argv[1:] == ["popular"]:
        for question, used in cache.popular():
            print(f"{used:5} times  {question}")
        return
    if sys.argv[1:2] == ["ask"] and len(sys.argv) == 3 and sys.argv[2].strip():
        reply, hit = cache.answer(sys.argv[2].strip(), lambda q: ask("Answer briefly.", q))
        print(reply)
        print("[from cache]" if hit else "[new answer]", file=sys.stderr)  # kept apart, so a script gets only the answer
        return
    if sys.argv[1:2] == ["test"] and len(sys.argv) == 4:
        print(explain(sys.argv[2], sys.argv[3], cache.threshold))
        return
    if sys.argv[1:2] == ["export"] and len(sys.argv) == 3:
        print(f"Saved {cache.export(Path(sys.argv[2]))} answer(s) to {sys.argv[2]}")
        return
    if sys.argv[1:2] == ["forget"] and len(sys.argv) == 3:
        if not cache.forget(sys.argv[2]):
            raise ValueError("That question is not saved. Copy it exactly from: python cache.py list")
        print("Deleted.")
        return
    if sys.argv[1:] == ["clear"]:
        print(f"Deleted {cache.clear()} answer(s).")
        return
    if sys.argv[1:]:
        sys.exit(__doc__)
    print("Ask something, then ask it again in other words. Press Enter on an empty line to stop.")
    times = []
    while question := input("\n> ").strip():
        started = time.time()
        reply, hit = cache.answer(question, lambda q: ask("Answer briefly.", q))
        times.append((hit, time.time() - started))
        print(f"{reply}\n[{'from cache' if hit else 'new answer'}, {times[-1][1]:.1f}s]")
    if times:
        print(saving(times))


if __name__ == "__main__":
    run_cli(main)
