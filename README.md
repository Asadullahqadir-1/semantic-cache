# Semantic Cache

Reuses an AI answer when a new question means the same thing, so repeat questions are instant.

Runs on your own computer with a free local model. No API key, no paid service.

## Set up

Install [Ollama](https://ollama.com) and Python 3.11 or newer, then:

```
ollama create local-ai -f Modelfile
ollama pull nomic-embed-text
pip install -r requirements.txt
```

If your computer is slow, set the environment variable `OLLAMA_TIMEOUT` to the number of seconds to wait
for a reply. Without it, that is 300.

## Use it

```
python cache.py
python cache.py ask "How do I cook rice?"
python cache.py test "Cook rice?" "How is rice made?"      # how close are they?
python cache.py list
python cache.py popular
python cache.py export answers.json
python cache.py forget "How do I cook rice?"
python cache.py clear
```

## How it works

1. Each question becomes a vector. A close enough match returns the saved answer.
2. Vectors barely notice that "sales in 2024" and "sales in 2025" differ. So numbers and negations
   must match exactly before an answer is reused.
3. The same words in another order do not match, so "Lahore to Karachi" and "Karachi to Lahore"
   get their own answers.
   Neither do opposites, such as "when should I buy" and "when should I sell".
4. Answers expire after a day, and empty replies are never saved. The newest 1,000 are kept.

## Limits

- Swapped names can still be confused if the wording changes too, as in "flights from Lahore to
  Karachi" and "how do I fly from Karachi to Lahore".
- The 0.92 threshold is a starting point. Try it with `python cache.py test`, then
  set another value in the environment variable `CACHE_THRESHOLD`.
- Do not share one cache between users if answers depend on who is asking.
- The automated tests (`pytest`) use a stand-in for the model. Answer quality with a real model
  has not been measured.
