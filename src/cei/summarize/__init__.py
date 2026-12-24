"""File, folder and repository summaries.

- cards.py  factual cards built without an LLM (docstrings, names, docs, graph)
- llm.py    optional LLM-written summaries on top of the cards, cached by hash
- run.py    cei-analyze: graph + summaries for ingested repos (analyze_repo)
"""

from cei.summarize.cards import Card, build_cards, card_records

__all__ = ["Card", "build_cards", "card_records"]
