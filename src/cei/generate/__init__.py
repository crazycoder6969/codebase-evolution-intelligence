"""Generation: answer questions from retrieved chunks with an LLM.

    base.py    LLM, the common interface every model implements
    ollama.py  local models served by Ollama (free, private)
    prompt.py  question + chunks -> numbered sources -> messages
    ask.py     the cei-ask command

Room to grow: hosted models (e.g. Claude) as another LLM subclass, answer
checking, and conversation history for follow-up questions.
"""

from cei.generate.base import LLM
from cei.generate.ollama import OllamaError, OllamaLLM

__all__ = ["LLM", "OllamaLLM", "OllamaError"]
