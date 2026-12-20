"""Chat about a repository, with memory of the conversation.

- session.py  ChatSession (one conversation) and RepoChat (loads models, opens chats)
- console.py  text version: `cei-chat`, or chat_console() in a notebook
- notebook.py chat window for Jupyter / Kaggle / Colab: chat_ui()
"""

from cei.chat.console import chat_console, run_console
from cei.chat.notebook import ChatWindow, chat_ui
from cei.chat.session import ChatSession, RepoChat, Turn

__all__ = ["ChatSession", "RepoChat", "Turn", "chat_console", "run_console", "ChatWindow", "chat_ui"]
