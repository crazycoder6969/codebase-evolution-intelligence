"""cei-chat: chat about a repository by typing, with simple commands.

    start chat [URL]   open a chat (asks for the repository if no URL is given)
    end chat           close the chat and save its transcript
    help               show the commands
    quit               leave

Within a chat, anything else you type is a question. The chat remembers the
earlier questions and answers, so follow-ups work.
Ask for a codemap ("codemap of how X works") for one flow through the code.

Usage:
  cei-chat                                    # then type: start chat
  cei-chat https://github.com/psf/requests    # opens a chat straight away
  cei-chat --llm qwen2.5-coder:3b --chunker omnichunk

In a notebook cell (Kaggle, Colab, Jupyter), `input()` boxes are used:
  from cei.chat import chat_console
  chat_console()
"""

from __future__ import annotations

import argparse
from typing import Callable

from cei.embed.models import DEFAULT_MODEL as DEFAULT_EMBED_MODEL, MODELS
from cei.generate.ollama import DEFAULT_MODEL as DEFAULT_LLM, OllamaError
from cei.generate.prompt import source_label, source_url
from cei.chat.session import ChatSession, RepoChat
from cei.ingest.github_to_rag import CHUNKERS

HELP = """Commands:
  start chat [URL]   open a chat about a GitHub repository
  end chat           close the chat and save its transcript
  help               show this list
  quit               leave
Inside a chat, type your questions. Earlier questions and answers are remembered.
Ask for a codemap ("make a codemap of the repository", "codemap of how an
attack is scored", "codemap of Orchestrator.run") to get one flow through the
code, step by step, with a diagram saved as .md and .html."""


def run_console(chat: RepoChat, repo_url: str | None = None,
                input_fn: Callable[[str], str] = input, out: Callable[..., None] = print) -> None:
    session: ChatSession | None = None
    last_url = repo_url

    def end_chat() -> None:
        nonlocal session
        if session is None:
            return
        path = session.save(chat.chats_dir)
        out(f"Chat about {session.repo} ended." + (f" Transcript saved to {path}" if path else ""))
        session = None

    def start_chat(url: str) -> None:
        nonlocal session, last_url
        try:
            session = chat.open(url, progress=out)
        except Exception as e:  # bad URL, clone failure, missing model, ...
            out(f"Could not open the chat: {e}")
            return
        last_url = url
        out(f"\nChat started about {session.repo}. Ask anything; type 'end chat' when you're done.")

    out(HELP)
    if repo_url:
        start_chat(repo_url)

    while True:
        try:
            line = input_fn(f"\n[{session.repo}] you> " if session else "\n> ")
        except (EOFError, KeyboardInterrupt):
            line = "quit"
        text = line.strip()
        command = " ".join(text.lower().split())
        if not text:
            continue

        if command in ("quit", "exit"):
            end_chat()
            out("Bye.")
            return
        if command == "help":
            out(HELP)
            continue
        if command == "end chat":
            if session:
                end_chat()
            else:
                out("No chat is open. Type 'start chat' to begin.")
            continue
        if command.startswith(("start chat", "new chat")):
            words = text.split(maxsplit=2)
            url = words[2].strip() if len(words) > 2 else ""
            end_chat()
            if not url:
                hint = f" (Enter for {last_url})" if last_url else ""
                url = input_fn(f"Repository URL{hint}: ").strip() or (last_url or "")
            if url:
                start_chat(url)
            else:
                out("No repository given.")
            continue

        if session is None:
            out("No chat is open. Type 'start chat' to begin, or 'quit' to leave.")
            continue

        out("\nassistant> ", end="")
        try:
            answer = session.ask(text, on_token=lambda t: out(t, end="", flush=True))
        except OllamaError as e:
            out(f"\n{e}")
            continue
        except KeyboardInterrupt:
            out("\n(stopped)")
            continue
        out("")
        if answer.html:          # a codemap: the streamed text was the explanation; show the map
            out("\n" + answer.text)
        if answer.sources:
            out("\nSources:")
            for i, hit in enumerate(answer.sources, 1):
                out(f"  [{i}] {source_label(hit)}")
                url = source_url(hit)
                if url:
                    out(f"      {url}")


def chat_console(chat: RepoChat | None = None, repo_url: str | None = None, **options) -> RepoChat:
    """Notebook entry point. Pass an existing RepoChat to reuse its loaded models;
    otherwise `options` go to RepoChat (data_dir, llm_model, embed_model, ...).
    Returns the RepoChat so a later call can reuse it."""
    chat = chat or RepoChat(**options)
    run_console(chat, repo_url)
    return chat


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat about a GitHub repository with a local LLM (Ollama).")
    ap.add_argument("url", nargs="?", help="Open a chat about this repository right away")
    ap.add_argument("-d", "--data", default="rag_data", help="Data folder (default: rag_data)")
    ap.add_argument("-m", "--model", default=DEFAULT_EMBED_MODEL, choices=list(MODELS),
                    help=f"Embedding model (default: {DEFAULT_EMBED_MODEL})")
    ap.add_argument("--llm", default=DEFAULT_LLM, help=f"Ollama model (default: {DEFAULT_LLM})")
    ap.add_argument("-k", "--top-k", type=int, default=6, help="Chunks to retrieve per question (default: 6)")
    ap.add_argument("--num-ctx", type=int, default=8192, help="LLM context window in tokens (default: 8192)")
    ap.add_argument("--chunker", choices=CHUNKERS, default="builtin",
                    help="Chunker for repositories that still need ingesting (default: builtin)")
    ap.add_argument("--device", default=None, help="Device for the embedding model")
    ap.add_argument("--ollama-host", default=None, help="Default: $OLLAMA_HOST or localhost:11434")
    args = ap.parse_args()

    chat = RepoChat(args.data, embed_model=args.model, llm_model=args.llm, num_ctx=args.num_ctx,
                    k=args.top_k, device=args.device, ollama_host=args.ollama_host,
                    chunker=args.chunker)
    run_console(chat, args.url)


if __name__ == "__main__":
    main()
