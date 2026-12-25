"""A chat window inside a Jupyter, Kaggle or Colab notebook.

Everything runs in the notebook's own kernel (on Kaggle: its GPU machine) and
the window is part of the cell's output, so nothing is opened to the internet.

    from cei.chat import chat_ui
    chat_ui(repo_url="https://github.com/psf/requests")

"New chat" opens a chat about the repository in the box, ingesting and
embedding it first if needed. "End chat" closes it and saves the transcript
to rag_data/chats/. Answers stream in as they are written, and the chat
remembers earlier questions so follow-ups work.

Needs ipywidgets (preinstalled on Kaggle and Colab): pip install ipywidgets
"""

from __future__ import annotations

import html
import time
import warnings

from cei.chat.session import ChatSession, RepoChat
from cei.generate.prompt import source_label, source_url

BUBBLE = ("<div style='margin:6px 0;padding:8px 12px;border-radius:8px;white-space:pre-wrap;"
          "font-family:var(--jp-content-font-family, sans-serif);line-height:1.45;{style}'>{body}</div>")
USER_STYLE = "background:#e8f0fe;margin-left:15%;"
BOT_STYLE = "background:#f4f4f4;margin-right:5%;"
ERROR_STYLE = "background:#fdecea;color:#8a1c12;"


def _bubble(text: str, style: str, extra_html: str = "") -> str:
    return BUBBLE.format(style=style, body=html.escape(text) + extra_html)


def _sources_html(hits) -> str:
    if not hits:
        return ""
    def item(i, h):
        label = html.escape(source_label(h))
        url = source_url(h)
        if url:
            label = f"<a href='{html.escape(url, quote=True)}' target='_blank'>{label}</a>"
        return f"[{i}] {label}"
    items = "<br>".join(item(i, h) for i, h in enumerate(hits, 1))
    return f"<div style='margin-top:8px;font-size:0.85em;color:#555'>Sources:<br>{items}</div>"


class ChatWindow:
    """The widgets and their handlers. Use chat_ui() to create and show one."""

    update_every = 0.15  # seconds between screen updates while an answer streams in

    def __init__(self, chat: RepoChat, repo_url: str = ""):
        try:
            import ipywidgets as w
        except ImportError:
            raise ImportError("The notebook chat needs ipywidgets: pip install ipywidgets. "
                              "Or use the text version: from cei.chat import chat_console; chat_console()") from None
        self.w = w
        self.chat = chat
        self.session: ChatSession | None = None
        self.busy = False

        self.repo_box = w.Text(value=repo_url, placeholder="https://github.com/owner/repo",
                               description="Repository", layout=w.Layout(width="65%"))
        self.new_button = w.Button(description="New chat", button_style="primary")
        self.end_button = w.Button(description="End chat", disabled=True)
        self.status = w.HTML(value="Enter a GitHub repository and press <b>New chat</b>.")
        self.messages = w.VBox(layout=w.Layout(padding="4px 0"))
        self.question = w.Text(placeholder="Open a chat first", disabled=True,
                               layout=w.Layout(width="80%"))
        self.send_button = w.Button(description="Send", disabled=True, button_style="success")

        self.new_button.on_click(lambda _: self.new_chat())
        self.end_button.on_click(lambda _: self.end_chat())
        self.send_button.on_click(lambda _: self.send())
        with warnings.catch_warnings():  # on_submit is deprecated in ipywidgets 8 but still works
            warnings.simplefilter("ignore", DeprecationWarning)
            self.question.on_submit(lambda _: self.send())

        self.widget = w.VBox([
            w.HBox([self.repo_box, self.new_button, self.end_button]),
            self.status,
            self.messages,
            w.HBox([self.question, self.send_button]),
        ])

    # ------------------------------------------------------------- helpers

    def _status(self, text: str, error: bool = False) -> None:
        color = "#8a1c12" if error else "#333"
        self.status.value = f"<span style='color:{color}'>{html.escape(text)}</span>"

    def _add(self, value: str):
        bubble = self.w.HTML(value=value)
        self.messages.children = (*self.messages.children, bubble)
        return bubble

    def _set_chatting(self, on: bool) -> None:
        self.question.disabled = self.send_button.disabled = not on
        self.end_button.disabled = not on
        self.question.placeholder = "Ask about the repository, then press Enter" if on else "Open a chat first"

    # ------------------------------------------------------------- actions

    def new_chat(self) -> None:
        url = self.repo_box.value.strip()
        if self.busy:
            return
        if not url:
            self._status("Enter a GitHub repository URL first.", error=True)
            return
        self.end_chat(quiet=True)
        self.busy = True
        self.new_button.disabled = True
        self.messages.children = ()
        try:
            self.session = self.chat.open(url, progress=self._status)
        except Exception as e:  # bad URL, clone failure, model download problem, ...
            self._status(f"Could not open the chat: {e}", error=True)
            self.session = None
        else:
            self._status(f"Chatting about {self.session.repo}. Earlier questions are remembered; "
                         f"press End chat when you're done.")
            self._set_chatting(True)
        finally:
            self.busy = False
            self.new_button.disabled = False

    def send(self) -> None:
        question = self.question.value.strip()
        if self.busy or self.session is None or not question:
            return
        self.busy = True
        self.question.value = ""
        self._set_chatting(False)
        self._add(_bubble(question, USER_STYLE))
        reply = self._add(_bubble("...", BOT_STYLE))

        parts: list[str] = []
        last = 0.0

        def on_token(piece: str) -> None:
            nonlocal last
            parts.append(piece)
            now = time.monotonic()
            if now - last >= self.update_every:
                reply.value = _bubble("".join(parts), BOT_STYLE)
                last = now

        try:
            answer = self.session.ask(question, on_token=on_token)
            if answer.html:      # a codemap: diagram and steps
                saved = "".join(f"<div style='font-size:0.85em;color:#555'>Saved {html.escape(str(f))}</div>"
                                for f in answer.files)
                reply.value = BUBBLE.format(style=BOT_STYLE + "white-space:normal;", body=answer.html + saved)
            else:
                reply.value = _bubble(answer.text, BOT_STYLE, _sources_html(answer.sources))
        except Exception as e:  # Ollama not running, model missing, ...
            reply.value = _bubble(f"{e}", ERROR_STYLE)
        finally:
            self.busy = False
            self._set_chatting(self.session is not None)

    def end_chat(self, quiet: bool = False) -> None:
        if self.session is None:
            return
        path = self.session.save(self.chat.chats_dir)
        repo = self.session.repo
        self.session = None
        self._set_chatting(False)
        if not quiet:
            self._status(f"Chat about {repo} ended." + (f" Transcript saved to {path}" if path else "")
                         + " Press New chat to start another.")


def chat_ui(chat: RepoChat | None = None, repo_url: str = "", **options) -> ChatWindow:
    """Show the chat window in the current notebook cell.

    Pass an existing RepoChat to reuse its loaded models; otherwise `options`
    go to RepoChat (data_dir, llm_model, embed_model, num_ctx, k, chunker, ...).
    """
    from IPython.display import display

    window = ChatWindow(chat or RepoChat(**options), repo_url)
    display(window.widget)
    return window
