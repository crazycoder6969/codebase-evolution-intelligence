"""Tests for chat sessions with memory, the text console and the notebook window.
Uses the fake embedder and a scripted LLM: no downloads, no Ollama."""

import pytest

from cei.chat.console import run_console
from cei.chat.session import CHAT_NOTE, ChatSession, RepoChat, Turn, strip_citations
from cei.embed.run import embed_repo
from cei.generate.base import LLM
from cei.retrieve.simple import SimpleIndex
from tests.test_embed import TEXTS, FakeEmbedder, write_chunks


class ScriptedLLM(LLM):
    """Streams a fixed reply and records every conversation it is sent."""

    name = "scripted"

    def __init__(self, reply="It splits by heading [1]."):
        self.reply = reply
        self.calls = []

    def chat(self, messages, on_token=None):
        self.calls.append(messages)
        if on_token:
            for word in self.reply.split(" "):
                on_token(word + " ")
        return self.reply


@pytest.fixture
def data(tmp_path):
    write_chunks(tmp_path / "o__r", TEXTS)   # repo "o/r", chunks f0.py, f1.py, f2.py
    return tmp_path


def make_session(data, llm=None, **kw):
    embedder = FakeEmbedder()
    embed_repo(data / "o__r", embedder)
    return ChatSession("o/r", embedder, SimpleIndex.load(data, "fake", "o/r"), llm or ScriptedLLM(), **kw)


# ---------------------------------------------------------------- memory

def test_first_question_has_no_history(data):
    llm = ScriptedLLM()
    session = make_session(data, llm)
    session.ask("markdown heading")
    roles = [m["role"] for m in llm.calls[0]]
    assert roles == ["system", "user"]
    assert CHAT_NOTE.strip() in llm.calls[0][0]["content"]


def test_follow_up_is_sent_with_earlier_turns(data):
    llm = ScriptedLLM()
    session = make_session(data, llm)
    session.ask("markdown heading")
    session.ask("and why is that?")

    second = llm.calls[1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[1]["content"] == "markdown heading"
    assert second[2]["content"] == "It splits by heading."        # citation removed
    assert "Question: and why is that?" in second[3]["content"]
    assert len(session.turns) == 2


def test_follow_up_retrieval_uses_previous_question(data):
    session = make_session(data, k=1)
    session.ask("markdown heading")
    # "why" alone matches nothing; with the previous question attached it finds f1.py
    assert session.retrieve("why")[0].chunk["metadata"]["path"] == "f1.py"


def test_history_keeps_most_recent_turns_within_budget(data):
    session = make_session(data, history_turns=4)
    session.turns = [Turn(f"q{i}", "a" * 1000) for i in range(6)]
    history = session.history_messages(max_chars=2100)
    assert [m["content"] for m in history if m["role"] == "user"] == ["q4", "q5"]
    assert len(session.history_messages(max_chars=100_000)) == 8   # capped at 4 turns


def test_long_answers_are_shortened_in_history(data):
    session = make_session(data, answer_chars_kept=50)
    session.turns = [Turn("q", "x" * 500)]
    answer = session.history_messages(10_000)[1]["content"]
    assert answer.startswith("x" * 50) and answer.endswith("...") and len(answer) < 60


def test_strip_citations_leaves_code_alone():
    text = "It splits by heading [1]. Also [2][3] here.\n```python\nx = items[1]\n```\nAnd items[0] stays."
    out = strip_citations(text)
    assert "It splits by heading." in out and "Also here." in out
    assert "x = items[1]" in out and "items[0] stays" in out


# ---------------------------------------------------------------- transcripts

def test_transcript_is_saved_and_empty_chat_is_not(data, tmp_path):
    session = make_session(data)
    assert session.save(tmp_path / "chats") is None
    session.ask("markdown heading")
    path = session.save(tmp_path / "chats")
    text = path.read_text()
    assert path.name.startswith("o__r-") and "## 1. markdown heading" in text and "f1.py" in text


# ---------------------------------------------------------------- RepoChat + console

def make_chat(data, llm=None):
    return RepoChat(data, embedder=FakeEmbedder(), llm=llm or ScriptedLLM())


def run(chat, inputs, repo_url=None):
    lines = []
    feed = iter(inputs)

    def fake_input(prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None   # what input() raises when input runs out

    run_console(chat, repo_url, input_fn=fake_input,
                out=lambda *a, end="\n", flush=False: lines.append(" ".join(map(str, a)) + end))
    return "".join(lines)


def test_repochat_opens_an_already_ingested_repo(data):
    session = make_chat(data).open("https://github.com/o/r", progress=lambda m: None)
    assert session.repo == "o/r" and len(session.index.chunks) == 3


def test_console_start_ask_end(data):
    llm = ScriptedLLM()
    out = run(make_chat(data, llm), ["hello", "start chat https://github.com/o/r",
                                     "markdown heading", "why?", "end chat", "quit"])
    assert "No chat is open" in out
    assert "Chat started about o/r" in out
    assert "It splits by heading" in out and "[1] o/r f1.py" in out
    assert "Transcript saved to" in out and out.rstrip().endswith("Bye.")
    assert [m["role"] for m in llm.calls[1]] == ["system", "user", "assistant", "user"]
    assert list((data / "chats").glob("o__r-*.md"))


def test_console_asks_for_url_and_reports_bad_ones(data):
    out = run(make_chat(data), ["start chat", "not a url", "start chat", "https://github.com/o/r",
                                "end chat", "end chat", "quit"])
    assert "Could not open the chat" in out
    assert "Chat started about o/r" in out
    assert "No chat is open" in out                    # second "end chat"


def test_console_quits_on_end_of_input(data):
    assert run(make_chat(data), []).rstrip().endswith("Bye.")


# ---------------------------------------------------------------- notebook window

def test_notebook_window_full_chat(data):
    pytest.importorskip("ipywidgets")
    from cei.chat.notebook import ChatWindow

    llm = ScriptedLLM()
    window = ChatWindow(make_chat(data, llm), "https://github.com/o/r")
    assert window.question.disabled and window.end_button.disabled

    window.new_button.click()
    assert window.session is not None and not window.question.disabled
    assert "Chatting about o/r" in window.status.value

    for q in ["markdown heading", "why?"]:
        window.question.value = q
        window.send_button.click()
    assert len(window.messages.children) == 4                 # 2 questions, 2 answers
    assert "It splits by heading" in window.messages.children[1].value
    assert "o/r f1.py" in window.messages.children[1].value   # sources listed
    assert len(llm.calls[1]) == 4                             # history was sent

    window.end_button.click()
    assert window.session is None and window.question.disabled
    assert "Transcript saved to" in window.status.value


def test_notebook_window_escapes_html_and_reports_errors(data):
    pytest.importorskip("ipywidgets")
    from cei.chat.notebook import ChatWindow

    window = ChatWindow(make_chat(data, ScriptedLLM("<script>x</script>")), "nonsense")
    window.new_chat()
    assert window.session is None and "Could not open the chat" in window.status.value

    window.repo_box.value = "https://github.com/o/r"
    window.new_chat()
    window.question.value = "<b>hi</b>"
    window.send()
    assert "<script>" not in window.messages.children[1].value
    assert "&lt;b&gt;hi&lt;/b&gt;" in window.messages.children[0].value
