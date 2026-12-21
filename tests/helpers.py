import json
import re
from pathlib import Path
from types import SimpleNamespace


class FakeChat:
    """Stand-in for the OpenAI chat client.

    `handlers` maps a task name (ROUTE, GRADE, REWRITE, GENERATE) to a function that
    takes the user message and returns a dict (sent as JSON) or a raw string.
    An unexpected task fails the test. Every call is recorded in `calls`.
    """

    def __init__(self, **handlers):
        self.handlers = handlers
        self.calls: list[SimpleNamespace] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, model, messages, response_format=None):
        system, user = messages[0]["content"], messages[1]["content"]
        task = re.match(r"TASK: (\w+)", system).group(1)
        self.calls.append(SimpleNamespace(task=task, system=system, user=user, model=model))
        if task not in self.handlers:
            raise AssertionError(f"unexpected {task} call")
        reply = self.handlers[task](user)
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    @property
    def tasks(self):
        return [call.task for call in self.calls]

    def prompts(self, task):
        return [call for call in self.calls if call.task == task]


class FakeOpenAI:
    """Deterministic stand-in for the OpenAI client; records every embed call."""

    def __init__(self, exact=None, markers=None):
        self.exact = exact or {}  # full text (lowercase) -> vector
        self.markers = markers or {}  # substring (lowercase) -> vector
        self.calls: list[list[str]] = []
        self.embeddings = self

    def create(self, model, input):
        assert model == "text-embedding-3-small"
        self.calls.append(list(input))
        data = [
            SimpleNamespace(index=i, embedding=self._vector(text))
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))  # order must not matter

    def _vector(self, text):
        lowered = text.lower().strip()
        if lowered in self.exact:
            return self.exact[lowered]
        for marker, vector in self.markers.items():
            if marker in lowered:
                return vector
        return [0.0, 0.0, 1.0]

    @property
    def embedded_texts(self):
        return [text for call in self.calls for text in call]


def write_doc(docs_dir: Path, name, doc_id, team, sections, version="1.0", status="current"):
    docs_dir.mkdir(exist_ok=True)
    status_line = f"status: {status}\n" if status else ""
    body = "\n".join(f"## {heading}\n{content}\n" for heading, content in sections.items())
    (docs_dir / name).write_text(
        f"---\ntitle: {doc_id.title()}\ndoc_id: {doc_id}\nteam: {team}\n"
        f"date: 2026-01-01\nversion: {version}\n{status_line}---\n\n# T\n\n{body}",
        encoding="utf-8",
    )


def blocks(user):
    """(index, text) for every <document> block in a prompt."""
    return [
        (int(i), text)
        for i, text in re.findall(r'<document index="(\d+)"[^>]*>\n(.*?)\n</document>', user, re.DOTALL)
    ]


def route_search(_):
    return {"route": "search"}


def grade_by(*keywords):
    def handler(user):
        hits = [i for i, text in blocks(user) if any(k in text.lower() for k in keywords)]
        return {"relevant": hits}

    return handler


def answer_from(answer, *keywords):
    def handler(user):
        hits = [i for i, text in blocks(user) if any(k in text.lower() for k in keywords)]
        return {"answerable": True, "answer": answer, "citations": hits}

    return handler


def rewrite_to(query):
    return lambda _: {"query": query}
