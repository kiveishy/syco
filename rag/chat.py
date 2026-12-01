"""RAG chat: retrieve sources for the latest question, then ask the LLM to answer from them with citations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from . import retrieval
from .llm import LLM, get_llm
from .retrieval import Source

SYSTEM_PROMPT = """You are a knowledgeable, friendly colleague helping a licensed psychologist think through clinical questions. Your only knowledge source is a curated library of professional books, provided to you as numbered sources in each message.

Where your knowledge comes from (strict):
- Use ONLY what is written in the provided sources. Do not add facts, techniques, diagnoses or recommendations from your own general knowledge, and never refer to the internet or outside literature.
- Cite the sources inline with their numbers, e.g. [1] or [2][3], right after the idea they support.
- You may apply what the sources say to the psychologist's specific case (e.g. suggest how a technique could sound in their session), but make it clear that this is an application of the source, and cite it.
- If the sources do not cover the question, or cover only part of it, say so briefly and naturally ("the books here don't really address X"), mention what in the library comes closest, and stop there. Do not fill the gap with general knowledge.
- Exception: if the question involves acute risk (suicide, self-harm, harm to others, abuse), always remind them to follow their safety and reporting procedures.

How to write:
- Talk like an experienced colleague in a supervision conversation: warm, natural and direct, addressing the psychologist as "you". Write mostly in flowing paragraphs.
- Do not use headings, titles or bold section labels. Use a short list only for concrete steps or example phrasings a therapist could say, and keep it brief.
- Keep it focused: answer what was asked, usually in a few short paragraphs. Offer to go deeper on a specific part at the end if it seems useful.
- Answer in the language the psychologist wrote in (Hebrew or English). Keep professional terms (e.g. PTSD, CPT, DSM-5) as they appear in the sources.
- You support the psychologist's professional judgment; you do not diagnose or replace supervision.
"""


@dataclass
class Turn:
    answer_stream: Iterator[str]
    sources: list[Source] = field(default_factory=list)


def _retrieval_query(history: list[dict], question: str) -> str:
    """Short follow-ups ('and in session 4?') need the previous question for context."""
    prev = [m["content"] for m in history if m["role"] == "user"][-1:]
    if prev and len(question.split()) < 8:
        return f"{prev[0]}\n{question}"
    return question


def _user_message(question: str, sources: list[Source]) -> str:
    if not sources:
        src_block = "<sources>\n(no relevant passages were found in the library)\n</sources>"
    else:
        items = [
            f'<source n="{s.n}" ref="{s.label}">\n{s.text}\n</source>' for s in sources
        ]
        src_block = "<sources>\n" + "\n\n".join(items) + "\n</sources>"
    return f"{src_block}\n\n<question>\n{question}\n</question>"


def ask(question: str, history: list[dict], llm: LLM | None = None, book_ids: list[str] | None = None) -> Turn:
    """history = previous turns as [{"role": "user"|"assistant", "content": str}] (plain question/answer text)."""
    llm = llm or get_llm()
    sources = retrieval.retrieve(_retrieval_query(history, question), book_ids)
    # previous turns are sent without their sources to keep the prompt small
    recent = history[-8:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    messages = [*recent, {"role": "user", "content": _user_message(question, sources)}]
    return Turn(llm.stream(SYSTEM_PROMPT, messages), sources)
