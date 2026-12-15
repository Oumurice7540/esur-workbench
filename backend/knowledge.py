"""Local search over reviewed ESUR documentation. This module never reads loaded worksheets."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import log
from pathlib import Path
import re
import unicodedata

from esur_desktop import contract


_ROOT = Path(__file__).resolve().parent
_GUIDE = "knowledge-guide.md"
_GUIDE_DIGEST = "1f195e2105bd17ee10d1e56fe8cad4d8d0a3721a7ac47a60eeacbf86740e0373"
_HEADING = re.compile(r"(?m)^#{1,6} +(.+?)[ \t]*$")
_WORD = re.compile(r"[a-z0-9]+(?:[_-][a-z0-9]+)*|[\u3400-\u9fff]+")
_STOP = {"esur", "the", "and", "的", "是", "有", "和", "與", "請", "我", "你",
         "怎麼", "什麼", "哪裡", "可以", "多少", "一下", "想知", "知道"}
_MAX_EXCERPT = 1800


def _identifier(term):
    return term.isascii() and term != "f1" and any(char.isalpha() for char in term) and (
        "_" in term or any(char.isdigit() for char in term)
    )


def _terms(text):
    for match in _WORD.finditer(unicodedata.normalize("NFKC", text).casefold()):
        term = match.group()
        if term.isascii():
            if term not in _STOP and len(term) > 1:
                yield term
                yield from (word for word in re.split(r"[-_]", term)
                            if word != term and len(word) > 1 and word not in _STOP)
        else:
            yield from (term[index:index + 2] for index in range(len(term) - 1)
                        if term[index:index + 2] not in _STOP)


def _markdown(file, sections):
    headings = list(_HEADING.finditer(file))
    for index, match in enumerate(headings):
        heading = match[1].strip()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(file)
        text = file[match.end():end].strip()
        if sections is not None and sha256(text.encode()).hexdigest() != sections.get(heading):
            continue
        if text:
            yield heading, text


def _passages(text):
    passage = []
    length = 0
    for line in text.splitlines():
        if passage and length + len(line) + 1 > _MAX_EXCERPT:
            yield "\n".join(passage).strip()
            passage = []
            length = 0
        passage.append(line[:_MAX_EXCERPT])
        length += len(passage[-1]) + 1
    if passage:
        yield "\n".join(passage).strip()


@lru_cache(maxsize=1)
def _index(files):
    entries = []

    def add(file, heading, text):
        for passage in _passages(text):
            if passage:
                record = {"file": file, "section": heading, "text": passage}
                terms = Counter(_terms(f"{file} {heading} {heading} {passage}"))
                entries.append((record, terms))

    for path, _, _ in files:
        try:
            if path.resolve() != path or path.stat().st_size > 512_000:
                continue
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError, RuntimeError):
            continue
        if path.name == _GUIDE and sha256(text.encode()).hexdigest() != _GUIDE_DIGEST:
            continue
        for heading, body in _markdown(text, None):
            add(path.name, heading, body)

    for name in contract.RAW_ORDER:
        label, group = contract.field_label(name), contract.raw_group(name)
        description = f"{name}（{label}）屬於「{group}」，是 ESUR 原始輸入欄位。"
        if name in contract.BINARY:
            description += "使用 0／1 指示，1 表示有紀錄；缺失與無效值另行處理。"
        add("contract.py", f"{name}｜{label}", description)
    frequency = Counter(term for _, terms in entries for term in terms)
    return entries, frequency


def search(query):
    """Return at most four ranked excerpts, with no network or filesystem paths in results."""
    terms = set(_terms(query))
    if not terms:
        return []
    files = []
    for path in (_ROOT / _GUIDE,):
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append((path, stat.st_mtime_ns, stat.st_size))
    entries, frequency = _index(tuple(files))
    identifiers = {term for term in terms if _identifier(term) and term in frequency}
    ranked = []
    for record, counts in entries:
        if identifiers and identifiers.isdisjoint(counts):
            continue
        score = sum((2.5 if term in identifiers else 1) *
                    log(1 + len(entries) / frequency[term]) * counts[term] / (counts[term] + 1)
                    for term in terms if term in counts)
        if score:
            ranked.append((score, record))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in ranked[:4]]
