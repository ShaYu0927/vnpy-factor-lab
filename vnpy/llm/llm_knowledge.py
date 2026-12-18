"""
@brief 从本地 JSON 知识库检索金融研究摘记。
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KnowledgeNote:
    id: str
    source: str
    text: str
    terms: tuple[str, ...]


class FinancialKnowledgeBase:
    def __init__(self, path: str | Path) -> None:
        """
        @brief 加载带来源和检索词的金融摘记。

        @param path (str | Path) UTF-8 JSON 文件，顶层为摘记列表。
        @return None。
        """
        rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("knowledge base must be a nonempty JSON array")
        notes = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("knowledge note must be a JSON object")
            fields = [row.get(key) for key in ("id", "source", "text")]
            terms = row.get("terms")
            if (any(not isinstance(value, str) or not value.strip() for value in fields)
                    or not isinstance(terms, list) or not terms
                    or any(not isinstance(term, str) or not term.strip() for term in terms)):
                raise ValueError("knowledge note requires id, source, text and terms")
            note_id, source, body = fields
            if note_id in notes:
                raise ValueError(f"duplicate knowledge note ID: {note_id}")
            notes[note_id] = KnowledgeNote(note_id, source, body, tuple(terms))
        self.notes = tuple(notes.values())

    def search(self, query: str, *, limit: int = 3) -> tuple[KnowledgeNote, ...]:
        """
        @brief 按匹配的检索词数量返回相关摘记。

        @param query (str) 因子公式或金融研究问题。
        @param limit (int) 最多返回的摘记数。
        @return 相关摘记，匹配分相同时按知识库顺序排列。
        """
        query = query.casefold()
        tokens = set(re.findall(r"[a-z_][a-z_0-9]*", query))
        matches = []
        for note in self.notes:
            terms = {term.strip().casefold() for term in note.terms}
            score = sum(
                term in tokens if re.fullmatch(r"[a-z_][a-z_0-9]*", term) else term in query
                for term in terms
            )
            if score:
                matches.append((score, note))
        matches.sort(key=lambda pair: pair[0], reverse=True)
        return tuple(note for _, note in matches[:max(0, limit)])
