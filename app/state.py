from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ConversationState:
    session_id: str
    history: list[dict[str, Any]] = field(default_factory=list)

    def add_turn(
        self,
        question: str,
        answer: str,
        metadata: dict | None = None,
    ):
        self.history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "question": question,
                "answer": answer,
                "metadata": metadata or {},
            }
        )

    def get_history(self):
        return self.history

    def dump(self):
        return {
            "session_id": self.session_id,
            "history": self.history,
        }

    def clear(self):
        self.history.clear()