"""Linear undo/redo history of immutable document states."""
from __future__ import annotations

from .model import DocumentState


class History:
    def __init__(self, limit: int = 100):
        self.limit = limit
        self.states: list[DocumentState] = []
        self.index = -1

    @property
    def current(self) -> DocumentState | None:
        return self.states[self.index] if self.index >= 0 else None

    def push(self, state: DocumentState) -> None:
        del self.states[self.index + 1:]
        self.states.append(state)
        if len(self.states) > self.limit:
            # Keep the first state (the loaded image) so the start is always reachable.
            del self.states[1]
        self.index = len(self.states) - 1

    def reset(self, state: DocumentState) -> None:
        self.states, self.index = [state], 0

    def can_undo(self) -> bool:
        return self.index > 0

    def can_redo(self) -> bool:
        return self.index < len(self.states) - 1

    def undo(self) -> DocumentState | None:
        if self.can_undo():
            self.index -= 1
        return self.current

    def redo(self) -> DocumentState | None:
        if self.can_redo():
            self.index += 1
        return self.current

    def jump(self, index: int) -> DocumentState | None:
        if 0 <= index < len(self.states):
            self.index = index
        return self.current
