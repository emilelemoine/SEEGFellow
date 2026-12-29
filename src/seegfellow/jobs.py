"""Long jobs, each in its own process, one at a time."""

from __future__ import annotations


class JobError(Exception):
    """A failure whose message is shown to the user as written, in a reply or a job event."""

    def __init__(self, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field

    def to_json(self) -> dict:
        error = {"code": self.code, "message": self.message}
        return error if self.field is None else {**error, "field": self.field}
