from typing import Any

from engine.session import ExecutionSession


class SessionManager:
    """In-memory registry for active execution sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, ExecutionSession] = {}

    def create_session(
        self,
        operation: str,
        inp: dict[str, Any],
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> ExecutionSession:
        session = ExecutionSession(
            operation=operation,
            inp=inp,
            options=options,
            request_id=request_id,
        )
        self._sessions[session.session_id] = session
        return session

    def get_session(self, session_id: str) -> ExecutionSession:
        if session_id not in self._sessions:
            raise KeyError(f"Session '{session_id}' not found.")
        return self._sessions[session_id]

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())
