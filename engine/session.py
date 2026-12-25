import json
import uuid
from typing import Any

from core.dispatcher import dispatch_raw_request

BRANCHING_OPERATIONS = {"tm.simulate", "pda.simulate"}


def _detect_mode(operation: str) -> str:
    if operation == "fa.simulate":
        return "fa_simulation"
    if operation in BRANCHING_OPERATIONS:
        return "branching_simulation"
    return "transformation"


class ExecutionSession:
    """Manages step-by-step execution, history navigation, and branch selection."""

    def __init__(
        self,
        operation: str,
        inp: dict[str, Any],
        options: dict[str, Any] | None = None,
        request_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.request_id = request_id or f"ENG-{self.session_id[:8]}"
        self.operation = operation
        self.mode = _detect_mode(operation)
        self.input_payload = inp
        self.options = options

        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "request_id": self.request_id,
            "operation": operation,
            "input": inp,
        }
        if options is not None:
            payload["options"] = options

        raw_response = dispatch_raw_request(json.dumps(payload))
        self.response: dict[str, Any] = (
            json.loads(raw_response) if isinstance(raw_response, str) else raw_response
        )

        self.ok: bool = bool(self.response.get("ok", False))
        self.result: dict[str, Any] | None = self.response.get("result")
        self.error: dict[str, Any] | None = self.response.get("error")
        self.full_trace: list[dict[str, Any]] = list(self.response.get("trace") or [])

        # Branch indexing for non-deterministic simulations (TM / PDA)
        self._branch_nodes: dict[str, dict[str, Any]] = {}
        self._branch_children: dict[str, list[str]] = {}
        self._leaf_branch_ids: list[str] = []
        if self.ok and self.mode == "branching_simulation":
            self._index_branches()

        self.active_branch_id: str | None = None
        self.active_timeline: list[dict[str, Any]] = list(self.full_trace)
        self.current_index: int = 0

    def _index_branches(self) -> None:
        for entry in self.full_trace:
            bid = entry.get("branch_id")
            if not bid:
                continue
            self._branch_nodes[bid] = entry
            self._branch_children.setdefault(bid, [])
            parent_id = entry.get("parent_branch_id")
            if parent_id is not None:
                self._branch_children.setdefault(parent_id, []).append(bid)

        self._leaf_branch_ids = [
            bid for bid, children in self._branch_children.items() if not children
        ]

    def _build_branch_path(self, branch_id: str) -> list[dict[str, Any]]:
        if branch_id not in self._branch_nodes:
            raise ValueError(f"Unknown branch_id '{branch_id}'.")

        path: list[dict[str, Any]] = []
        curr: str | None = branch_id
        visited: set[str] = set()
        while curr is not None and curr not in visited:
            visited.add(curr)
            node = self._branch_nodes[curr]
            path.append(node)
            curr = node.get("parent_branch_id")

        path.reverse()
        return path

    def get_branches(self) -> list[dict[str, Any]]:
        """Returns summary metadata for all terminal (leaf) branches."""
        if self.mode != "branching_simulation" or not self.ok:
            return []

        final_branch_ids = {
            cfg.get("branch_id")
            for cfg in (self.result or {}).get("final_configurations", [])
            if isinstance(cfg, dict)
        }
        status = (self.result or {}).get("status")

        summaries: list[dict[str, Any]] = []
        for bid in self._leaf_branch_ids:
            node = self._branch_nodes[bid]
            path = self._build_branch_path(bid)
            summaries.append(
                {
                    "branch_id": bid,
                    "final_state": node.get("state"),
                    "steps": len(path) - 1,
                    "is_final_result_branch": bid in final_branch_ids,
                    "is_accepting": (status == "accepted" and bid in final_branch_ids),
                }
            )
        return summaries

    def select_branch(self, branch_id: str | None) -> dict[str, Any]:
        """Switches timeline to a specific branch path or back to full BFS trace (None)."""
        if branch_id is None:
            self.active_branch_id = None
            self.active_timeline = list(self.full_trace)
            self.current_index = 0
            return self.get_state()

        if self.mode != "branching_simulation":
            raise ValueError(f"Branch selection is not supported for '{self.operation}'.")

        self.active_timeline = self._build_branch_path(branch_id)
        self.active_branch_id = branch_id
        self.current_index = 0
        return self.get_state()

    @property
    def total_steps(self) -> int:
        return len(self.active_timeline)

    def _compute_status(self) -> str:
        if not self.ok:
            return "error"
        if not self.active_timeline:
            return "completed"
        if self.current_index < len(self.active_timeline) - 1:
            return "running"

        # At the final step of the active timeline
        if self.result is None:
            return "completed"
        if "status" in self.result:
            return str(self.result["status"])
        if "accepted" in self.result:
            if self.result["accepted"] is True:
                return "accepted"
            if self.result["accepted"] is False:
                return "rejected"
            return "incomplete"
        return "completed"

    def next_step(self) -> dict[str, Any]:
        if self.active_timeline and self.current_index < len(self.active_timeline) - 1:
            self.current_index += 1
        return self.get_state()

    def previous_step(self) -> dict[str, Any]:
        if self.current_index > 0:
            self.current_index -= 1
        return self.get_state()

    def reset(self) -> dict[str, Any]:
        self.current_index = 0
        return self.get_state()

    def go_to_step(self, index: int) -> dict[str, Any]:
        if not self.active_timeline:
            self.current_index = 0
            return self.get_state()
        if index < 0 or index >= len(self.active_timeline):
            raise IndexError(
                f"Step index {index} out of range [0, {len(self.active_timeline) - 1}]."
            )
        self.current_index = index
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        current_frame = (
            self.active_timeline[self.current_index] if self.active_timeline else None
        )
        previous_frame = (
            self.active_timeline[self.current_index - 1]
            if self.active_timeline and self.current_index > 0
            else None
        )
        at_end = (
            not self.active_timeline
            or self.current_index == len(self.active_timeline) - 1
        )

        return {
            "session_id": self.session_id,
            "request_id": self.request_id,
            "operation": self.operation,
            "mode": self.mode,
            "ok": self.ok,
            "status": self._compute_status(),
            "current_index": self.current_index,
            "total_frames": len(self.active_timeline),
            "can_step_forward": self.ok and not at_end,
            "can_step_backward": self.ok and self.current_index > 0,
            "active_branch_id": self.active_branch_id,
            "branches": self.get_branches(),
            "current_frame": current_frame,
            "previous_frame": previous_frame,
            "result": self.result,
            "error": self.error,
        }
