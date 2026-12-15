from dataclasses import dataclass
from typing import Any


@dataclass
class FATransition:
    id: str
    src: str
    symbol: str | None
    dst: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "from": self.src,
            "symbol": self.symbol,
            "to": self.dst,
        }


@dataclass
class FA:
    type: str  # "DFA" | "NFA" | "ENFA"
    states: list[str]
    alphabet: list[str]
    start_state: str
    accept_states: list[str]
    transitions: list[FATransition]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "states": list(self.states),
            "alphabet": list(self.alphabet),
            "start_state": self.start_state,
            "accept_states": list(self.accept_states),
            "transitions": [t.to_dict() for t in self.transitions],
        }


@dataclass
class CFGProduction:
    id: str
    lhs: str
    rhs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "lhs": self.lhs,
            "rhs": list(self.rhs),
        }


@dataclass
class CFG:
    type: str  # "CFG"
    variables: list[str]
    terminals: list[str]
    start_symbol: str
    productions: list[CFGProduction]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "variables": list(self.variables),
            "terminals": list(self.terminals),
            "start_symbol": self.start_symbol,
            "productions": [p.to_dict() for p in self.productions],
        }


@dataclass
class PDATransition:
    id: str
    src: str
    input_symbol: str | None
    pop: str
    push: list[str]
    dst: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "from": self.src,
            "input_symbol": self.input_symbol,
            "pop": self.pop,
            "push": list(self.push),
            "to": self.dst,
        }


@dataclass
class PDA:
    type: str  # "PDA"
    states: list[str]
    alphabet: list[str]
    stack_alphabet: list[str]
    start_state: str
    initial_stack_symbol: str
    accept_states: list[str]
    acceptance: str  # "final_state" | "empty_stack"
    transitions: list[PDATransition]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "states": list(self.states),
            "alphabet": list(self.alphabet),
            "stack_alphabet": list(self.stack_alphabet),
            "start_state": self.start_state,
            "initial_stack_symbol": self.initial_stack_symbol,
            "accept_states": list(self.accept_states),
            "acceptance": self.acceptance,
            "transitions": [t.to_dict() for t in self.transitions],
        }


@dataclass
class TMTransition:
    id: str
    src: str
    read: str
    write: str
    move: str  # "L" | "R" | "S"
    dst: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "from": self.src,
            "read": self.read,
            "write": self.write,
            "move": self.move,
            "to": self.dst,
        }


@dataclass
class TM:
    type: str  # "TM"
    deterministic: bool
    states: list[str]
    alphabet: list[str]
    tape_alphabet: list[str]
    blank_symbol: str
    start_state: str
    accept_states: list[str]
    reject_states: list[str]
    transitions: list[TMTransition]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "deterministic": self.deterministic,
            "states": list(self.states),
            "alphabet": list(self.alphabet),
            "tape_alphabet": list(self.tape_alphabet),
            "blank_symbol": self.blank_symbol,
            "start_state": self.start_state,
            "accept_states": list(self.accept_states),
            "reject_states": list(self.reject_states),
            "transitions": [t.to_dict() for t in self.transitions],
        }
