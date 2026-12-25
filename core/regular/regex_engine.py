from dataclasses import dataclass
from typing import Any

from core.errors import ContractError
from core.models import FA, FATransition
from core.regular.simulator import simulate_fa
from core.regular.transforms import TraceBuilder

REGEX_EPS = "ε"
REGEX_EMPTY = "∅"
SPECIAL_CHARS = set("|*+?()'\\")


# ---------------------------------------------------------------------------
# 1. Tokenizer (strictly following Chapter 7 rules)
# ---------------------------------------------------------------------------

@dataclass
class Token:
    kind: str  # "LITERAL" | "EPS" | "EMPTY" | "UNION" | "STAR" | "PLUS" | "OPT" | "LPAREN" | "RPAREN"
    value: str


def tokenize_regex(pattern: str, alphabet: set[str]) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]

        # Whitespace outside single quotes is ignored
        if ch.isspace():
            i += 1
            continue

        if ch == "|":
            tokens.append(Token("UNION", "|"))
            i += 1
        elif ch == "*":
            tokens.append(Token("STAR", "*"))
            i += 1
        elif ch == "+":
            tokens.append(Token("PLUS", "+"))
            i += 1
        elif ch == "?":
            tokens.append(Token("OPT", "?"))
            i += 1
        elif ch == "(":
            tokens.append(Token("LPAREN", "("))
            i += 1
        elif ch == ")":
            tokens.append(Token("RPAREN", ")"))
            i += 1
        elif ch == REGEX_EPS:
            tokens.append(Token("EPS", REGEX_EPS))
            i += 1
        elif ch == REGEX_EMPTY:
            tokens.append(Token("EMPTY", REGEX_EMPTY))
            i += 1
        elif ch == "\\":
            if i + 1 >= n:
                raise ContractError("INVALID_REGEX", "Trailing backslash in regex.")
            nxt = pattern[i + 1]
            if nxt not in SPECIAL_CHARS:
                raise ContractError("INVALID_REGEX", f"Invalid escape sequence '\\{nxt}' outside quotes.")
            if nxt not in alphabet:
                raise ContractError("INVALID_REGEX", f"Token '{nxt}' is not in the provided alphabet.")
            tokens.append(Token("LITERAL", nxt))
            i += 2
        elif ch == "'":
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = pattern[i]
                if c == "\\":
                    if i + 1 >= n:
                        raise ContractError("INVALID_REGEX", "Trailing backslash inside single quotes.")
                    nxt = pattern[i + 1]
                    if nxt not in ("'", "\\"):
                        raise ContractError("INVALID_REGEX", f"Invalid escape sequence '\\{nxt}' inside quotes.")
                    buf.append(nxt)
                    i += 2
                elif c == "'":
                    closed = True
                    i += 1
                    break
                else:
                    buf.append(c)
                    i += 1
            if not closed:
                raise ContractError("INVALID_REGEX", "Unclosed single-quoted token in regex.")
            tok_val = "".join(buf)
            if not tok_val:
                raise ContractError("INVALID_REGEX", "Empty quoted token '' is not allowed in regex.")
            if tok_val in (REGEX_EPS, REGEX_EMPTY):
                raise ContractError("INVALID_REGEX", f"Reserved symbol '{tok_val}' cannot be used as a literal token.")
            if tok_val not in alphabet:
                raise ContractError("INVALID_REGEX", f"Token '{tok_val}' is not in the provided alphabet.")
            tokens.append(Token("LITERAL", tok_val))
        else:
            if ch not in alphabet:
                raise ContractError("INVALID_REGEX", f"Symbol '{ch}' is not in the provided alphabet.")
            tokens.append(Token("LITERAL", ch))
            i += 1

    if not tokens:
        raise ContractError("INVALID_REGEX", "Empty regular expression is not valid; use 'ε' for empty string.")

    return tokens


# ---------------------------------------------------------------------------
# 2. Syntax Tree (AST) & Recursive Descent Parser
# ---------------------------------------------------------------------------

@dataclass
class ASTNode:
    kind: str  # "LITERAL" | "EPS" | "EMPTY" | "UNION" | "CONCAT" | "STAR" | "PLUS" | "OPT"
    value: str | None = None
    left: "ASTNode | None" = None
    right: "ASTNode | None" = None


class RegexParser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> ASTNode:
        node = self._parse_union()
        if self._peek() is not None:
            raise ContractError("INVALID_REGEX", f"Unexpected token '{self._peek().value}'.")
        return node

    def _parse_union(self) -> ASTNode:
        node = self._parse_concat()
        while (tok := self._peek()) is not None and tok.kind == "UNION":
            self._consume()
            right = self._parse_concat()
            node = ASTNode("UNION", left=node, right=right)
        return node

    def _parse_concat(self) -> ASTNode:
        node = self._parse_postfix()
        while (tok := self._peek()) is not None and tok.kind in ("LITERAL", "EPS", "EMPTY", "LPAREN"):
            right = self._parse_postfix()
            node = ASTNode("CONCAT", left=node, right=right)
        return node

    def _parse_postfix(self) -> ASTNode:
        node = self._parse_atom()
        while (tok := self._peek()) is not None and tok.kind in ("STAR", "PLUS", "OPT"):
            self._consume()
            node = ASTNode(tok.kind, left=node)
        return node

    def _parse_atom(self) -> ASTNode:
        tok = self._peek()
        if tok is None:
            raise ContractError("INVALID_REGEX", "Unexpected end of regular expression.")
        if tok.kind == "LITERAL":
            self._consume()
            return ASTNode("LITERAL", value=tok.value)
        if tok.kind == "EPS":
            self._consume()
            return ASTNode("EPS")
        if tok.kind == "EMPTY":
            self._consume()
            return ASTNode("EMPTY")
        if tok.kind == "LPAREN":
            self._consume()
            if (nxt := self._peek()) is not None and nxt.kind == "RPAREN":
                raise ContractError("INVALID_REGEX", "Empty parentheses '()' are not allowed.")
            inner = self._parse_union()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise ContractError("INVALID_REGEX", "Unmatched '(' in regular expression.")
            self._consume()
            return inner
        raise ContractError("INVALID_REGEX", f"Unexpected token '{tok.value}' where an operand was expected.")


# ---------------------------------------------------------------------------
# 3. Thompson Construction (AST -> ENFA)
# ---------------------------------------------------------------------------

def regex_to_enfa(pattern: str, alphabet: list[str]) -> tuple[FA, list[dict[str, Any]]]:
    tokens = tokenize_regex(pattern, set(alphabet))
    ast = RegexParser(tokens).parse()

    trace = TraceBuilder({"regex": pattern, "alphabet": list(alphabet)})
    states: list[str] = []
    transitions: list[FATransition] = []

    def new_state() -> str:
        sid = f"q{len(states)}"
        states.append(sid)
        trace.add("add_state", {"state_id": sid})
        return sid

    def add_tr(src: str, symbol: str | None, dst: str) -> None:
        tr = FATransition(id=f"t{len(transitions) + 1}", src=src, symbol=symbol, dst=dst)
        transitions.append(tr)
        trace.add("add_transition", {"transition": tr.to_dict()})

    def build(node: ASTNode) -> tuple[str, str]:
        if node.kind == "LITERAL":
            s, e = new_state(), new_state()
            add_tr(s, node.value, e)
            return s, e

        if node.kind == "EPS":
            s, e = new_state(), new_state()
            add_tr(s, None, e)
            return s, e

        if node.kind == "EMPTY":
            s, e = new_state(), new_state()
            return s, e

        if node.kind == "CONCAT":
            assert node.left is not None and node.right is not None
            s1, e1 = build(node.left)
            s2, e2 = build(node.right)
            add_tr(e1, None, s2)
            return s1, e2

        if node.kind == "UNION":
            assert node.left is not None and node.right is not None
            s1, e1 = build(node.left)
            s2, e2 = build(node.right)
            s, e = new_state(), new_state()
            add_tr(s, None, s1)
            add_tr(s, None, s2)
            add_tr(e1, None, e)
            add_tr(e2, None, e)
            return s, e

        if node.kind == "STAR":
            assert node.left is not None
            s1, e1 = build(node.left)
            s, e = new_state(), new_state()
            add_tr(s, None, s1)
            add_tr(s, None, e)
            add_tr(e1, None, s1)
            add_tr(e1, None, e)
            return s, e

        if node.kind == "PLUS":
            assert node.left is not None
            s1, e1 = build(node.left)
            s, e = new_state(), new_state()
            add_tr(s, None, s1)
            add_tr(e1, None, s1)
            add_tr(e1, None, e)
            return s, e

        if node.kind == "OPT":
            assert node.left is not None
            s1, e1 = build(node.left)
            s, e = new_state(), new_state()
            add_tr(s, None, s1)
            add_tr(s, None, e)
            add_tr(e1, None, e)
            return s, e

        raise ContractError("INTERNAL_ERROR", f"Unsupported AST node kind '{node.kind}'.")

    start_state, accept_state = build(ast)
    enfa = FA(
        type="ENFA",
        states=states,
        alphabet=list(alphabet),
        start_state=start_state,
        accept_states=[accept_state],
        transitions=transitions,
    )
    return enfa, trace.finish({"machine": enfa.to_dict()})


# ---------------------------------------------------------------------------
# 4. Dispatcher Handlers
# ---------------------------------------------------------------------------

def handle_regex_to_enfa(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    enfa, trace = regex_to_enfa(validated_inp["regex"], validated_inp["alphabet"])
    return {"machine": enfa.to_dict()}, trace


def handle_regex_membership(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pattern = validated_inp["regex"]
    alphabet = validated_inp["alphabet"]
    word = validated_inp["word"]
    word_is_str = validated_inp["word_is_str"]

    trace = TraceBuilder({
        "regex": pattern,
        "alphabet": list(alphabet),
        "word": "".join(word) if word_is_str else list(word),
    })

    enfa, _ = regex_to_enfa(pattern, alphabet)
    trace.add("compute", {"name": "enfa_built", "value": {"states": len(enfa.states), "transitions": len(enfa.transitions)}})

    sim_result, _ = simulate_fa(enfa, word, word_is_str=word_is_str)
    accepted = bool(sim_result["accepted"])
    trace.add("compute", {"name": "membership_decision", "value": accepted})

    witness = (
        {"machine": enfa.to_dict(), "accepting_path": sim_result["accepting_path"]}
        if accepted
        else None
    )
    result = {
        "accepted": accepted,
        "witness": witness,
    }
    return result, trace.finish(result)
