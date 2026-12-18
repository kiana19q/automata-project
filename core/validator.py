import json
from typing import Any

from core.errors import SCHEMA_VERSION, ContractError
from core.models import (
    CFG,
    CFGProduction,
    FA,
    FATransition,
    PDA,
    PDATransition,
    TM,
    TMTransition,
)

RESERVED_SYMBOLS = {"ε", "∅"}

VALID_OPERATIONS = {
    "regex.to_enfa",
    "regex.membership",
    "fa.remove_epsilon",
    "fa.determinize",
    "fa.minimize",
    "fa.to_regex",
    "regular_grammar.to_fa",
    "fa.to_regular_grammar",
    "fa.language_operation",
    "fa.simulate",
    "cfg.simplify",
    "cfg.to_cnf",
    "cfg.to_gnf",
    "cfg.derive",
    "cfg.generate",
    "cfg.to_pda",
    "pda.to_cfg",
    "pda.convert_acceptance",
    "pda.membership",
    "pda.simulate",
    "tm.simulate",
}

UNARY_LANG_OPS = {"complement", "star", "reversal"}
BINARY_LANG_OPS = {"union", "intersection", "difference", "symmetric_difference", "concat"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _validate_unique_str_list(
    value: Any,
    field_name: str,
    error_code: str,
    forbid_reserved: bool = False,
) -> list[str]:
    if not isinstance(value, list):
        raise ContractError("INVALID_SCHEMA", f"Field '{field_name}' must be an array.")
    seen: set[str] = set()
    for item in value:
        if not _is_non_empty_str(item):
            raise ContractError(error_code, f"All items in '{field_name}' must be non-empty strings.")
        if forbid_reserved and item in RESERVED_SYMBOLS:
            raise ContractError(error_code, f"Reserved symbol '{item}' is not allowed in '{field_name}'.")
        if item in seen:
            raise ContractError(error_code, f"Duplicate entry '{item}' in '{field_name}'.")
        seen.add(item)
    return list(value)


def parse_json_strict(raw: str) -> dict[str, Any]:
    if raw.startswith("\ufeff"):
        raise ContractError("INVALID_JSON", "UTF-8 BOM is not allowed.")

    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ContractError("INVALID_JSON", f"Duplicate JSON key: '{k}'.")
            obj[k] = v
        return obj

    def _no_special_constants(token: str) -> Any:
        raise ContractError("INVALID_JSON", f"Invalid JSON constant: '{token}'.")

    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_no_special_constants,
        )
    except ContractError:
        raise
    except json.JSONDecodeError as exc:
        raise ContractError("INVALID_JSON", f"Malformed JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ContractError("INVALID_SCHEMA", "Top-level JSON value must be an object.")
    return parsed


def validate_envelope(payload: dict[str, Any]) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    allowed_keys = {"schema_version", "request_id", "operation", "input", "options"}
    extra_keys = set(payload.keys()) - allowed_keys
    if extra_keys:
        raise ContractError("INVALID_SCHEMA", f"Unexpected top-level fields: {sorted(extra_keys)}.")

    for req_key in ("schema_version", "request_id", "operation", "input"):
        if req_key not in payload:
            raise ContractError("INVALID_SCHEMA", f"Missing required field '{req_key}'.")

    version = payload["schema_version"]
    request_id = payload["request_id"]
    operation = payload["operation"]
    inp = payload["input"]
    options = payload.get("options", {})

    if not isinstance(version, str):
        raise ContractError("INVALID_SCHEMA", "Field 'schema_version' must be a string.")
    if not _is_non_empty_str(request_id):
        raise ContractError("INVALID_SCHEMA", "Field 'request_id' must be a non-empty string.")
    if not _is_non_empty_str(operation):
        raise ContractError("INVALID_SCHEMA", "Field 'operation' must be a non-empty string.")
    if not isinstance(inp, dict):
        raise ContractError("INVALID_SCHEMA", "Field 'input' must be an object.")
    if not isinstance(options, dict):
        raise ContractError("INVALID_SCHEMA", "Field 'options' must be an object.")

    if version != SCHEMA_VERSION:
        raise ContractError("UNSUPPORTED_VERSION", f"Unsupported schema_version '{version}'.")
    if operation not in VALID_OPERATIONS:
        raise ContractError("UNKNOWN_OPERATION", f"Unknown operation '{operation}'.")

    return request_id, operation, inp, options


def validate_options(operation: str, options: dict[str, Any]) -> dict[str, Any]:
    if operation in ("pda.simulate", "tm.simulate"):
        allowed = {"max_steps", "max_configurations", "strategy"}
        extra = set(options.keys()) - allowed
        if extra:
            raise ContractError("INVALID_OPTIONS", f"Unsupported options: {sorted(extra)}.")

        max_steps = options.get("max_steps", 10000)
        max_configs = options.get("max_configurations", 10000)
        strategy = options.get("strategy", "bfs")

        if not _is_int(max_steps) or max_steps <= 0:
            raise ContractError("INVALID_OPTIONS", "'max_steps' must be a positive integer.")
        if not _is_int(max_configs) or max_configs <= 0:
            raise ContractError("INVALID_OPTIONS", "'max_configurations' must be a positive integer.")
        if strategy != "bfs":
            raise ContractError("INVALID_OPTIONS", "Only 'bfs' strategy is supported.")

        return {
            "max_steps": max_steps,
            "max_configurations": max_configs,
            "strategy": strategy,
        }

    if operation == "cfg.derive":
        extra = set(options.keys()) - {"max_steps"}
        if extra:
            raise ContractError("INVALID_OPTIONS", f"Unsupported options: {sorted(extra)}.")
        max_steps = options.get("max_steps", 10000)
        if not _is_int(max_steps) or max_steps <= 0:
            raise ContractError("INVALID_OPTIONS", "'max_steps' must be a positive integer.")
        return {"max_steps": max_steps}

    if options:
        raise ContractError("INVALID_OPTIONS", f"Operation '{operation}' does not accept options.")
    return {}


def validate_word(word: Any, alphabet: set[str]) -> tuple[list[str], bool]:
    """Returns (tokens, is_string_representation)."""
    if isinstance(word, str):
        tokens = list(word)
        is_str = True
    elif isinstance(word, list):
        if not all(_is_non_empty_str(sym) for sym in word):
            raise ContractError("INVALID_WORD", "All elements in word array must be non-empty strings.")
        tokens = list(word)
        is_str = False
    else:
        raise ContractError("INVALID_SCHEMA", "Field 'word' must be a string or an array of strings.")

    for sym in tokens:
        if sym not in alphabet:
            raise ContractError("INVALID_WORD", f"Symbol '{sym}' is not in the alphabet.")
    return tokens, is_str


def validate_fa(data: Any, allowed_types: set[str]) -> FA:
    if not isinstance(data, dict):
        raise ContractError("INVALID_SCHEMA", "Field 'machine' must be an object.")
    required = {"type", "states", "alphabet", "start_state", "accept_states", "transitions"}
    missing = required - set(data.keys())
    if missing:
        raise ContractError("INVALID_SCHEMA", f"Missing FA fields: {sorted(missing)}.")

    mtype = data["type"]
    if not isinstance(mtype, str):
        raise ContractError("INVALID_SCHEMA", "Machine 'type' must be a string.")
    if mtype not in allowed_types:
        raise ContractError("INVALID_MODEL_TYPE", f"Model type '{mtype}' is not valid for this operation.")

    states = _validate_unique_str_list(data["states"], "states", "INVALID_STATE")
    state_set = set(states)
    alphabet = _validate_unique_str_list(data["alphabet"], "alphabet", "INVALID_ALPHABET", forbid_reserved=True)
    alpha_set = set(alphabet)

    start_state = data["start_state"]
    if not _is_non_empty_str(start_state) or start_state not in state_set:
        raise ContractError("INVALID_STATE", f"Invalid start_state '{start_state}'.")

    accept_states = _validate_unique_str_list(data["accept_states"], "accept_states", "INVALID_STATE")
    for st in accept_states:
        if st not in state_set:
            raise ContractError("INVALID_STATE", f"Accept state '{st}' is not in states.")

    if not isinstance(data["transitions"], list):
        raise ContractError("INVALID_SCHEMA", "Field 'transitions' must be an array.")

    transitions: list[FATransition] = []
    seen_ids: set[str] = set()
    dfa_pairs: set[tuple[str, str]] = set()

    for idx, t in enumerate(data["transitions"]):
        if not isinstance(t, dict):
            raise ContractError("INVALID_SCHEMA", f"Transition at index {idx} must be an object.")
        if not {"id", "from", "symbol", "to"}.issubset(t.keys()):
            raise ContractError("INVALID_SCHEMA", f"Transition at index {idx} is missing required fields.")

        tid, src, sym, dst = t["id"], t["from"], t["symbol"], t["to"]
        if not _is_non_empty_str(tid) or tid in seen_ids:
            raise ContractError("INVALID_TRANSITION", f"Transition id '{tid}' is invalid or duplicated.")
        seen_ids.add(tid)

        if src not in state_set or dst not in state_set:
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' references an unknown state.")

        if sym is None:
            if mtype != "ENFA":
                raise ContractError("INVALID_TRANSITION", f"Epsilon transition '{tid}' is not allowed in {mtype}.")
        elif not _is_non_empty_str(sym) or sym not in alpha_set:
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' has invalid symbol '{sym}'.")
        elif mtype == "DFA":
            pair = (src, sym)
            if pair in dfa_pairs:
                raise ContractError("INVALID_TRANSITION", f"DFA has multiple transitions for ({src}, {sym}).")
            dfa_pairs.add(pair)

        transitions.append(FATransition(id=tid, src=src, symbol=sym, dst=dst))

    return FA(
        type=mtype,
        states=states,
        alphabet=alphabet,
        start_state=start_state,
        accept_states=accept_states,
        transitions=transitions,
    )


def validate_cfg(data: Any) -> CFG:
    if not isinstance(data, dict):
        raise ContractError("INVALID_SCHEMA", "Field 'grammar' must be an object.")
    required = {"type", "variables", "terminals", "start_symbol", "productions"}
    missing = required - set(data.keys())
    if missing:
        raise ContractError("INVALID_SCHEMA", f"Missing CFG fields: {sorted(missing)}.")

    if data["type"] != "CFG":
        raise ContractError("INVALID_MODEL_TYPE", f"Expected model type 'CFG', got '{data['type']}'.")

    variables = _validate_unique_str_list(data["variables"], "variables", "INVALID_GRAMMAR", forbid_reserved=True)
    terminals = _validate_unique_str_list(data["terminals"], "terminals", "INVALID_ALPHABET", forbid_reserved=True)
    var_set, term_set = set(variables), set(terminals)

    if var_set & term_set:
        raise ContractError("INVALID_GRAMMAR", "Variables and terminals must be disjoint.")

    start_symbol = data["start_symbol"]
    if not _is_non_empty_str(start_symbol) or start_symbol not in var_set:
        raise ContractError("INVALID_GRAMMAR", f"Invalid start_symbol '{start_symbol}'.")

    if not isinstance(data["productions"], list):
        raise ContractError("INVALID_SCHEMA", "Field 'productions' must be an array.")

    all_symbols = var_set | term_set
    productions: list[CFGProduction] = []
    seen_ids: set[str] = set()

    for idx, p in enumerate(data["productions"]):
        if not isinstance(p, dict):
            raise ContractError("INVALID_SCHEMA", f"Production at index {idx} must be an object.")
        if not {"id", "lhs", "rhs"}.issubset(p.keys()):
            raise ContractError("INVALID_SCHEMA", f"Production at index {idx} is missing required fields.")

        pid, lhs, rhs = p["id"], p["lhs"], p["rhs"]
        if not _is_non_empty_str(pid) or pid in seen_ids:
            raise ContractError("INVALID_GRAMMAR", f"Production id '{pid}' is invalid or duplicated.")
        seen_ids.add(pid)

        if lhs not in var_set:
            raise ContractError("INVALID_GRAMMAR", f"Production '{pid}' has invalid lhs '{lhs}'.")
        if not isinstance(rhs, list):
            raise ContractError("INVALID_SCHEMA", f"Production '{pid}' rhs must be an array.")
        for sym in rhs:
            if not _is_non_empty_str(sym) or sym not in all_symbols:
                raise ContractError("INVALID_GRAMMAR", f"Production '{pid}' references unknown symbol '{sym}'.")

        productions.append(CFGProduction(id=pid, lhs=lhs, rhs=list(rhs)))

    return CFG(
        type="CFG",
        variables=variables,
        terminals=terminals,
        start_symbol=start_symbol,
        productions=productions,
    )


def validate_pda(data: Any) -> PDA:
    if not isinstance(data, dict):
        raise ContractError("INVALID_SCHEMA", "Field 'machine' must be an object.")
    required = {
        "type", "states", "alphabet", "stack_alphabet", "start_state",
        "initial_stack_symbol", "accept_states", "acceptance", "transitions",
    }
    missing = required - set(data.keys())
    if missing:
        raise ContractError("INVALID_SCHEMA", f"Missing PDA fields: {sorted(missing)}.")

    if data["type"] != "PDA":
        raise ContractError("INVALID_MODEL_TYPE", f"Expected model type 'PDA', got '{data['type']}'.")

    states = _validate_unique_str_list(data["states"], "states", "INVALID_STATE")
    state_set = set(states)
    alphabet = _validate_unique_str_list(data["alphabet"], "alphabet", "INVALID_ALPHABET", forbid_reserved=True)
    alpha_set = set(alphabet)
    stack_alphabet = _validate_unique_str_list(
        data["stack_alphabet"], "stack_alphabet", "INVALID_ALPHABET", forbid_reserved=True
    )
    stack_set = set(stack_alphabet)

    start_state = data["start_state"]
    if not _is_non_empty_str(start_state) or start_state not in state_set:
        raise ContractError("INVALID_STATE", f"Invalid start_state '{start_state}'.")

    init_stack = data["initial_stack_symbol"]
    if not _is_non_empty_str(init_stack) or init_stack not in stack_set:
        raise ContractError("INVALID_ALPHABET", f"Invalid initial_stack_symbol '{init_stack}'.")

    accept_states = _validate_unique_str_list(data["accept_states"], "accept_states", "INVALID_STATE")
    for st in accept_states:
        if st not in state_set:
            raise ContractError("INVALID_STATE", f"Accept state '{st}' is not in states.")

    acceptance = data["acceptance"]
    if acceptance not in ("final_state", "empty_stack"):
        raise ContractError("INVALID_MODEL", f"Invalid acceptance mode '{acceptance}'.")

    if not isinstance(data["transitions"], list):
        raise ContractError("INVALID_SCHEMA", "Field 'transitions' must be an array.")

    transitions: list[PDATransition] = []
    seen_ids: set[str] = set()

    for idx, t in enumerate(data["transitions"]):
        if not isinstance(t, dict):
            raise ContractError("INVALID_SCHEMA", f"Transition at index {idx} must be an object.")
        if not {"id", "from", "input_symbol", "pop", "push", "to"}.issubset(t.keys()):
            raise ContractError("INVALID_SCHEMA", f"Transition at index {idx} is missing required fields.")

        tid, src, inp_sym, pop_sym, push_syms, dst = (
            t["id"], t["from"], t["input_symbol"], t["pop"], t["push"], t["to"]
        )
        if not _is_non_empty_str(tid) or tid in seen_ids:
            raise ContractError("INVALID_TRANSITION", f"Transition id '{tid}' is invalid or duplicated.")
        seen_ids.add(tid)

        if src not in state_set or dst not in state_set:
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' references an unknown state.")
        if inp_sym is not None and (not _is_non_empty_str(inp_sym) or inp_sym not in alpha_set):
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' has invalid input_symbol '{inp_sym}'.")
        if not _is_non_empty_str(pop_sym) or pop_sym not in stack_set:
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' has invalid pop symbol '{pop_sym}'.")
        if not isinstance(push_syms, list) or not all(_is_non_empty_str(s) and s in stack_set for s in push_syms):
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' has invalid push symbols.")

        transitions.append(
            PDATransition(id=tid, src=src, input_symbol=inp_sym, pop=pop_sym, push=list(push_syms), dst=dst)
        )

    return PDA(
        type="PDA",
        states=states,
        alphabet=alphabet,
        stack_alphabet=stack_alphabet,
        start_state=start_state,
        initial_stack_symbol=init_stack,
        accept_states=accept_states,
        acceptance=acceptance,
        transitions=transitions,
    )


def validate_tm(data: Any) -> TM:
    if not isinstance(data, dict):
        raise ContractError("INVALID_SCHEMA", "Field 'machine' must be an object.")
    required = {
        "type", "deterministic", "states", "alphabet", "tape_alphabet",
        "blank_symbol", "start_state", "accept_states", "reject_states", "transitions",
    }
    missing = required - set(data.keys())
    if missing:
        raise ContractError("INVALID_SCHEMA", f"Missing TM fields: {sorted(missing)}.")

    if data["type"] != "TM":
        raise ContractError("INVALID_MODEL_TYPE", f"Expected model type 'TM', got '{data['type']}'.")
    if not isinstance(data["deterministic"], bool):
        raise ContractError("INVALID_SCHEMA", "Field 'deterministic' must be a boolean.")

    states = _validate_unique_str_list(data["states"], "states", "INVALID_STATE")
    state_set = set(states)
    alphabet = _validate_unique_str_list(data["alphabet"], "alphabet", "INVALID_ALPHABET", forbid_reserved=True)
    alpha_set = set(alphabet)
    tape_alphabet = _validate_unique_str_list(
        data["tape_alphabet"], "tape_alphabet", "INVALID_ALPHABET", forbid_reserved=True
    )
    tape_set = set(tape_alphabet)

    if not alpha_set.issubset(tape_set):
        raise ContractError("INVALID_ALPHABET", "Input alphabet must be a subset of tape_alphabet.")

    blank = data["blank_symbol"]
    if not _is_non_empty_str(blank) or blank not in tape_set or blank in alpha_set:
        raise ContractError("INVALID_ALPHABET", "blank_symbol must be in tape_alphabet and not in alphabet.")

    start_state = data["start_state"]
    if not _is_non_empty_str(start_state) or start_state not in state_set:
        raise ContractError("INVALID_STATE", f"Invalid start_state '{start_state}'.")

    accept_states = _validate_unique_str_list(data["accept_states"], "accept_states", "INVALID_STATE")
    reject_states = _validate_unique_str_list(data["reject_states"], "reject_states", "INVALID_STATE")
    for st in accept_states + reject_states:
        if st not in state_set:
            raise ContractError("INVALID_STATE", f"State '{st}' is not in states.")
    if set(accept_states) & set(reject_states):
        raise ContractError("INVALID_STATE", "accept_states and reject_states must be disjoint.")

    if not isinstance(data["transitions"], list):
        raise ContractError("INVALID_SCHEMA", "Field 'transitions' must be an array.")

    transitions: list[TMTransition] = []
    seen_ids: set[str] = set()
    det_pairs: set[tuple[str, str]] = set()

    for idx, t in enumerate(data["transitions"]):
        if not isinstance(t, dict):
            raise ContractError("INVALID_SCHEMA", f"Transition at index {idx} must be an object.")
        if not {"id", "from", "read", "write", "move", "to"}.issubset(t.keys()):
            raise ContractError("INVALID_SCHEMA", f"Transition at index {idx} is missing required fields.")

        tid, src, read_sym, write_sym, move, dst = (
            t["id"], t["from"], t["read"], t["write"], t["move"], t["to"]
        )
        if not _is_non_empty_str(tid) or tid in seen_ids:
            raise ContractError("INVALID_TRANSITION", f"Transition id '{tid}' is invalid or duplicated.")
        seen_ids.add(tid)

        if src not in state_set or dst not in state_set:
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' references an unknown state.")
        if read_sym not in tape_set or write_sym not in tape_set:
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' has symbol outside tape_alphabet.")
        if move not in ("L", "R", "S"):
            raise ContractError("INVALID_TRANSITION", f"Transition '{tid}' has invalid move '{move}'.")

        if data["deterministic"]:
            pair = (src, read_sym)
            if pair in det_pairs:
                raise ContractError("INVALID_TRANSITION", f"Deterministic TM has multiple transitions for {pair}.")
            det_pairs.add(pair)

        transitions.append(TMTransition(id=tid, src=src, read=read_sym, write=write_sym, move=move, dst=dst))

    return TM(
        type="TM",
        deterministic=data["deterministic"],
        states=states,
        alphabet=alphabet,
        tape_alphabet=tape_alphabet,
        blank_symbol=blank,
        start_state=start_state,
        accept_states=accept_states,
        reject_states=reject_states,
        transitions=transitions,
    )


def validate_operation_input(operation: str, inp: dict[str, Any]) -> dict[str, Any]:
    def _require_fields(*fields: str) -> None:
        missing = [f for f in fields if f not in inp]
        if missing:
            raise ContractError("INVALID_SCHEMA", f"Missing required input fields: {missing}.")

    if operation == "regex.to_enfa":
        _require_fields("regex", "alphabet")
        if not isinstance(inp["regex"], str):
            raise ContractError("INVALID_SCHEMA", "Field 'regex' must be a string.")
        alphabet = _validate_unique_str_list(inp["alphabet"], "alphabet", "INVALID_ALPHABET", forbid_reserved=True)
        return {"regex": inp["regex"], "alphabet": alphabet}

    if operation == "regex.membership":
        _require_fields("regex", "alphabet", "word")
        if not isinstance(inp["regex"], str):
            raise ContractError("INVALID_SCHEMA", "Field 'regex' must be a string.")
        alphabet = _validate_unique_str_list(inp["alphabet"], "alphabet", "INVALID_ALPHABET", forbid_reserved=True)
        tokens, is_str = validate_word(inp["word"], set(alphabet))
        return {"regex": inp["regex"], "alphabet": alphabet, "word": tokens, "word_is_str": is_str}

    if operation == "fa.remove_epsilon":
        _require_fields("machine")
        return {"machine": validate_fa(inp["machine"], {"ENFA"})}

    if operation == "fa.determinize":
        _require_fields("machine")
        return {"machine": validate_fa(inp["machine"], {"NFA", "ENFA"})}

    if operation in ("fa.minimize", "fa.to_regex"):
        _require_fields("machine")
        return {"machine": validate_fa(inp["machine"], {"DFA"})}

    if operation == "fa.to_regular_grammar":
        _require_fields("machine")
        return {"machine": validate_fa(inp["machine"], {"DFA", "NFA", "ENFA"})}

    if operation == "fa.simulate":
        _require_fields("machine", "word")
        machine = validate_fa(inp["machine"], {"DFA", "NFA", "ENFA"})
        tokens, is_str = validate_word(inp["word"], set(machine.alphabet))
        return {"machine": machine, "word": tokens, "word_is_str": is_str}

    if operation == "fa.language_operation":
        _require_fields("kind", "machines", "alphabet")
        kind = inp["kind"]
        if kind not in UNARY_LANG_OPS and kind not in BINARY_LANG_OPS:
            raise ContractError("INVALID_SCHEMA", f"Invalid language operation kind '{kind}'.")
        if not isinstance(inp["machines"], list):
            raise ContractError("INVALID_SCHEMA", "Field 'machines' must be an array.")
        expected_len = 1 if kind in UNARY_LANG_OPS else 2
        if len(inp["machines"]) != expected_len:
            raise ContractError("INVALID_SCHEMA", f"Operation '{kind}' requires {expected_len} machine(s).")
        alphabet = _validate_unique_str_list(inp["alphabet"], "alphabet", "INVALID_ALPHABET", forbid_reserved=True)
        alpha_set = set(alphabet)
        machines = [validate_fa(m, {"DFA", "NFA", "ENFA"}) for m in inp["machines"]]
        for m in machines:
            if not set(m.alphabet).issubset(alpha_set):
                raise ContractError("INVALID_ALPHABET", "Common alphabet must include all machine alphabets.")
        return {"kind": kind, "machines": machines, "alphabet": alphabet}

    if operation == "regular_grammar.to_fa":
        _require_fields("grammar", "orientation")
        orientation = inp["orientation"]
        if orientation not in ("left", "right"):
            raise ContractError("INVALID_SCHEMA", "Field 'orientation' must be 'left' or 'right'.")
        grammar = validate_cfg(inp["grammar"])
        return {"grammar": grammar, "orientation": orientation}

    if operation in ("cfg.simplify", "cfg.to_cnf", "cfg.to_gnf", "cfg.to_pda"):
        _require_fields("grammar")
        return {"grammar": validate_cfg(inp["grammar"])}

    if operation == "cfg.derive":
        _require_fields("grammar", "word", "mode")
        if inp["mode"] not in ("leftmost", "rightmost"):
            raise ContractError("INVALID_SCHEMA", "Field 'mode' must be 'leftmost' or 'rightmost'.")
        grammar = validate_cfg(inp["grammar"])
        tokens, is_str = validate_word(inp["word"], set(grammar.terminals))
        return {"grammar": grammar, "word": tokens, "word_is_str": is_str, "mode": inp["mode"]}

    if operation == "cfg.generate":
        _require_fields("grammar", "limits")
        grammar = validate_cfg(inp["grammar"])
        limits = inp["limits"]
        if not isinstance(limits, dict):
            raise ContractError("INVALID_SCHEMA", "Field 'limits' must be an object.")
        for key in ("max_length", "max_depth", "max_steps"):
            if key not in limits:
                raise ContractError("INVALID_SCHEMA", f"Missing limit field '{key}'.")
            if not _is_int(limits[key]) or limits[key] < 0:
                raise ContractError("INVALID_OPTIONS", f"Limit '{key}' must be a non-negative integer.")
        return {
            "grammar": grammar,
            "limits": {
                "max_length": limits["max_length"],
                "max_depth": limits["max_depth"],
                "max_steps": limits["max_steps"],
            },
        }

    if operation == "pda.to_cfg":
        _require_fields("machine")
        return {"machine": validate_pda(inp["machine"])}

    if operation == "pda.convert_acceptance":
        _require_fields("machine", "acceptance")
        if inp["acceptance"] not in ("final_state", "empty_stack"):
            raise ContractError("INVALID_SCHEMA", "Field 'acceptance' must be 'final_state' or 'empty_stack'.")
        return {"machine": validate_pda(inp["machine"]), "acceptance": inp["acceptance"]}

    if operation in ("pda.membership", "pda.simulate"):
        _require_fields("machine", "word")
        machine = validate_pda(inp["machine"])
        tokens, is_str = validate_word(inp["word"], set(machine.alphabet))
        return {"machine": machine, "word": tokens, "word_is_str": is_str}

    if operation == "tm.simulate":
        _require_fields("machine", "word")
        machine = validate_tm(inp["machine"])
        tokens, is_str = validate_word(inp["word"], set(machine.alphabet))
        return {"machine": machine, "word": tokens, "word_is_str": is_str}

    raise ContractError("UNKNOWN_OPERATION", f"Unknown operation '{operation}'.")
