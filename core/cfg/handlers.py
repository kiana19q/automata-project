
from typing import Any

from core.cfg.algorithms import (
    build_parse_tree,
    generate_strings,
    leftmost_derivation,
    rightmost_derivation,
    to_cnf,
    to_gnf,
)
from core.cfg.grammar import simplify_cfg


class CFGTraceBuilder:
    def __init__(self, initial_input: dict[str, Any]) -> None:
        self._events: list[dict[str, Any]] = []
        self.add("initialize", {"input": initial_input})

    def add(self, action: str, data: dict[str, Any]) -> None:
        self._events.append({
            "step": len(self._events),
            "action": action,
            "data": data,
        })

    def finish(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        self.add("finish", {"result": result})
        return self._events


def handle_cfg_simplify(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grammar = validated_inp["grammar"]
    trace = CFGTraceBuilder({"grammar": grammar.to_dict()})

    simplified = simplify_cfg(grammar)
    result = {"grammar": simplified.to_dict()}

    trace.add("simplify_grammar", {"grammar": result["grammar"]})
    return result, trace.finish(result)


def handle_cfg_to_cnf(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grammar = validated_inp["grammar"]
    trace = CFGTraceBuilder({"grammar": grammar.to_dict()})

    converted = to_cnf(grammar)
    result = {"grammar": converted.to_dict()}

    trace.add("convert_to_cnf", {"grammar": result["grammar"]})
    return result, trace.finish(result)


def handle_cfg_to_gnf(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grammar = validated_inp["grammar"]
    trace = CFGTraceBuilder({"grammar": grammar.to_dict()})

    converted = to_gnf(grammar)
    result = {"grammar": converted.to_dict()}

    trace.add("convert_to_gnf", {"grammar": result["grammar"]})
    return result, trace.finish(result)


def handle_cfg_derive(
    validated_inp: dict[str, Any],
    validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grammar = validated_inp["grammar"]
    word = validated_inp["word"]
    mode = validated_inp["mode"]
    max_steps = validated_opts["max_steps"]

    trace = CFGTraceBuilder({
        "grammar": grammar.to_dict(),
        "word": word,
        "mode": mode,
    })

    if mode == "leftmost":
        derivation = leftmost_derivation(
            grammar,
            word,
            max_steps=max_steps,
        )
    else:
        derivation = rightmost_derivation(
            grammar,
            word,
            max_steps=max_steps,
        )

    result = {
        "accepted": derivation is not None,
        "word": word,
        "mode": mode,
        "derivation": derivation,
    }

    trace.add("derive", {
        "mode": mode,
        "derivation": derivation,
        "accepted": derivation is not None,
    })

    return result, trace.finish(result)


def handle_cfg_generate(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grammar = validated_inp["grammar"]
    limits = validated_inp["limits"]

    trace = CFGTraceBuilder({
        "grammar": grammar.to_dict(),
        "limits": limits,
    })

    strings = generate_strings(
        grammar,
        max_length=limits["max_length"],
        max_depth=limits["max_depth"],
        max_steps=limits["max_steps"],
    )

    result = {
        "strings": strings,
        "count": len(strings),
    }

    trace.add("generate_strings", result)
    return result, trace.finish(result)
