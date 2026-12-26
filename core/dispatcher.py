
from typing import Any, Callable

from core.cfg.handlers import (
    handle_cfg_derive,
    handle_cfg_generate,
    handle_cfg_simplify,
    handle_cfg_to_cnf,
    handle_cfg_to_gnf,
)
from core.errors import ContractError, make_error, make_success
from core.pda.conversions import (
    handle_pda_convert_acceptance,
    handle_pda_to_cfg,
)
from core.pda.simulator import (
    handle_pda_membership,
    handle_pda_simulate,
)
from core.regular.language_ops import handle_fa_language_operation
from core.regular.regex_engine import (
    handle_regex_membership,
    handle_regex_to_enfa,
)
from core.regular.regular_grammar import (
    handle_fa_to_regular_grammar,
    handle_regular_grammar_to_fa,
)
from core.regular.simulator import handle_fa_simulate
from core.regular.transforms import (
    handle_fa_determinize,
    handle_fa_minimize,
    handle_fa_remove_epsilon,
    handle_fa_to_regex,
)
from core.tm.simulator import handle_tm_simulate
from core.validator import (
    parse_json_strict,
    validate_envelope,
    validate_operation_input,
    validate_options,
)


Handler = Callable[
    [dict[str, Any], dict[str, Any]],
    tuple[dict[str, Any], list[dict[str, Any]]],
]


# Each module registers its handlers here.
HANDLERS: dict[str, Handler] = {
    # Finite Automata
    "fa.simulate": handle_fa_simulate,
    "fa.remove_epsilon": handle_fa_remove_epsilon,
    "fa.determinize": handle_fa_determinize,
    "fa.minimize": handle_fa_minimize,
    "fa.to_regex": handle_fa_to_regex,
    "fa.language_operation": handle_fa_language_operation,
    "fa.to_regular_grammar": handle_fa_to_regular_grammar,

    # Regular Expressions
    "regex.to_enfa": handle_regex_to_enfa,
    "regex.membership": handle_regex_membership,

    # Regular Grammar
    "regular_grammar.to_fa": handle_regular_grammar_to_fa,

    # Context-Free Grammar
    "cfg.simplify": handle_cfg_simplify,
    "cfg.to_cnf": handle_cfg_to_cnf,
    "cfg.to_gnf": handle_cfg_to_gnf,
    "cfg.derive": handle_cfg_derive,
    "cfg.generate": handle_cfg_generate,

    # Pushdown Automata
    "pda.simulate": handle_pda_simulate,
    "pda.membership": handle_pda_membership,
    "pda.to_cfg": handle_pda_to_cfg,
    "pda.convert_acceptance": handle_pda_convert_acceptance,

    # Turing Machine
    "tm.simulate": handle_tm_simulate,
}


def dispatch_raw_request(raw_input: str) -> dict[str, Any]:
    req_id: str | None = None
    operation: str | None = None

    try:
        payload = parse_json_strict(raw_input)

        # Extract best-effort metadata for error responses before full validation.
        if isinstance(payload.get("request_id"), str) and payload["request_id"]:
            req_id = payload["request_id"]

        if isinstance(payload.get("operation"), str) and payload["operation"]:
            operation = payload["operation"]

        req_id, operation, raw_inp, raw_opts = validate_envelope(payload)

        validated_inp = validate_operation_input(operation, raw_inp)
        validated_opts = validate_options(operation, raw_opts)

        handler = HANDLERS.get(operation)

        if handler is None:
            raise ContractError(
                "INTERNAL_ERROR",
                f"Operation '{operation}' passed validation but is not implemented yet.",
            )

        result, trace = handler(validated_inp, validated_opts)

        return make_success(
            req_id,
            operation,
            result,
            trace,
        )

    except ContractError as err:
        return make_error(
            code=err.code,
            message=err.message,
            request_id=req_id,
            operation=operation,
            details=err.details,
        )

    except Exception as exc:
        return make_error(
            code="INTERNAL_ERROR",
            message=f"Unexpected internal error: {exc}",
            request_id=req_id,
            operation=operation,
        )
