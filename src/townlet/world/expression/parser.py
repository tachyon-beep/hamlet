"""Expression parser using pyparsing."""

import math
from fractions import Fraction
from functools import lru_cache
from threading import Lock
from typing import cast

from pyparsing import (
    Empty,
    Forward,
    Group,
    Keyword,
    Literal,
    Located,
    MatchFirst,
    Optional,
    ParseBaseException,
    ParseException,
    ParseFatalException,
    ParserElement,
    QuotedString,
    Regex,
    Suppress,
    Word,
    infix_notation,
    opAssoc,
    pyparsing_common,
)

from townlet.world.expression import (
    ASTNode,
    BinaryOp,
    Constant,
    FunctionCall,
    IfThenElse,
    OperatorType,
    PathAccess,
    UnaryOp,
    Variable,
)
from townlet.world.expression.ast_nodes import WindowBound
from townlet.world.expression.functions import FUNCTION_SPECS, SHAPE_AGENT_REDUCTION, number_literal
from townlet.world.expression.references import (
    COLLECTION_OPERANDS,
    EXPRESSION_KEYWORDS,
    IDENTIFIER_BODY_CHARS,
    IDENTIFIER_START_CHARS,
    ITEM_PREDICATES,
    ITEM_ROOT,
)

# Enable packrat parsing for performance
ParserElement.enable_packrat()


class BracketIndexError(ValueError):
    """An expression used the removed postfix indexing syntax."""


class ExpressionParser:
    """Parser for HAMLET Expression Language.

    Converts expression strings into AST nodes using pyparsing.

    Examples:
        >>> parser = ExpressionParser()
        >>> parser.parse("0.05")
        Constant(value=0.05)
        >>> parser.parse("a + b")
        BinaryOp(left=Variable("a"), op=ADD, right=Variable("b"))
    """

    @staticmethod
    def _build_grammar() -> ParserElement:
        """Build pyparsing grammar for expression language."""

        # Forward declaration for recursive grammar
        expression_ref = Forward()

        # Every word token is whole-word: a keyword matches only when the next character is not an
        # identifier body character, so ``notable`` is one identifier, never ``not able``, and
        # ``true_count`` is a name, never ``true`` followed by junk.
        def kw(word: str) -> Keyword:
            if word not in EXPRESSION_KEYWORDS:
                raise ValueError(f"'{word}' is not a declared expression keyword")
            return Keyword(word, ident_chars=IDENTIFIER_BODY_CHARS)

        # Literals
        # Boolean literals (must come before identifiers)
        true_literal = kw("true").set_parse_action(lambda: Constant(value=True))
        false_literal = kw("false").set_parse_action(lambda: Constant(value=False))
        bool_literal = true_literal | false_literal

        # Numeric literals
        # CRITICAL FIX: Use strict float matching to prevent "42" from parsing as float
        # fnumber() aggressively matches integers, breaking type checking for array indices
        # This regex requires either a decimal point OR scientific notation: 0.5, -10.3, 1., 1.0e-5, 1e-3
        float_literal = Regex(r"[+-]?(\d+\.\d*([eE][+-]?\d+)?|\d+[eE][+-]?\d+)").set_parse_action(
            lambda tokens: Constant(value=float(tokens[0]))
        )
        int_literal = pyparsing_common.signed_integer().set_parse_action(lambda tokens: Constant(value=int(tokens[0])))
        # Try float first (so "0.5" isn't parsed as "0"), but strict regex prevents "42" matching
        numeric_literal = float_literal | int_literal

        # String literals (double or single quotes)
        string_literal = (QuotedString('"', esc_char="\\") | QuotedString("'", esc_char="\\")).set_parse_action(
            lambda tokens: Constant(value=str(tokens[0]))
        )

        # Combine all constants
        constant = bool_literal | numeric_literal | string_literal

        # Identifiers and keywords: the one grammar `references.py` publishes, so a variable
        # id the DTO admits is a name this lexer reads.
        # A keyword is never a name: without this guard ``if (c) then ...`` parsed as a call to a
        # function named ``if`` and refused at ``then``.
        any_keyword = MatchFirst([kw(word) for word in sorted(EXPRESSION_KEYWORDS)])
        identifier = ~any_keyword + Word(IDENTIFIER_START_CHARS, IDENTIFIER_BODY_CHARS)

        # Function calls (must come before variables to parse correctly)
        lparen = Suppress("(")
        rparen = Suppress(")")
        comma = Suppress(",")

        def exact_bound(source, arg, value: int | float | None) -> Fraction | None:
            # number_literal already proved this consists of one literal, possibly
            # parenthesized or negated. Recover the digits before Python rounds them.
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                return None
            if isinstance(value, int) or value == 0:
                return Fraction(value)
            text = source[arg.locn_start : arg.locn_end]
            magnitude = Fraction("".join(text.split()).replace("(", "").replace(")", "").lstrip("+-"))
            return -magnitude if value < 0 else magnitude

        def make_function_call(source, location, tokens):
            name, *args = tokens
            spec = FUNCTION_SPECS.get(name)
            labels = tuple(arg.value[0] if len(arg.value) == 2 else None for arg in args)
            if spec is not None and spec.shape == SHAPE_AGENT_REDUCTION:
                if labels != (None, "where", "empty"):
                    raise ParseFatalException(
                        source, location, f"Function '{name}' needs a value, a where: filter and an empty: fallback. Write {spec.signature}"
                    )
            elif any(labels):
                raise ParseFatalException(source, location, f"Function '{name}' takes only positional arguments")
            # Labels have a single canonical order. All three operands stay ordinary AST
            # children so dependency discovery, inlining and the artifact codec see each one.
            operands = [arg.value[-1] for arg in args]
            if name in COLLECTION_OPERANDS and operands:
                # These are names in the collection namespace. Lower them before
                # any AST consumer can treat one as a variable dependency.
                path = operands[0]
                if name in ITEM_PREDICATES and (not isinstance(path, Variable) or path.name != ITEM_ROOT):
                    raise ParseFatalException(source, location, f"Function '{name}' needs the unquoted bound item")
                if isinstance(path, Variable):
                    operands[0] = Constant(value=path.name)
                elif isinstance(path, PathAccess) and len(path.segments) == 2:
                    operands[0] = Constant(value=".".join(path.segments))
                else:
                    raise ParseFatalException(source, location, f"Function '{name}' needs an unquoted collection path")
                argument = COLLECTION_OPERANDS[name]
                if len(operands) == 2 and argument is not None:
                    operand = operands[1]
                    if argument == "slot":
                        slot = number_literal(operand)
                        if type(slot) is not int:
                            raise ParseFatalException(source, location, f"Function '{name}' needs an integer literal slot")
                        operands[1] = Constant(value=slot)
                    elif isinstance(operand, Variable) and (argument == "group" or operand.name == ITEM_ROOT):
                        operands[1] = Constant(value=operand.name)
                    else:
                        raise ParseFatalException(
                            source, location, f"Function '{name}' needs an unquoted {argument} as its second argument"
                        )
            if name == "time_in_window" and len(operands) == 3:
                # Only decimal bounds need help. Integers already wrap exactly.
                first, last = number_literal(operands[1]), number_literal(operands[2])
                if isinstance(first, float) or isinstance(last, float):
                    start = exact_bound(source, args[1], first)
                    end = exact_bound(source, args[2], last)
                    if start is not None and end is not None and (end - start).denominator == 1:
                        span = str((end - start).numerator)
                        if isinstance(last, float):
                            operands[2] = WindowBound(value=last, span_ticks=span)
                        elif isinstance(first, float):
                            operands[1] = WindowBound(value=first, span_ticks=span)
            return FunctionCall(function_name=name, arguments=tuple(operands))

        def missing_value(source, location, _tokens):
            # A colon commits to a named argument. Don't backtrack to the outer
            # call's opening parenthesis when its value is missing.
            raise ParseFatalException(source, location, "Expected an expression after ':'")

        named_value = expression_ref | Empty().set_parse_action(missing_value, call_during_try=True)
        argument = Group(Located((identifier + Suppress(":") + named_value) | expression_ref))
        function_call = (identifier + lparen + Optional(argument + (comma + argument)[...]) + rparen).set_parse_action(make_function_call)

        # Path access or variable
        def make_path_access(tokens):
            segments = tuple(str(t) for t in tokens)
            if len(segments) == 1:
                return Variable(name=segments[0])
            return PathAccess(segments=segments)

        path_or_variable = (identifier + (Literal(".").suppress() + identifier)[...]).set_parse_action(make_path_access)

        # If-Then-Else (ternary conditional)
        # if x > 0 then 1 else -1
        if_kw = kw("if")
        then_kw = kw("then")
        else_kw = kw("else")

        def make_if_then_else(tokens):
            # tokens: [condition, true_branch, false_branch]
            return IfThenElse(condition=tokens[0], true_branch=tokens[1], false_branch=tokens[2])

        if_expression = (
            if_kw.suppress() + expression_ref + then_kw.suppress() + expression_ref + else_kw.suppress() + expression_ref
        ).set_parse_action(make_if_then_else)

        def refuse_index() -> None:
            raise BracketIndexError("uses bracket indexing, which is not part of the language: read element i with gather(x, i)")

        # Reject even in infix lookahead, which can abandon a parenthesized operand
        # before running ordinary parse actions.
        bracket = Literal("[").set_parse_action(refuse_index, call_during_try=True)
        primary = (
            constant | function_call | if_expression | path_or_variable | (Suppress("(") + expression_ref + Suppress(")"))
        ) + Optional(bracket)

        # Unary operator helpers
        def make_unaryop(tokens):
            result = tokens[0][-1]
            for i in range(len(tokens[0]) - 2, -1, -1):
                op_str = tokens[0][i]
                op_map = {"-": OperatorType.SUB, "not": OperatorType.NOT}
                op_type = op_map.get(op_str)
                if op_type is None:
                    raise ValueError(f"Unknown unary operator: {op_str}")
                # The int64 minimum fits, but its positive magnitude cannot be
                # materialized as a tensor before applying the unary minus.
                if op_type is OperatorType.SUB and isinstance(result, Constant) and type(result.value) is int and result.value == 1 << 63:
                    result = Constant(value=-(1 << 63))
                else:
                    result = UnaryOp(op=op_type, operand=result)
            return result

        # Binary operator helpers (LEFT-associative)
        def make_binop(tokens):
            """Convert infix tokens to BinaryOp (left-associative)."""
            result = tokens[0][0]
            i = 1
            while i < len(tokens[0]):
                op_str = tokens[0][i]
                right = tokens[0][i + 1]
                op_map = {
                    "+": OperatorType.ADD,
                    "-": OperatorType.SUB,
                    "*": OperatorType.MUL,
                    "/": OperatorType.DIV,
                    "%": OperatorType.MOD,
                    "==": OperatorType.EQ,
                    "!=": OperatorType.NEQ,
                    "<": OperatorType.LT,
                    ">": OperatorType.GT,
                    "<=": OperatorType.LTE,
                    ">=": OperatorType.GTE,
                    "and": OperatorType.AND,
                    "or": OperatorType.OR,
                }
                op_type = op_map.get(op_str)
                if op_type is None:
                    raise ValueError(f"Unknown operator: {op_str}")
                result = BinaryOp(left=result, op=op_type, right=right)
                i += 2
            return result

        # Binary operator helpers (RIGHT-associative)
        def make_right_binop(tokens):
            """Convert infix tokens to BinaryOp (right-associative).

            For a ** b ** c, parse as a ** (b ** c), not (a ** b) ** c.
            """
            items = tokens[0]
            # Build from right to left
            result = items[-1]  # Rightmost operand
            for i in range(len(items) - 2, -1, -2):
                op_str = items[i]
                left = items[i - 1]

                if op_str == "**":
                    op_type = OperatorType.POW
                else:
                    raise ValueError(f"Unknown right-assoc operator: {op_str}")

                result = BinaryOp(left=left, op=op_type, right=result)
            return result

        # Build expression with operator precedence
        expression_with_ops: ParserElement = infix_notation(
            primary,
            [
                (Literal("-") | kw("not"), 1, opAssoc.RIGHT, make_unaryop),
                (Literal("**"), 2, opAssoc.RIGHT, make_right_binop),
                (Literal("*") | Literal("/") | Literal("%"), 2, opAssoc.LEFT, make_binop),
                (Literal("+") | Literal("-"), 2, opAssoc.LEFT, make_binop),
                (
                    Literal("==") | Literal("!=") | Literal("<=") | Literal(">=") | Literal("<") | Literal(">"),
                    2,
                    opAssoc.LEFT,
                    make_binop,
                ),
                (kw("and"), 2, opAssoc.LEFT, make_binop),
                (kw("or"), 2, opAssoc.LEFT, make_binop),
            ],
        )

        # Bind forward reference
        expression_ref <<= expression_with_ops
        return expression_with_ops

    def parse(self, text: str) -> ASTNode:
        """Parse expression string into AST.

        Args:
            text: Expression string to parse

        Returns:
            AST node representing the expression

        Raises:
            ParseException: If text is not a valid expression
        """
        # Pyparsing shares its packrat cache across parses. Serialize the
        # lookup as well as cache misses so concurrent callers intern one tree.
        with _PARSE_LOCK:
            try:
                return _parse_text(text)
            except ParseFatalException as exc:
                # Preserve the call's own signature diagnostic, including for nested calls.
                raise _syntax_error(text, exc.loc, exc.msg) from None
            except ParseBaseException as exc:
                raise _syntax_error(text, exc.loc, "Syntax error") from None


def _syntax_error(text: str, loc: int, message: str) -> ParseException:
    """Report where parsing stopped, in place of pyparsing's dump of the expected grammar.

    ParseException's own text adds what it found there ("found '*'" or "found end of text") and the position.
    """
    while loc < len(text) and text[loc].isspace():
        loc += 1
    return ParseException(text, loc, message)


_GRAMMAR = ExpressionParser._build_grammar()
_PARSE_LOCK = Lock()


@lru_cache(maxsize=4096)
def _parse_text(text: str) -> ASTNode:
    result = _GRAMMAR.parse_string(text, parse_all=True)
    return cast(ASTNode, result[0])
