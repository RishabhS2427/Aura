import ast
import operator
from typing import Union


Number = Union[int, float]


_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class CalculatorError(ValueError):
    pass


def calculate(
    expression: str,
) -> Number:
    """
    Safely evaluate a mathematical expression.

    Only numeric literals and supported arithmetic
    operators are allowed.
    """
    if not isinstance(expression, str):
        raise TypeError(
            "expression must be a string."
        )

    expression = expression.strip()

    if not expression:
        raise ValueError(
            "expression cannot be empty."
        )

    try:
        tree = ast.parse(
            expression,
            mode="eval",
        )
    except SyntaxError as exc:
        raise CalculatorError(
            "Invalid mathematical expression."
        ) from exc

    return _evaluate(tree.body)


def _evaluate(
    node: ast.AST,
) -> Number:
    if isinstance(node, ast.Constant):
        if isinstance(
            node.value,
            bool,
        ):
            raise CalculatorError(
                "Boolean values are not allowed."
            )

        if isinstance(
            node.value,
            (int, float),
        ):
            return node.value

        raise CalculatorError(
            "Only numeric constants are allowed."
        )

    if isinstance(node, ast.UnaryOp):
        operation = _ALLOWED_OPERATORS.get(
            type(node.op)
        )

        if operation is None:
            raise CalculatorError(
                "Unsupported unary operator."
            )

        value = _evaluate(node.operand)

        return operation(value)

    if isinstance(node, ast.BinOp):
        operation = _ALLOWED_OPERATORS.get(
            type(node.op)
        )

        if operation is None:
            raise CalculatorError(
                "Unsupported operator."
            )

        left = _evaluate(node.left)
        right = _evaluate(node.right)

        return operation(
            left,
            right,
        )

    raise CalculatorError(
        "Unsupported expression."
    )