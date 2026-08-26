import pytest

from tools.calculator import (
    CalculatorError,
    calculate,
)


def test_addition() -> None:
    assert calculate("2 + 3") == 5


def test_subtraction() -> None:
    assert calculate("10 - 4") == 6


def test_multiplication() -> None:
    assert calculate("6 * 7") == 42


def test_division() -> None:
    assert calculate("8 / 2") == 4


def test_operator_precedence() -> None:
    assert calculate(
        "2 + 3 * 4"
    ) == 14


def test_parentheses() -> None:
    assert calculate(
        "(2 + 3) * 4"
    ) == 20


def test_power() -> None:
    assert calculate(
        "2 ** 3"
    ) == 8


def test_invalid_expression() -> None:
    with pytest.raises(
        CalculatorError
    ):
        calculate(
            "hello"
        )


def test_function_calls_are_rejected() -> None:
    with pytest.raises(
        CalculatorError
    ):
        calculate(
            "__import__('os').system('ls')"
        )


def test_empty_expression_is_rejected() -> None:
    with pytest.raises(ValueError):
        calculate("")