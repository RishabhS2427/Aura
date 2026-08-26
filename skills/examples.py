def arithmetic(
    operation: str,
    a: int,
    b: int,
) -> int:
    if operation == "add":
        return a + b

    if operation == "multiply":
        return a * b

    raise ValueError(
        "Unsupported arithmetic operation: {}".format(
            operation
        )
    )