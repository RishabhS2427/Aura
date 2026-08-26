from datetime import datetime

from tools.datetime_tool import (
    current_utc_time,
)


def test_current_utc_time() -> None:
    result = current_utc_time()

    parsed = datetime.fromisoformat(
        result
    )

    assert parsed.tzinfo is not None