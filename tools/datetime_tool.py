from datetime import datetime, timezone


def current_utc_time() -> str:
    """
    Return the current UTC time in ISO-8601 format.
    """
    return datetime.now(
        timezone.utc
    ).isoformat()