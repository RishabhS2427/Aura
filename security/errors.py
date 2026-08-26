class SecurityError(Exception):
    """
    Base security exception.
    """


class PermissionDeniedError(SecurityError):
    """
    Raised when an operation is not permitted.
    """