from typing import Set

from tools.calculator import calculate
from tools.datetime_tool import (
    current_utc_time,
)
from tools.filesystem import (
    RestrictedFilesystem,
)
from tools.registry import ToolRegistry
from tools.tool import ToolDefinition


def register_default_tools(
    registry: ToolRegistry,
    filesystem_root: str,
) -> RestrictedFilesystem:
    filesystem = RestrictedFilesystem(
        filesystem_root
    )

    registry.register(
        ToolDefinition(
            name="calculator",
            description=(
                "Safely evaluate a mathematical expression."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                    }
                },
                "required": [
                    "expression"
                ],
            },
            function=calculate,
        )
    )

    registry.register(
        ToolDefinition(
            name="current_utc_time",
            description=(
                "Return the current UTC time."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
            function=current_utc_time,
        )
    )

    registry.register(
        ToolDefinition(
            name="read_file",
            description=(
                "Read a UTF-8 text file inside the "
                "allowed filesystem root."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "relative_path": {
                        "type": "string",
                    }
                },
                "required": [
                    "relative_path"
                ],
            },
            function=filesystem.read_text,
        )
    )

    registry.register(
        ToolDefinition(
            name="write_file",
            description=(
                "Write UTF-8 text to a file inside the "
                "allowed filesystem root."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "relative_path": {
                        "type": "string",
                    },
                    "content": {
                        "type": "string",
                    },
                },
                "required": [
                    "relative_path",
                    "content",
                ],
            },
            function=filesystem.write_text,
        )
    )

    return filesystem