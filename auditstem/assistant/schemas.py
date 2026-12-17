"""Narrow tool contracts shared by API providers and the local assistant."""

from copy import deepcopy


TOOL_SCHEMAS = {
    "run_analysis": {
        "description": "Create an analysis experiment for an available dataset frame. The backend runs the scientific job and returns its actual identifier/status. Every requested observation must fit the declared budget.",
        "parameters": {
            "type": "object",
            "properties": {
                "dataset_id": {"type": "integer", "minimum": 1},
                "frame_id": {"type": "integer", "minimum": 1},
                "method": {"type": "string", "enum": ["direct", "reconstruction", "adaptive", "full"]},
                "fraction": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647},
            },
            "required": ["dataset_id", "frame_id", "method", "fraction", "seed"],
            "additionalProperties": False,
        },
    },
    "compare_runs": {
        "description": "Retrieve actual comparison results for existing experiment IDs. Pending jobs may not have metrics yet; do not invent their outcomes.",
        "parameters": {
            "type": "object",
            "properties": {"experiment_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1, "maxItems": 10}},
            "required": ["experiment_ids"],
            "additionalProperties": False,
        },
    },
    "inspect_region": {
        "description": "Inspect available observed-pixel evidence for a detection in an experiment. Detection indices are zero-based. Hidden reference data must not be requested during active acquisition.",
        "parameters": {
            "type": "object",
            "properties": {
                "experiment_id": {"type": "integer", "minimum": 1},
                "detection_index": {"type": "integer", "minimum": 0},
            },
            "required": ["experiment_id", "detection_index"],
            "additionalProperties": False,
        },
    },
    "export_report": {
        "description": "Export the report and reproducibility artifacts for an existing experiment. Report claims must be supported by its results.",
        "parameters": {
            "type": "object",
            "properties": {"experiment_id": {"type": "integer", "minimum": 1}},
            "required": ["experiment_id"],
            "additionalProperties": False,
        },
    },
}


def openai_tools():
    return [dict(type="function", name=name, strict=True, **deepcopy(spec)) for name, spec in TOOL_SCHEMAS.items()]


def anthropic_tools():
    return [
        {"name": name, "description": spec["description"], "input_schema": deepcopy(spec["parameters"])}
        for name, spec in TOOL_SCHEMAS.items()
    ]


def validate_arguments(name, arguments):
    """Validate the allowlist before dispatch; the backend still checks access/state."""
    if name not in TOOL_SCHEMAS:
        raise ValueError("Unknown analysis tool")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object")
    schema = TOOL_SCHEMAS[name]["parameters"]
    if set(arguments) != set(schema["required"]):
        raise ValueError("Tool arguments contain missing or unsupported fields")
    for field, value in arguments.items():
        rule = schema["properties"][field]
        kind = rule["type"]
        if kind == "integer":
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif kind == "number":
            import math
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        elif kind == "string":
            valid = isinstance(value, str)
        else:
            valid = isinstance(value, list)
        if not valid:
            raise ValueError(f"Invalid type for {field}")
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"Unsupported {field}")
        if "minimum" in rule and value < rule["minimum"]:
            raise ValueError(f"{field} is below its allowed minimum")
        if "maximum" in rule and value > rule["maximum"]:
            raise ValueError(f"{field} exceeds its allowed maximum")
        if "exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"]:
            raise ValueError(f"{field} must be positive")
        if kind == "array":
            if not rule["minItems"] <= len(value) <= rule["maxItems"]:
                raise ValueError(f"Invalid number of {field}")
            if any(not isinstance(item, int) or isinstance(item, bool) or item < 1 for item in value):
                raise ValueError(f"Invalid identifier in {field}")
    if name == "run_analysis" and arguments["method"] == "full" and arguments["fraction"] != 1:
        raise ValueError("Full-observation analysis requires fraction 1")
    if name == "run_analysis" and arguments["method"] == "adaptive" and not 0.2 < arguments["fraction"] < 1:
        raise ValueError("Adaptive analysis requires a fraction above 0.2 and below 1")
    return arguments
