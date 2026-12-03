"""Resolve the instruction (prompt) each episode trains with, as selected by `data.prompt_source`.

- `task` (default): the task's `prompt` for every episode.
- `field`: the episode's string at `data.prompt_key` (dotted path, default `prompt`).
- `xr1`: the episode's own `instruction`, in either layout:
  - `{"general": {"instruction": ["<text>"]}}`, as the bag converter writes it, or
  - `{"general": [{"conversations": [{"from": "human", "value": "...<TASK_DELIMITER><text>"}, ...]}]}`,
    XR1's conversation layout (`data.xr1_native` writes it).
  Either layout must hold exactly one whole-episode instruction. The value `xr1` is named
  after XR1's layout; manifests and exports record it, so the name is stable.

Instructions are used verbatim apart from stripping surrounding whitespace; words are never
deduplicated and labels are never inferred.
"""
from __future__ import annotations

# Accepted `instruction` layouts, quoted in error messages.
LAYOUTS = ('{"general": {"instruction": ["<text>"]}} or XR1\'s '
           '{"general": [{"conversations": [{"from": "human", "value": ...}]}]}')


# Text that precedes the task instruction in XR1's human conversation turn.
TASK_DELIMITER = "Generate robot actions for the task:\n"


def episode_instruction(episode):
    """Return the single whole-episode instruction stored in `episode["instruction"]`.

    Both layouts described in the module docstring are accepted.

    Raises:
        ValueError: If the layout is not recognized, or does not hold exactly one
            whole-episode instruction.
    """
    general = episode.get("instruction", {}).get("general") if isinstance(episode.get("instruction"), dict) else None
    if isinstance(general, dict):  # converter layout
        texts = general.get("instruction")
        texts = [texts] if isinstance(texts, str) else texts
        if not isinstance(texts, list) or len(texts) != 1:
            raise ValueError(f"Expected one whole-episode instruction in instruction.general.instruction ({LAYOUTS})")
        return texts[0]
    if isinstance(general, list):  # XR1 conversation layout
        if len(general) != 1:
            raise ValueError("Expected one whole-episode XR1 instruction")
        turns = [t["value"] for t in general[0]["conversations"] if t["from"] == "human"]
        delimiter = TASK_DELIMITER
        if len(turns) != 1 or turns[0].count(delimiter) != 1:
            raise ValueError(f"Ambiguous XR1 instruction (one human turn containing {delimiter!r} expected); "
                             "use data.prompt_source: field with data.prompt_key instead")
        return turns[0].split(delimiter, 1)[1]
    raise ValueError(f"data.prompt_source: xr1 reads the episode's instruction as {LAYOUTS}")


def episode_prompt(episode, data, fallback):
    """Return the stripped instruction of `episode` under `data.prompt_source`.

    Args:
        episode: Parsed episode JSON.
        data: The task's `data` config section.
        fallback: The task's `prompt`, used when `data.prompt_source` is `task`.

    Raises:
        ValueError: If the source is unknown or the instruction is missing or empty.
    """
    source = data.get("prompt_source", "task")
    if source == "task":
        value = fallback
    elif source == "field":
        value = episode
        path = data.get("prompt_key", "prompt")
        for key in path.split("."):
            value = value[key]
    elif source == "xr1":
        value = episode_instruction(episode)
    else:
        raise ValueError(f"data.prompt_source must be task, field or xr1, not {source!r}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Every episode must have a nonempty instruction")
    return value.strip()


def source_group(episode, path, data):
    """Return an identifier of the original episode that a (cleaned) segment came from.

    The identifier is the string at the dotted path `data.source_episode_key` when that key is
    set, otherwise the annotation path itself. Segments of one original episode must share an
    instruction (`manifest.check_selection`).

    Raises:
        ValueError: If the configured key does not hold a non-empty string.
    """
    key = data.get("source_episode_key")
    if not key:
        return str(path)
    value = episode
    for part in key.split("."):
        value = value[part]
    if not isinstance(value, str) or not value:
        raise ValueError(f"data.source_episode_key {key!r} must name a non-empty string identifying the original "
                         f"episode: {path}")
    return value
