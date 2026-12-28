from Task9.scripts.rewards import (
    valid_json,
    no_repetition,
    fields_correct
)


def extract_completion_text(completion):
    """
    Convert TRL's completion format into a plain string.

    TRL may provide a conversational completion like:
    [{"role": "assistant", "content": "{...}"}]
    """

    if isinstance(completion, str):
        return completion

    if isinstance(completion, list) and len(completion) > 0:
        first_message = completion[0]

        if isinstance(first_message, dict):
            return first_message.get("content", "")

    if isinstance(completion, dict):
        return completion.get("content", "")

    return ""


def reward_valid_json(completions, **kwargs):
    return [
        valid_json(extract_completion_text(completion))
        for completion in completions
    ]


def reward_no_repetition(completions, **kwargs):
    return [
        no_repetition(extract_completion_text(completion))
        for completion in completions
    ]


def reward_fields_correct(completions, **kwargs):
    return [
        fields_correct(extract_completion_text(completion))
        for completion in completions
    ]
