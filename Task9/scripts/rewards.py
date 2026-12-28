
import json
import re
from collections import Counter


REQUIRED_FIELDS = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
]


def _reject_duplicate_keys(pairs):
    """Reject JSON objects containing duplicate keys."""
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def _parse_json(completion: str):
    """Parse a complete JSON object."""

    try:
        data = json.loads(
            completion.strip(),
            object_pairs_hook=_reject_duplicate_keys
        )

        if not isinstance(data, dict):
            return None

        return data

    except (ValueError, TypeError):
        return None


# Reward 1: Valid JSON
def valid_json(completion: str) -> float:

    data = _parse_json(completion)

    if data is not None:
        return 1.0

    return 0.0


# Reward 2: No unnecessary repetition
def no_repetition(completion: str) -> float:

    words = re.findall(
        r"\b\w+\b",
        completion.lower()
    )

    if len(words) < 3:
        return 1.0

    trigrams = [
        tuple(words[i:i + 3])
        for i in range(len(words) - 2)
    ]

    counts = Counter(trigrams)

    total = len(trigrams)

    repeated = sum(
        count - 1
        for count in counts.values()
    )

    repetition_ratio = repeated / total

    return max(0.0, 1.0 - repetition_ratio)


# Reward 3: Required fields present
def fields_correct(completion: str) -> float:

    data = _parse_json(completion)

    if data is None:
        return 0.0

    correct_fields = 0

    for field in REQUIRED_FIELDS:

        value = data.get(field)

        if isinstance(value, str) and value.strip():
            correct_fields += 1

    return correct_fields / len(REQUIRED_FIELDS)
