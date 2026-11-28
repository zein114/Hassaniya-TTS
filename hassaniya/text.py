"""Conservative Hassaniya orthography and reviewed pronunciation overrides."""

import re
import unicodedata


def normalize(text):
    # NFKC expands legacy Arabic presentation forms. Preserve dialect letters,
    # hamza, vowel marks, and spelling variation in the source transcript.
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        character for character in text
        if character != "ـ" and unicodedata.category(character) != "Cf"
    )
    return " ".join(text.split())


def prompt_key(text):
    return "".join(
        character.casefold() for character in normalize(text)
        if unicodedata.category(character)[0] in "LN"
    )


def pronunciation(text, lexicon):
    """Apply context-reviewed spelling/vowel overrides simultaneously."""
    text = normalize(text)
    overrides = {normalize(key): normalize(value) for key, value in lexicon.items()}
    if any(not key or not value for key, value in overrides.items()):
        raise ValueError("Pronunciation entries require nonempty source and reading")
    if not overrides:
        return text
    keys = sorted(overrides, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(key) for key in keys))

    def is_word(character):
        return unicodedata.category(character)[0] in "LMN"

    pieces = []
    offset = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if (start and is_word(text[start - 1])) or (end < len(text) and is_word(text[end])):
            continue
        pieces.extend((text[offset:start], overrides[match[0]]))
        offset = end
    return "".join(pieces) + text[offset:]


def chunks(text, max_chars=130):
    """Keep every word and cut at punctuation where possible."""
    for paragraph in text.splitlines():
        pending = ""
        for sentence in re.split(r"(?<=[.!?؟؛،:])\s+", normalize(paragraph)):
            for word in sentence.split():
                if pending and len(pending) + len(word) + 1 > max_chars:
                    yield pending
                    pending = ""
                pending = f"{pending} {word}".strip()
            if pending and pending[-1] in ".!?؟؛":
                yield pending
                pending = ""
        if pending:
            yield pending
