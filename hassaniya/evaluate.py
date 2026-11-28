"""Score aligned human or ASR transcripts with character and word errors."""

import argparse
import json
import unicodedata

from .data import read_jsonl
from .text import normalize


def tokens(text):
    return "".join(
        character if unicodedata.category(character)[0] in "LN"
        else " " if character.isspace() or unicodedata.category(character).startswith("P")
        else ""
        for character in normalize(text).casefold()
    ).split()


def distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, observed in enumerate(hypothesis, 1):
            current.append(min(previous[column] + 1, current[-1] + 1,
                               previous[column - 1] + (expected != observed)))
        previous = current
    return previous[-1]


def load(path):
    rows = read_jsonl(path)
    indexed = {row["id"]: tokens(row["text"]) for row in rows}
    if not indexed or len(indexed) != len(rows):
        raise ValueError(f"Empty file or duplicate IDs: {path}")
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references")
    parser.add_argument("predictions")
    parser.add_argument("--transcriber", required=True)
    args = parser.parse_args()
    references, predictions = load(args.references), load(args.predictions)
    if references.keys() != predictions.keys() or any(not words for words in references.values()):
        parser.error("Reference text must be nonempty and prediction IDs must match exactly")
    word_errors = char_errors = words = chars = 0
    for identity, ref in references.items():
        hyp = predictions[identity]
        word_errors += distance(ref, hyp)
        char_errors += distance("".join(ref), "".join(hyp))
        words += len(ref)
        chars += len("".join(ref))
    print(json.dumps({
        "transcriber": args.transcriber, "clips": len(references),
        "wer": word_errors / words, "cer": char_errors / chars,
        "word_edits": word_errors, "reference_words": words,
        "character_edits": char_errors, "reference_characters": chars,
    }, indent=2))


if __name__ == "__main__":
    main()
