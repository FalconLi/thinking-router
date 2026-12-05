"""Deterministic ARC option extraction from the final answer segment."""

import re

from .grading import braced, normalize_number

ARC_GRADER_VERSION = "arc-options-v1"


def clean(text):
    """Remove presentation markup while preserving words, numbers and negation."""
    text = text.replace("**", "").replace(chr(96), "").replace("✅", "")
    text = re.sub(r"(?m)^[ \t]*[#>]+[ \t]*", "", text)
    return text.strip()


def normalized(text):
    return re.sub(r"\s+", " ", clean(text)).strip(" .\"'").casefold()


def option_value(text, choices):
    text = clean(text)
    text = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"^(?:option|choice)\s*", "", text, flags=re.I)
    number = normalize_number(text)
    if number is not None and number.denominator == 1 and 1 <= number <= len(choices):
        return str(number)
    matches = [str(i) for i, value in enumerate(choices, 1) if normalized(text) == normalized(value)]
    return matches[0] if len(matches) == 1 else None


def extract_arc_option(final_text, choices):
    """Extract a displayed 1-based option. Gold labels are deliberately absent."""
    if not choices:
        raise ValueError("ARC requires choices in displayed order")
    text = clean(final_text)
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    if boxes:
        try:
            content, _ = braced(text, boxes[-1].end() - 1)
        except ValueError:
            return None, "invalid_box"
        value = option_value(content, choices)
        return value, "boxed" if value else "invalid_box"

    # A declared final-answer section takes precedence over earlier discussion.
    finals = list(re.finditer(r"\bfinal\s+answer\s*:", text, re.I))
    if finals:
        text = text[finals[-1].end() :].strip()

    # Match affirmative selections, never a free-standing number in an explanation.
    selector = (
        r"\b(?:the\s+)?(?:answer|(?:correct|best)\s+(?:answer|option(?:\s+number)?|choice|statement)|option\s+number)"
        r"\s*(?:is\s*:?\s*|:\s*)(?:option\s*)?"
    )
    matches = list(re.finditer(selector + r"([1-9]\d*)\b", text, re.I))
    matches += list(
        re.finditer(r"\b(?:is|would be|is described by|corresponds to)\s+option\s+([1-9]\d*)\b", text, re.I)
    )
    candidates = set()
    for match in matches:
        tail = text[match.end() :]
        lead = re.split(r"[.!?\n]", text[: match.start()])[-1]
        if re.search(r"\b(?:if|suppose|assuming|whether)\b", lead, re.I):
            return None, "conditional"
        if re.match(r"\.\d|\s*\?|\s*,?\s*but\b", tail, re.I):
            return None, "ambiguous_or_nonoption"
        # A number followed by a unit or an alternative is not one option selection.
        if re.match(r"\s*(?:or|and|/|days?\b|hours?\b|years?\b)", tail, re.I):
            return None, "ambiguous_or_nonoption"
        candidates.add(match.group(1))

    # An isolated numbered choice is accepted only at the response boundaries,
    # or immediately after an affirmative declaration ending in "is:".
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for i, paragraph in enumerate(paragraphs):
        selection = re.fullmatch(r"(?:option\s*)?([1-9]\d*)[.):]?\s*(.*)", paragraph, re.I)
        previous = paragraphs[i - 1] if i else ""
        eligible = (
            i in {0, len(paragraphs) - 1} and not re.match(r"^(?:option\s*)?\d", previous, re.I)
        ) or bool(re.search(r"\bis\s*:\s*$", previous, re.I))
        if selection and eligible:
            value, body = selection.groups()
            if not body or (
                value.isdigit()
                and 1 <= int(value) <= len(choices)
                and normalized(body) == normalized(choices[int(value) - 1])
            ):
                candidates.add(value)

    # Accept "is 1. oil" only if the remainder of that sentence is the exact choice.
    for i, choice in enumerate(choices, 1):
        literal = re.escape(normalized(choice))
        folded = re.sub(r"\s+", " ", text).casefold()
        if re.search(r"\bis\s+" + str(i) + r"\.\s*" + literal + r"(?:[.!?]|$)", folded):
            candidates.add(str(i))
        if re.search(r"\bis\s+(?:a\s+|the\s+)?" + literal + r"\s*\(option\s+" + str(i) + r"\)", folded):
            candidates.add(str(i))

    if candidates and re.search(r"none of the (?:options|choices) (?:are|is) correct", text, re.I):
        return None, "ambiguous"
    if len(candidates) > 1:
        return None, "ambiguous"
    if candidates:
        value = candidates.pop()
        if 1 <= int(value) <= len(choices):
            return value, "explicit_option"
        return None, "invalid_option"
    value = option_value(text, choices)
    return value, "exact_answer" if value else "unparsed"


def grade_arc_answer(final_text, choices, gold_option, final_available=True):
    if not 1 <= int(gold_option) <= len(choices):
        raise ValueError("Gold option is outside the displayed choices")
    value, rule = extract_arc_option(final_text, choices) if final_available else (None, "no_final_segment")
    return {
        "parsed_number": value,
        "correct": value is not None and value == str(gold_option),
        "parse_status": "parsed" if value is not None else rule,
        "extraction_rule": rule,
        "grader_version": ARC_GRADER_VERSION,
    }
