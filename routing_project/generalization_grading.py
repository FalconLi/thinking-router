"""Versioned extraction for original-prompt generalization experiments."""

import re

from .arc_grading import clean
from .arc_grading import extract_arc_option as extract_arc_option_v1
from .grading import grade_response, normalize_number

GRADER_VERSION = "original-prompt-extraction-v2"


def extract_arc_option(final_text, choices):
    """Prefer a clearly declared terminal selection over abandoned discussion."""
    text = clean(final_text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) >= 2:
        selected = re.fullmatch(r"(?:option|choice)\s+([1-9]\d*)[.]?", paragraphs[-1], re.I)
        declaration = paragraphs[-2]
        if (
            selected
            and re.search(r"\b(?:answer|choice|option)\b", declaration, re.I)
            and re.search(r":\s*$", declaration)
            and re.search(r"\b(?:if|whether|not|none|no|incorrect|wrong)\b", declaration, re.I)
        ):
            return None, "negated_or_conditional"
        affirmative = (
            re.search(r"\b(?:answer|choice|option)\b", declaration, re.I)
            and re.search(r"\bis\s*:\s*$", declaration, re.I)
            and not re.search(r"\b(?:if|whether|not|none|no|incorrect|wrong)\b", declaration, re.I)
        )
        if selected and affirmative:
            number = int(selected[1])
            if 1 <= number <= len(choices):
                return str(number), "terminal_declared_option"
            return None, "invalid_option"
    return extract_arc_option_v1(final_text, choices)


def extract_numeric_conclusion(final_text):
    """Recover one numerical value from an explicit concluding paragraph only."""
    text = clean(final_text)
    # An invalid or ambiguous boxed answer is not repaired from nearby calculations.
    if r"\boxed" in text:
        return None
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return None
    conclusion = paragraphs[-1]
    if len(conclusion) > 300 or not re.match(
        r"^(?:therefore\b|thus\b|hence\b|so\b|in conclusion\b|"
        r"(?:the\s+)?(?:final\s+)?answer\s*(?:is\b|:))",
        conclusion,
        re.I,
    ):
        return None
    if re.search(
        r"\b(?:not|no|never|if|whether|or|either|between|maybe|perhaps|could|would|cannot)\b"
        r"|n['’]t\b|[=<>*]",
        conclusion,
        re.I,
    ):
        return None
    matches = list(
        re.finditer(
            r"(?<![\w.])[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
            r"(?:/[+-]?\d+)?(?!\w|\.\d)",
            conclusion,
        )
    )
    if len(matches) != 1:
        return None
    rest = conclusion[: matches[0].start()] + conclusion[matches[0].end() :]
    if re.search(r"[+\-/]", rest):
        return None
    value = normalize_number(matches[0][0])
    return str(value) if value is not None else None


def grade_generalization_response(
    token_ids,
    tokenizer,
    gold,
    stop_ids,
    max_new_tokens,
    dataset,
    choices=None,
    prompt_in_thinking=False,
):
    """Share segmentation/token accounting; extract without access to the gold label."""
    result = grade_response(token_ids, tokenizer, gold, stop_ids, max_new_tokens, prompt_in_thinking)
    rule = "existing_numeric_rule"
    if result["parse_status"] == "no_final_segment":
        rule = "no_final_segment"
    elif dataset == "arc":
        if not choices:
            raise ValueError("ARC requires choices in displayed order")
        value, rule = extract_arc_option(result["final_answer_segment"], choices)
        result.update(parsed_number=value, parse_status="parsed" if value is not None else rule)
    elif result["parsed_number"] is None:
        value = extract_numeric_conclusion(result["final_answer_segment"])
        rule = "explicit_numeric_conclusion" if value is not None else "unparsed"
        result.update(parsed_number=value, parse_status="parsed" if value is not None else rule)
    result["correct"] = result["parsed_number"] is not None and normalize_number(
        result["parsed_number"]
    ) == normalize_number(str(gold))
    result.update(extraction_rule=rule, grader_version=GRADER_VERSION)
    return result
