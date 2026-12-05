import pytest

from routing_project.generalization_grading import extract_arc_option, extract_numeric_conclusion


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Earlier none of the options are correct.\n\nThe best possible answer is:\n\nOption 2", "2"),
        ("The answer is 1.\n\nThe selected answer is:\n\nOption 3", "3"),
        ("The answer is not:\n\nOption 2", None),
        ("If the answer is:\n\nOption 2", None),
        ("Consider the options:\n\nOption 1\n\nOption 2", None),
        ("The answer is:\n\nOption 9", None),
        ("The answer is:\n\nOption 2 or 3", None),
        ("The answer is 3.\n\nThe answer is 4.", None),
    ],
)
def test_terminal_arc_selection(text, expected):
    assert extract_arc_option(text, ["oil", "solar", "water", "wind"])[0] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Calculations: 120 - 38.\n\nTherefore, Joe is 82 inches tall.", "82"),
        ("Thus, the total is 1,250 dollars.", "1250"),
        ("Hence, the value is -1/2.", "-1/2"),
        ("The final answer is 82 dollars.", "82"),
        ("Therefore, the answer is not 82.", None),
        ("Therefore, the answer is 82 or 38.", None),
        ("Therefore, Joe is 82 and Sara is 38.", None),
        ("If it is 82, we can proceed.", None),
        ("We calculated an intermediate height of 82 inches.", None),
        ("Therefore, the answer is 7 + 3.", None),
        ("Therefore, it is 2:00.", None),
        ("Therefore, it is 1/0.", None),
        (r"\boxed{2 or 3}" + "\n\nTherefore, it is 3.", None),
    ],
)
def test_explicit_numeric_conclusion(text, expected):
    assert extract_numeric_conclusion(text) == expected
