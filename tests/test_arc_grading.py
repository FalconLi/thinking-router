import pytest

from routing_project.arc_grading import extract_arc_option, grade_arc_answer

CHOICES = ["oil", "solar", "water", "wind"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\boxed{2}", "2"),
        (r"\boxed{\text{Option 2}}", "2"),
        ("**Answer:** 2", "2"),
        ("The correct answer is option 3.", "3"),
        ("The answer is 3. Options 1 and 2 fail.", "3"),
        ("### Final Answer:\n**Option 2**.", "2"),
        ("The correct option is:\n\n3. water", "3"),
        ("The selected resource is 1. oil.\n\nSome explanation.", "1"),
        ("This is water (option 3).", "3"),
        ("water", "3"),
        ("The answer is 1. Final answer: 2", "2"),
        (r"Earlier choice 1. \boxed{2}", "2"),
        (r"\boxed{9}", None),
        (r"\boxed{2", None),
        ("The answer is not 3.", None),
        ("The answer is 3 or 4.", None),
        ("The answer is 3 and 4.", None),
        ("The answer is 3.5.", None),
        ("The answer is 3 days.", None),
        ("The answer is 3.\n\nThe answer is 4.", None),
        ("Let's analyze each option:\n\n1. oil\n\n2. solar\n\n3. water\n\n4. wind", None),
        ("Option 3 is incorrect.", None),
        ("Do not choose option 3.", None),
        ("If the answer is 3, it would be wrong.", None),
        ("The answer is 3? I am unsure.", None),
        ("The answer is 3, but this is incorrect.", None),
        ("There are 3 measurements and 4 seconds.", None),
        (r"\boxed{2 or 3}", None),
    ],
)
def test_arc_extraction(text, expected):
    assert extract_arc_option(text, CHOICES)[0] == expected


def test_no_gold_based_repair():
    assert grade_arc_answer("The answer is 3.", CHOICES, "2")["parsed_number"] == "3"
    assert not grade_arc_answer("The answer is 3.", CHOICES, "2")["correct"]
    assert grade_arc_answer("The answer is 3.", CHOICES, "3")["correct"]
    assert grade_arc_answer("The answer is 3.", CHOICES, "3", final_available=False)["parsed_number"] is None


def test_choice_order_and_duplicate_text():
    assert extract_arc_option("water", ["water", "oil"])[0] == "1"
    assert extract_arc_option("water", ["water", "water"])[0] is None
