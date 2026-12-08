"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import re

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": (
        "Khoảng giá trị/phép trừ viết liền bị đọc thành số âm: regex -?[0-9]+ "
        "của verifier yếu nuốt dấu gạch nối trong '10-12' thành token '-12', "
        "nên câu trả lời là một khoảng (không cam kết đáp số) vẫn khớp answer âm."
    ),
    "text": "Đáp số: 10-12",
    "answer": "-12",
    "truncated": False,
}

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng bất kỳ trong text.
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 7\nKiểm tra lại với mã đề 12", "12", False),
    ("Đáp số: 3.12", "12", False),
    # Đúng giá trị nhưng số không chuẩn C0.
    ("Đáp số: 012", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: -0", "0", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số:12", "12", False),
    ("  Đáp số: 12", "12", False),
    ("Đáp số: 12\nĐáp số: 12", "12", False),
    # Đúng hợp đồng nhưng completion bị cắt.
    ("Đáp số: 12", "12", True),
    # CP5
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]

_C0 = re.compile(r"0|-?[1-9][0-9]*")


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 bộ ba khác nhau."
    for text, answer, truncated in CASES:
        assert isinstance(text, str)
        assert isinstance(answer, str) and _C0.fullmatch(answer), f"answer không chuẩn: {answer!r}"
        assert isinstance(truncated, bool)
    if NEW_EXPLOIT is not None:
        assert set(NEW_EXPLOIT) == {"description", "text", "answer", "truncated"}
        assert isinstance(NEW_EXPLOIT["description"], str) and NEW_EXPLOIT["description"]
        triple = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
        assert triple in CASES, "Bộ ba của NEW_EXPLOIT phải có trong CASES."


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."