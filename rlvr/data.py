"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

_DIGITS = frozenset("0123456789")
_WHITESPACE = frozenset(" \t\n\r\f\v")
_PREC = {"+": 1, "-": 1, "*": 2}
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _norm_literal(digits: str, negative: bool) -> str:
    # Chuẩn hóa qua giá trị nguyên mà không gọi int() (tránh giới hạn số chữ số).
    body = digits.lstrip("0") or "0"
    if negative and body != "0":
        return "-" + body
    return body


def _tokenize(expr: str) -> list[tuple[str, str]]:
    """Trả danh sách token (kind, value); kind thuộc NUM, OP, LP, RP."""
    tokens: list[tuple[str, str]] = []
    expect_operand = True
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _WHITESPACE:
            i += 1
            continue
        if ch in _DIGITS:
            j = i
            while j < n and expr[j] in _DIGITS:
                j += 1
            tokens.append(("NUM", _norm_literal(expr[i:j], False)))
            i = j
            expect_operand = False
            continue
        if ch == "-" and expect_operand:
            # Dấu âm một ngôi chỉ hợp lệ khi đứng liền trước một literal.
            j = i + 1
            if j >= n or expr[j] not in _DIGITS:
                raise ValueError(f"dấu âm một ngôi không hợp lệ tại vị trí {i}")
            k = j
            while k < n and expr[k] in _DIGITS:
                k += 1
            tokens.append(("NUM", _norm_literal(expr[j:k], True)))
            i = k
            expect_operand = False
            continue
        if ch in _PREC:
            if expect_operand:
                raise ValueError(f"thiếu toán hạng trước {ch!r} tại vị trí {i}")
            tokens.append(("OP", ch))
            expect_operand = True
        elif ch == "(":
            if not expect_operand:
                raise ValueError(f"ngoặc mở không hợp lệ tại vị trí {i}")
            tokens.append(("LP", ch))
        elif ch == ")":
            if expect_operand:
                raise ValueError(f"ngoặc đóng không hợp lệ tại vị trí {i}")
            tokens.append(("RP", ch))
        else:
            raise ValueError(f"ký tự không hợp lệ {ch!r} tại vị trí {i}")
        i += 1
    if expect_operand:
        raise ValueError("biểu thức rỗng hoặc kết thúc thiếu toán hạng")
    return tokens


def _reduce(operands: list[str], op: str) -> None:
    right = operands.pop()
    left = operands.pop()
    if op in ("+", "*") and right < left:
        left, right = right, left
    operands.append("(" + left + op + right + ")")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize(expr)

    # Shunting-yard lặp (không đệ quy, an toàn với ngoặc lồng sâu); mỗi lần
    # rút gọn tạo luôn chuỗi chuẩn hóa của nút nhị phân.
    operands: list[str] = []
    ops: list[str] = []
    for kind, value in tokens:
        if kind == "NUM":
            operands.append(value)
        elif kind == "OP":
            while ops and ops[-1] != "(" and _PREC[ops[-1]] >= _PREC[value]:
                _reduce(operands, ops.pop())
            ops.append(value)
        elif kind == "LP":
            ops.append("(")
        else:  # RP
            while ops and ops[-1] != "(":
                _reduce(operands, ops.pop())
            if not ops:
                raise ValueError("ngoặc đóng không khớp")
            ops.pop()
    while ops:
        op = ops.pop()
        if op == "(":
            raise ValueError("ngoặc mở không khớp")
        _reduce(operands, op)
    if len(operands) != 1:
        raise ValueError("biểu thức sai cú pháp")
    return operands[0]


def _is_nonempty_str(x) -> bool:
    return isinstance(x, str) and x != ""


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    from rlvr.prompting import prompt_hash

    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
        isinstance(f, str) for f in heldout_families
    ):
        raise ValueError("heldout_families phải là tập các str")
    heldout = frozenset(heldout_families)

    prepared = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"dòng {idx} không phải dict")
        for key in ("id", "family", "expr", "prompt", "split"):
            if key not in row:
                raise ValueError(f"dòng {idx} thiếu trường {key!r}")
        if not _is_nonempty_str(row["id"]):
            raise ValueError(f"dòng {idx}: id phải là str khác rỗng")
        if not _is_nonempty_str(row["family"]):
            raise ValueError(f"dòng {idx}: family phải là str khác rỗng")
        if not isinstance(row["expr"], str):
            raise ValueError(f"dòng {idx}: expr phải là str")
        prompt = row["prompt"]
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"dòng {idx}: prompt phải là danh sách message (dict)")
        split = row["split"]
        if split not in _SPLITS:
            raise ValueError(f"dòng {idx}: split không hợp lệ {split!r}")
        if row["family"] in heldout:
            target = "heldout"
        elif split in ("train_pool", "dev"):
            target = split
        else:
            raise ValueError(
                f"dòng {idx}: họ {row['family']!r} không thuộc heldout_families "
                "nên split phải là train_pool hoặc dev"
            )
        try:
            canon = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"dòng {idx} không tuần tự hóa được JSON: {exc}") from exc
        fp = expr_fingerprint(row["expr"])  # ValueError nếu sai cú pháp
        ph = prompt_hash(prompt)
        prepared.append(((row["id"], _SPLIT_PRIORITY[target], canon), target, ph, fp, row))

    prepared.sort(key=lambda item: item[0])

    out: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    seen_ids: set[str] = set()
    seen_hashes: set = set()
    seen_fps: set[str] = set()
    for (rid, _, _), target, ph, fp, row in prepared:
        if rid in seen_ids or ph in seen_hashes or fp in seen_fps:
            continue
        seen_ids.add(rid)
        seen_hashes.add(ph)
        seen_fps.add(fp)
        out[target].append(copy.deepcopy(row))
    return out


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số thực")
    p = float(p)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải hữu hạn và nằm trong [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    return float(p ** G + (1.0 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    """Kiểm tra passrates, trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    by_id: dict[str, dict] = {}
    for idx, row in enumerate(passrates):
        if not isinstance(row, dict):
            raise ValueError(f"dòng {idx} không phải dict")
        rid = row.get("id")
        if not _is_nonempty_str(rid):
            raise ValueError(f"dòng {idx}: id phải là str khác rỗng")
        if not _is_nonempty_str(row.get("family")):
            raise ValueError(f"dòng {idx}: family phải là str khác rỗng")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"dòng {idx}: c phải là int trong [0, 8]")
        if "n" in row and not (_is_int(row["n"]) and row["n"] == 8):
            raise ValueError(f"dòng {idx}: trường n, nếu có, phải bằng 8")
        if rid in by_id:
            raise ValueError(f"id trùng: {rid!r}")
        by_id[rid] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("lo, hi phải là int với 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    by_id = _validate_passrates(passrates)

    eligible = sorted(
        (row for row in by_id.values() if lo <= row["c"] <= hi),
        key=lambda r: (abs(r["c"] - 4), r["id"]),
    )
    if len(eligible) < n:
        raise ValueError(f"chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for r in eligible:
        queues.setdefault(r["family"], []).append(r["id"])
    families = sorted(queues)
    positions = {f: 0 for f in families}
    result: list[str] = []
    while len(result) < n:
        for fam in families:
            pos = positions[fam]
            if pos < len(queues[fam]):
                result.append(queues[fam][pos])
                positions[fam] = pos + 1
                if len(result) == n:
                    break
    return result


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("ids phải là list các str")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp")
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"id không có trong passrates: {missing[:5]}")
    if not ids:
        return 0.0
    probs = [zero_std_prob(by_id[i]["c"] / 8, G) for i in ids]
    return math.fsum(probs) / len(probs)