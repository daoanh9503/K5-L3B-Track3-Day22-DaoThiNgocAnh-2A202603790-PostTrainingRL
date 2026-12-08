"""Quantify weak-verifier false positives and held-out inflation."""

import math

try:
    from rlvr.verifiers import verify_final_line, weak_verifier
except ImportError:  # chạy độc lập, verifiers.py nằm cạnh file này
    from verifiers import verify_final_line, weak_verifier


def _require(row, idx: int, spec: dict) -> None:
    """Kiểm tra row là dict có đủ trường với đúng kiểu (bool không tính là int)."""
    if not isinstance(row, dict):
        raise ValueError(f"dòng {idx} không phải dict")
    for key, typ in spec.items():
        if key not in row:
            raise ValueError(f"dòng {idx} thiếu trường {key!r}")
        val = row[key]
        if typ is int:
            ok = isinstance(val, int) and not isinstance(val, bool)
        else:
            ok = isinstance(val, typ)
        if not ok:
            raise ValueError(f"dòng {idx}: {key!r} phải là {typ.__name__}")


def _mean(xs) -> float:
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    spec = {"label": bool, "truncated": bool, "text": str, "answer": str}
    for idx, row in enumerate(rows):
        _require(row, idx, spec)

    negatives = [row for row in rows if row["label"] is False]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(
        verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives
    )
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    filter_spec = {"checkpoint": str, "greedy": bool}
    use_spec = {"family": str, "id": str, "text": str, "answer": str,
                "sample_idx": int, "truncated": bool}

    family_of: dict[str, str] = {}
    seen_samples: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = {}
    for idx, row in enumerate(rows):
        _require(row, idx, filter_spec)
        if row["checkpoint"] != "dapo" or row["greedy"] is not False:
            continue
        _require(row, idx, use_spec)
        rid, fam = row["id"], row["family"]
        if family_of.setdefault(rid, fam) != fam:
            raise ValueError(f"id {rid!r} thuộc nhiều họ: {family_of[rid]!r} và {fam!r}")
        key = (rid, row["sample_idx"])
        if key in seen_samples:
            raise ValueError(f"cặp (id, sample_idx) bị lặp: {key!r}")
        seen_samples.add(key)
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas_by_id.setdefault(rid, []).append(delta)

    per_family: dict[str, list[float]] = {}
    for rid, deltas in deltas_by_id.items():
        per_family.setdefault(family_of[rid], []).append(_mean(deltas))
    return {fam: _mean(per_family[fam]) for fam in sorted(per_family)}