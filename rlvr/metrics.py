"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _nonempty_str(x) -> bool:
    return isinstance(x, str) and bool(x)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool)")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError(f"cần 1 <= k <= n và 0 <= c <= n, nhận n={n}, c={c}, k={k}")
    if n - c < k:
        # Không đủ mẫu sai để rút k mẫu toàn sai -> chắc chắn có ít nhất một mẫu đúng.
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    # 1. Kiểm tra đầu vào.
    for name, data in (("a", a), ("b", b), ("families", families)):
        if not isinstance(data, dict):
            raise ValueError(f"{name} phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("a, b, families phải có cùng tập ID và ít nhất một ID")
    if not all(_nonempty_str(task_id) for task_id in ids):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_number(a[i]) and _is_number(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương")
    if not _is_int(seed):
        raise ValueError("seed phải là int")

    # 2. delta theo cặp, gom theo họ; họ và ID đều sắp tăng để kết quả không phụ thuộc thứ tự dict.
    delta = {i: a[i] - b[i] for i in ids}
    groups: dict[str, list[float]] = {}
    for task_id in sorted(ids):
        groups.setdefault(families[task_id], []).append(delta[task_id])
    strata = [groups[family] for family in sorted(groups)]
    total = len(ids)

    # 3–4. Mỗi vòng: trong từng họ có m ID, rút m lần có hoàn lại; trung bình mọi delta đã rút.
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for values in strata:
            m = len(values)
            for _ in range(m):
                acc += values[rng.randrange(m)]
        means.append(acc / total)

    # 5. Phân vị nearest-rank, không nội suy.
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]

    # 6. Điểm ước lượng dùng toàn bộ cặp gốc.
    point = sum(delta.values()) / total
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    k_list = tuple(k_list)
    if not k_list or not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương không trùng")
    if not rows:
        return {}

    # 1. Kiểm tra schema từng dòng và gom theo (checkpoint, id).
    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        for key in ("checkpoint", "family", "id"):
            if not _nonempty_str(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm")
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)

    for (checkpoint, task_id), group in pairs.items():
        if len({row["family"] for row in group}) != 1:
            raise ValueError(f"{checkpoint}/{task_id} có nhiều họ")
        indices = [row["sample_idx"] for row in group]
        if len(set(indices)) != len(indices):
            raise ValueError(f"{checkpoint}/{task_id} trùng sample_idx")
        greedy = sum(row["greedy"] for row in group)
        sampled = len(group) - greedy
        if greedy != 1 or sampled < 1:
            raise ValueError(f"{checkpoint}/{task_id} cần đúng một greedy và ít nhất một mẫu thường")
        if max(k_list) > sampled:
            raise ValueError(f"{checkpoint}/{task_id} có {sampled} mẫu thường, nhỏ hơn k")

    def stats(keys: list[tuple[str, str]]) -> dict:
        group_rows = [row for key in keys for row in pairs[key]]
        greedy_rows = [row for row in group_rows if row["greedy"]]
        out = {}
        for k in k_list:
            values = []
            for key in keys:
                sampled = [row for row in pairs[key] if not row["greedy"]]
                values.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
            out[f"pass_at_{k}"] = sum(values) / len(values)
        out["greedy_accuracy"] = sum(row["correct"] for row in greedy_rows) / len(greedy_rows)
        count = len(group_rows)
        out["format_rate"] = sum(row["formatted"] for row in group_rows) / count
        out["truncation_rate"] = sum(row["truncated"] for row in group_rows) / count
        out["mean_length"] = sum(row["length"] for row in group_rows) / count
        return out

    # 2. Tổng hợp theo checkpoint (sắp theo tên), rồi theo họ (sắp theo tên).
    result = {}
    for checkpoint in sorted({c for c, _ in pairs}):
        keys = sorted(key for key in pairs if key[0] == checkpoint)
        by_family: dict[str, list] = {}
        for key in keys:
            by_family.setdefault(pairs[key][0]["family"], []).append(key)
        summary = stats(keys)
        summary["by_family"] = {family: stats(by_family[family]) for family in sorted(by_family)}
        result[checkpoint] = summary
    return result
