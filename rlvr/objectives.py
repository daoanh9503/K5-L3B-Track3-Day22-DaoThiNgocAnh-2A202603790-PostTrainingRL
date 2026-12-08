"""Scalar exercises for grouped policy objectives."""

import math

_ZERO_STD_THRESHOLD = 1e-8


def _is_real(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_finite_real(x) -> bool:
    return _is_real(x) and math.isfinite(x)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def _sample_std(xs: list[float]) -> float:
    """Std mẫu (chia N - 1); một phần tử cho 0.0."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (n - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_finite_real(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn (không nhận bool)")
    if not _is_int(G) or G <= 0:
        raise ValueError("G phải là int dương")
    if len(rewards) % G != 0:
        raise ValueError("độ dài rewards phải là bội của G")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là 'group', 'batch' hoặc 'none'")
    if not _is_finite_real(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm")
    if not rewards:
        return [], 0.0

    batch_std = _sample_std(rewards) if scale == "batch" else 0.0
    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(rewards) // G
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean_g = _mean(group)
        if scale == "batch":
            std = batch_std
            denom = batch_std + eps
        else:
            std = _sample_std(group)
            denom = std + eps if scale == "group" else 1.0
        if std <= _ZERO_STD_THRESHOLD:
            zero_std_groups += 1
        for r in group:
            advantages.append(0.0 if denom == 0 else (r - mean_g) / denom)
    return advantages, zero_std_groups / num_groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_real(ratio) or ratio < 0:
        raise ValueError("ratio phải hữu hạn và không âm")
    if not _is_finite_real(adv):
        raise ValueError("adv phải hữu hạn")
    if not _is_finite_real(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải hữu hạn và không âm")
    if eps_high is None:
        eps_high = eps_low
    elif not _is_finite_real(eps_high) or eps_high < 0:
        raise ValueError("eps_high phải hữu hạn, không âm hoặc None")

    clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
    loss = -min(ratio * adv, clipped * adv)
    return float(loss) + 0.0  # + 0.0 đổi -0.0 thành 0.0


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải có cùng số hàng")

    kept_rows: list[list[float]] = []
    for i, (losses, m) in enumerate(zip(per_token, mask)):
        if not isinstance(losses, list) or not isinstance(m, list):
            raise ValueError(f"hàng {i} phải là list")
        if len(losses) != len(m):
            raise ValueError(f"hàng {i}: per_token và mask lệch độ dài")
        if not all(_is_finite_real(x) for x in losses):
            raise ValueError(f"hàng {i}: token loss phải là số hữu hạn")
        if not all(_is_int(b) and b in (0, 1) for b in m):
            raise ValueError(f"hàng {i}: mask chỉ nhận int 0 hoặc 1")
        kept_rows.append([x for x, b in zip(losses, m) if b == 1])

    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        per_completion = [_mean(row) if row else 0.0 for row in kept_rows]
        return _mean(per_completion)
    total = sum(len(row) for row in kept_rows)
    if total == 0:
        return 0.0
    return math.fsum(x for row in kept_rows for x in row) / total