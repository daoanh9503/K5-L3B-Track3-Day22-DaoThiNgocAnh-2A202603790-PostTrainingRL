"""Build default GRPO and DAPO trainer configuration."""

import copy

# Khóa hạ tầng chung của cả hai profile (tên trường GRPOConfig, TRL 1.19.0),
# giá trị theo đặc tả của đề (tests/fixtures/cp3/profile_fields.json).
_COMMON_FIELDS = {
    "beta": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "importance_sampling_level": "token",
    "learning_rate": 2e-05,
    "logging_steps": 1,
    "max_completion_length": 128,
    "max_steps": 60,
    "num_generations": 8,
    "num_iterations": 2,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 8,
    "remove_unused_columns": False,
    "report_to": "none",
    "scale_rewards": "group",
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
}

_PROFILES = ("grpo", "dapo")

# Bốn khóa riêng của từng profile (tên trường GRPOConfig, TRL 1.19.0).
_PROFILE_KEYS = {
    # GRPO: trung bình token trong từng completion rồi trung bình các completion
    # (khớp aggregate_loss(..., "grpo")), clip đối xứng [1 - 0.2, 1 + 0.2],
    # vẫn tính loss cho completion bị cắt.
    "grpo": {
        "loss_type": "grpo",
        "epsilon": 0.2,
        "epsilon_high": 0.2,
        "mask_truncated_completions": False,
    },
    # DAPO: gộp mức token (tổng loss / tổng token, khớp aggregate_loss(..., "dapo")),
    # Clip-Higher theo bài báo DAPO (eps_low=0.2, eps_high=0.28),
    # loại completion bị cắt khỏi loss (overlong filtering).
    "dapo": {
        "loss_type": "dapo",
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,
    },
}

# Callback trong rlvr/rewards.py, theo thứ tự khai báo trong tệp đó.
_REWARDS = {
    "grpo": ("correctness_reward", "format_reward"),
    "dapo": ("correctness_reward", "format_reward", "overlong_penalty"),
}


def _check_name(name) -> None:
    if name not in _PROFILES:
        raise ValueError(f"name phải là một trong {_PROFILES}, nhận {name!r}")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _load_common_fields() -> dict:
    # deepcopy để mỗi lần gọi trả dict mới, không chia sẻ dict lồng nhau.
    return copy.deepcopy(_COMMON_FIELDS)


def _generation_batch(config: dict) -> int | None:
    """Số completion sinh mỗi bước trên một process, theo cách TRL suy ra."""
    if config.get("generation_batch_size") is not None:
        return config["generation_batch_size"]
    per_device = config.get("per_device_train_batch_size")
    if per_device is None:
        return None
    if config.get("steps_per_generation") is not None:
        return per_device * config["steps_per_generation"]
    return per_device * config.get("gradient_accumulation_steps", 1)


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    _check_name(name)
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là str khác rỗng")
    if not _is_int(seed) or seed < 0:
        raise ValueError("seed phải là int không âm (không nhận bool)")

    config = _load_common_fields()
    config.update(output_dir=out_dir, seed=seed, fp16=False, bf16=False)
    config.update(_PROFILE_KEYS[name])

    num_gen = config.get("num_generations")
    gen_batch = _generation_batch(config)
    if num_gen is not None and gen_batch is not None:
        if not _is_int(num_gen) or num_gen <= 0 or not _is_int(gen_batch) or gen_batch % num_gen:
            raise ValueError(
                f"batch sinh mỗi bước ({gen_batch}) phải chia hết cho num_generations ({num_gen})"
            )
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    _check_name(name)
    names = list(_REWARDS[name])
    return names, [1.0] * len(names)