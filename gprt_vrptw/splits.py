from __future__ import annotations

import random
import re
from collections import defaultdict

from .instances import VRPTWInstance


def family(name: str) -> str:
    match = re.match(r"h\d+(rc|c|r)([12])", name, re.IGNORECASE)
    if match:
        return f"{match[1].upper()}{match[2]}"
    stem = name.lower().split("_")[0]
    letters = "".join(c for c in stem if c.isalpha())
    digits = "".join(c for c in stem if c.isdigit())
    return f"{letters.upper()}{digits[:1]}"


def stratified_batches(
    instances: list[VRPTWInstance], batch_size: int, *, seed: int | None = None
) -> list[list[VRPTWInstance]]:
    grouped: dict[str, list[VRPTWInstance]] = defaultdict(list)
    for instance in sorted(instances, key=lambda x: x.name.lower()):
        grouped[family(instance.name)].append(instance)
    if seed is not None:
        rng = random.Random(seed)
        for items in grouped.values():
            rng.shuffle(items)
        family_order = sorted(grouped)
        rng.shuffle(family_order)
    else:
        family_order = sorted(grouped)
    ordered: list[VRPTWInstance] = []
    depth = 0
    while len(ordered) < len(instances):
        for key in family_order:
            if depth < len(grouped[key]):
                ordered.append(grouped[key][depth])
        depth += 1
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]


def stratified_sample(
    instances: list[VRPTWInstance], size: int
) -> list[VRPTWInstance]:
    """Fixed, family-balanced screening subset independent of training seed."""
    ordered = [item for batch in stratified_batches(instances, 1) for item in batch]
    return ordered[: min(size, len(ordered))]
