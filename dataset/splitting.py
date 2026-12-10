"""Group verified signers and related recordings before assigning partitions."""

from collections import Counter
from dataclasses import dataclass
from random import Random

from dataset.manifest import Sample

_PARTITIONS = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class Fingerprint:
    hashes: tuple[int, ...]
    duration_ms: int

    def resembles(self, other: "Fingerprint") -> bool:
        if len(self.hashes) != len(other.hashes) or not self.hashes:
            return False
        if abs(self.duration_ms - other.duration_ms) > max(50, max(self.duration_ms, other.duration_ms) * 0.10):
            return False
        distances = [(a ^ b).bit_count() for a, b in zip(self.hashes, other.hashes, strict=True)]
        return max(distances) <= 5 and sum(distances) <= 3 * len(distances)


def split_samples(
    samples: list[Sample], eligible: set[str], fingerprints: dict[str, Fingerprint], *, seed: int = 52,
    assign: bool = True,
) -> dict:
    """Build deterministic partitions with at least two independent groups each."""
    samples = sorted(samples, key=lambda sample: sample.sample_id)
    parents = list(range(len(samples)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def merge(first: int, second: int) -> None:
        a, b = root(first), root(second)
        if a != b:
            parents[max(a, b)] = min(a, b)

    keys = {}
    near_pairs = []
    hashed = []
    for index, sample in enumerate(samples):
        identity = [
            ("sha256", sample.sha256),
            ("sequence", sample.dataset, sample.release, sample.sequence_id),
        ]
        for kind, value in (("signer", sample.signer_id), ("recording", sample.recording_group),
                            ("duplicate", sample.duplicate_group)):
            if value is not None:
                identity.append((kind, value))
        for key in identity:
            merge(index, keys.setdefault(key, index))
        fingerprint = fingerprints.get(sample.sample_id)
        if fingerprint is not None:
            for other_index, other in hashed:
                if fingerprint.resembles(other):
                    merge(index, other_index)
                    near_pairs.append([samples[other_index].sample_id, sample.sample_id])
            hashed.append((index, fingerprint))

    groups: dict[int, list[Sample]] = {}
    for index, sample in enumerate(samples):
        groups.setdefault(root(index), []).append(sample)

    splits = {name: [] for name in _PARTITIONS}
    unassigned = {}
    usable = []
    for group in groups.values():
        items = [sample for sample in group if sample.sample_id in eligible]
        if not assign:
            unassigned.update((sample.sample_id, "technical_audit_only") for sample in items)
        elif any(sample.signer_id is None for sample in group):
            unassigned.update((sample.sample_id, "unverified_signer_or_related_recording") for sample in items)
        elif items:
            usable.append(items)

    if len(usable) < 6:
        unassigned.update((sample.sample_id, "insufficient_independent_groups")
                          for group in usable for sample in group)
    else:
        size = max(2, round(len(usable) * 0.15))
        quotas = dict(zip(_PARTITIONS, (len(usable) - 2 * size, size, size), strict=True))
        remaining = quotas.copy()
        strata = Counter((sample.kind, sample.label) for group in usable for sample in group)
        counts = {name: Counter() for name in _PARTITIONS}
        Random(seed).shuffle(usable)
        usable.sort(key=lambda group: (min(strata[(s.kind, s.label)] for s in group), -len(group)))
        for group in usable:
            contribution = Counter((s.kind, s.label) for s in group)

            def score(name: str) -> float:
                ratio = quotas[name] / len(usable)
                return sum(
                    (2 * (counts[name][label] - strata[label] * ratio) + amount) * amount / strata[label]
                    for label, amount in contribution.items()
                )

            target = min((name for name in _PARTITIONS if remaining[name]), key=score)
            remaining[target] -= 1
            counts[target].update(contribution)
            splits[target].extend(sample.sample_id for sample in group)

    by_id = {sample.sample_id: sample for sample in samples}
    label_coverage = {
        name: dict(sorted(Counter(
            f"{by_id[sample_id].kind}:{by_id[sample_id].label}" for sample_id in ids
        ).items())) for name, ids in splits.items()
    }
    missing_training = set(label_coverage["validation"]) | set(label_coverage["test"])
    missing_training -= set(label_coverage["train"])
    if missing_training:
        for ids in splits.values():
            unassigned.update((sample_id, "class_missing_from_training") for sample_id in ids)
            ids.clear()
        label_coverage = {name: {} for name in _PARTITIONS}
    return {
        "seed": seed, "minimum_independent_groups": 6, "independent_groups": len(usable),
        "status": "assigned" if all(splits.values()) else "unavailable",
        "partitions": {name: sorted(ids) for name, ids in splits.items()},
        "class_coverage": label_coverage, "unassigned": dict(sorted(unassigned.items())),
        "near_duplicate_pairs": near_pairs,
    }
