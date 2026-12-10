"""Extend an existing word split without moving clips toward development."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from dataset.dynamic_webcam import PARTITIONS
from dataset.media import MediaError, frame_stream, sampled_frames
from dataset.preprocessing import _fingerprint, _hash_image
from dataset.splitting import Fingerprint
from dataset.word_import import Entry, _assign_groups


def _fingerprint_video(video) -> Fingerprint | None:
    try:
        hashes = [(f.timestamp_ms, _hash_image(f.bgr))
                  for f in sampled_frames(frame_stream(video.path), 100) if f.bgr is not None]
    except MediaError:
        return None
    return _fingerprint(hashes, hashes[-1][0], True) if hashes else None


def fingerprints(videos, previous, progress=None) -> tuple[dict[str, Fingerprint | None], dict]:
    """Cache a five-frame near-duplicate probe once per verified media payload."""
    known = {}
    for digest, value in previous.items():
        known[digest] = Fingerprint(tuple(value["hashes"]), value["duration_ms"]) if value else None
    unique = {v.sha256: v for v in videos}
    result = {sha: known[sha] for sha in unique if sha in known}
    fresh = [v for sha, v in unique.items() if sha not in result]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for index, (v, signature) in enumerate(zip(fresh, pool.map(_fingerprint_video, fresh), strict=True), 1):
            result[v.sha256] = signature
            if progress:
                progress("Screened video fingerprints", index, len(fresh))
    document = {sha: {"hashes": f.hashes, "duration_ms": f.duration_ms} if f else None
                for sha, f in result.items()}
    return result, document


def expanded_partition(previous, additions, signatures: dict[str, Fingerprint | None], *, seed: int,
                       holdout_sources=()):
    """Keep pins, signer and recording links, and duplicate aliases in the same component."""
    inherited = {e.id: e for e in previous}
    entries = sorted([*previous, *(Entry(v) for v in additions)], key=lambda e: e.id)
    if len({e.id for e in entries}) != len(entries):
        raise ValueError("Expected distinct source IDs when expanding the word dataset.")
    by_hash, keys, groups = defaultdict(list), {}, defaultdict(list)
    parents = list(range(len(entries)))

    def root(n):
        while parents[n] != n:
            parents[n] = parents[parents[n]]
            n = parents[n]
        return n

    def link(a, b):
        parents[root(b)] = root(a)

    for i, e in enumerate(entries):
        a = e.video.annotation
        identity = [("hash", e.video.sha256)]
        identity += [(e.video.source, kind, value) for kind, value in
                     (("signer", a.signer_id), ("recording", a.recording_group)) if value]
        if e.id not in inherited and not (a.official_split or a.signer_id or a.recording_group):
            # Unknown signer/session: keep an unpartitioned source release intact.
            identity.append(("unknown_group", e.video.source, e.video.release))
        for key in identity:
            link(i, keys.setdefault(key, i))
        by_hash[e.video.sha256].append(i)

    possible = []
    hashed = []
    for sha, members in by_hash.items():
        if (f := signatures.get(sha)) is not None:
            for i, other in hashed:
                if f.resembles(other):
                    link(i, members[0])
                    possible.append([entries[i].id, entries[members[0]].id])
            hashed.append((members[0], f))

    for i in range(len(entries)):
        groups[root(i)].append(i)
    reserved = {i for i, e in enumerate(entries) if e.id not in inherited and e.video.source in holdout_sources
                and e.video.annotation.official_split is None}
    pins = {i: e.split or e.video.annotation.official_split or ("testing" if i in reserved else None)
            for i, e in enumerate(entries)}
    pending = defaultdict(list)
    rank = {split: i for i, split in enumerate(PARTITIONS)}
    conflicts = []
    for component in groups.values():
        splits = {pins[i] for i in component if pins[i]}
        if len(splits) > 1:
            latest = max(splits, key=rank.__getitem__)
            conflicts.append({"splits": sorted(splits, key=rank.__getitem__), "retained_split": latest,
                              "sample_ids": [entries[i].id for i in component]})
            for i in component:
                if not entries[i].excluded and pins[i] != latest:
                    entries[i] = replace(entries[i], split=None, excluded="related_split_conflict")
        active = [i for i in component if not entries[i].excluded]
        if not active:
            continue
        if splits:
            split = max(splits, key=rank.__getitem__)
            for i in active:
                e = entries[i]
                if i in reserved:
                    basis = "source_holdout"
                else:
                    basis = e.split_basis or ("publisher" if e.video.annotation.official_split else "related_pinned_clip")
                entries[i] = replace(e, split=split, split_basis=basis)
        else:
            pending[entries[active[0]].video.source].append(active)

    # Keep the exact-byte aliases in the connectivity check above. Removing them
    # earlier could hide a relation between signers or recording groups.
    for same_bytes in by_hash.values():
        if len({entries[i].label for i in same_bytes}) > 1:
            for i in same_bytes:
                entries[i] = replace(entries[i], split=None, excluded="conflicting_labels_for_hash", duplicate_of=None)
            continue
        active = [i for i in same_bytes if not entries[i].excluded]
        if not active:
            continue
        keep = min(active, key=lambda i: (pins[i] is None, entries[i].id not in inherited, entries[i].id))
        for i in active:
            if i != keep:
                entries[i] = replace(entries[i], split=None, excluded="exact_duplicate", duplicate_of=entries[keep].id)

    for components in pending.values():
        assignable = [[entries[i] for i in ids if not entries[i].excluded] for ids in components]
        assignment = _assign_groups([group for group in assignable if group], seed)
        by_id = {e.id: split for split, group in assignment for e in group}
        for i in (i for ids in components for i in ids if not entries[i].excluded):
            e = entries[i]
            annotation = e.video.annotation
            basis = "signer" if annotation.signer_id else "recording_group" if annotation.recording_group else "source_release"
            entries[i] = replace(e, split=by_id[e.id], split_basis=basis)
    return entries, {"near_duplicate_pairs": possible, "split_conflicts": conflicts}
