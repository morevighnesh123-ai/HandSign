"""Train and evaluate the separate hand + face + upper-body Word Mode model."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from dataset.media import frame_stream
from dataset.word_holistic import HOLISTIC_CACHE, check_holistic_cache, load_holistic
from dataset.word_import import DEFAULT_WORD_DATASET, load_entries, load_sequence
from dataset.word_sources import STARTER_WORDS
from hand_tracking.holistic import HolisticTracker
from recognition.word_body_features import (
    BODY_FEATURE_NAMES, FACE_FEATURE_NAMES, HAND_FEATURE_NAMES, BodyAwareFeatures, extract_body_aware_features,
)
from recognition.word_body_model import (
    BODY_AWARE_WORD_PROFILE, DEFAULT_BODY_WORD_MODEL, HAND_ACTIVE_FEATURES, HAND_PAIR_FEATURES,
    BodyAwareWordModel, BodyWordDecision, ChannelExpert,
)
from recognition.word_expanded_training import DATASET as EXPANDED_DATASET, OUTPUT as V5_MODEL, _partitions
from recognition.word_recognition import WORD_CONTROLS, WordModel, WordSegmenter
from utils.artifacts import staged_output

_TARGET_WORDS = STARTER_WORDS
_ALL_CLASSES = (*_TARGET_WORDS, "OTHER")


def _sequence_rows(entry, dataset: Path, holistic_cache: Path):
    seq = load_sequence(dataset, entry)
    hol = load_holistic(holistic_cache, entry, seq)
    aspect = seq.height / seq.width if seq.width else 1.0
    rows = []
    stats = Counter()
    for f in seq.frames:
        f_status, face, p_status, body = hol[f.timestamp_ms]
        rows.append((f.timestamp_ms, f.hands, face, body, f.valid))
        stats["frames"] += 1
        if f.valid and f.hands:
            stats["hand_frames"] += 1
            stats["face_frames"] += int(face is not None)
            stats["body_frames"] += int(body is not None)
            stats["chest_frames"] += int(body is not None)
            stats["elbow_frames"] += int(body is not None and body.elbows_available)
            stats["both_frames"] += int(face is not None and body is not None)
    return seq, rows, aspect, stats


def _extract_trial(entry, review, dataset: Path, holistic_cache: Path, *, include_replay: bool = True):
    seq, rows, aspect, frame_stats = _sequence_rows(entry, dataset, holistic_cache)
    window = tuple(review["window_ms"]) if review else seq.suggested_window()
    iso_feat = (
        extract_body_aware_features(rows, aspect=aspect, start_ms=window[0], end_ms=window[1])
        if window is not None and not seq.error and seq.width > 0 else None
    )
    prefix_feat = None
    if window is not None and entry.label in _TARGET_WORDS and not seq.error and seq.width > 0:
        p_end = window[0] + (window[1] - window[0]) * 60 // 100
        prefix_feat = extract_body_aware_features(rows, aspect=aspect, start_ms=window[0], end_ms=p_end)

    live_feats = []
    live_bounds = []
    if include_replay and not seq.error and seq.width > 0:
        segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
        for ts, hands, face, body, valid in rows:
            clip = segmenter.update(ts, hands, aspect=aspect, valid=valid)
            if clip is not None:
                feat = extract_body_aware_features(rows, aspect=aspect, start_ms=clip.start_ms, end_ms=clip.end_ms)
                live_feats.append((segmenter.boundary, ts, clip, feat))
                live_bounds.append((segmenter.boundary, ts, clip.start_ms, clip.end_ms))

    return {
        "id": entry.id,
        "sha256": entry.video.sha256,
        "source": entry.video.source,
        "split": entry.split,
        "label": "OTHER" if entry.label in WORD_CONTROLS else entry.label,
        "intended_prompt": entry.label,
        "signer_id": entry.video.annotation.signer_id,
        "recording_group": entry.video.annotation.recording_group,
        "review_status": review["decision"] if review else "pending",
        "window_ms": list(window) if window else None,
        "frame_stats": dict(frame_stats),
        "isolated_features": iso_feat,
        "prefix_features": prefix_feat,
        "live_windows": live_feats,
        "rows": rows,
        "aspect": aspect,
        "_feat_cache": {},
    }


def _cached_features(trial: dict, start_ms: int, end_ms: int) -> BodyAwareFeatures | None:
    cache = trial.setdefault("_feat_cache", {})
    key = (int(start_ms), int(end_ms))
    if key not in cache:
        cache[key] = extract_body_aware_features(trial["rows"], aspect=trial["aspect"], start_ms=start_ms, end_ms=end_ms)
    return cache[key]


def _fit_expert(name: str, feature_names: tuple[str, ...], X: np.ndarray, y: np.ndarray,
                *, c_reg: float = 1.0, weight: float = 1.0) -> ChannelExpert:
    scaler = StandardScaler()
    Z = np.clip(scaler.fit_transform(X), -8.0, 8.0)
    classes = tuple(c for c in _ALL_CLASSES if c in set(y.tolist()))
    class_indices = np.array([classes.index(label) for label in y], dtype=int)
    clf = LogisticRegression(
        C=c_reg,
        class_weight="balanced",
        max_iter=2000,
        random_state=52,
    )
    clf.fit(Z, class_indices)
    coef = np.asarray(clf.coef_, dtype=float)
    intercept = np.asarray(clf.intercept_, dtype=float)
    if len(classes) == 2 and coef.shape[0] == 1:
        coef = np.vstack([-coef[0], coef[0]])
        intercept = np.array([-intercept[0], intercept[0]], dtype=float)
    prototypes = {
        label: Z[y == label] for label in _TARGET_WORDS if np.any(y == label)
    }
    return ChannelExpert(
        name=name,
        feature_names=feature_names,
        classes=classes,
        mean=np.asarray(scaler.mean_, dtype=float),
        scale=np.asarray(scaler.scale_, dtype=float),
        coef=coef,
        intercept=intercept,
        prototypes=prototypes,
        weight=weight,
    )


def _fit_candidate(
    train_trials: list[dict],
    *,
    c_reg: float,
    weights: tuple[float, float, float, float],
    word_margin: float = 0.12,
    other_margin: float = 0.08,
) -> BodyAwareWordModel:
    w_hand, w_pair, w_face, w_body = weights

    active_rows = [(t["isolated_features"].hand_vector[:len(HAND_ACTIVE_FEATURES)], t["label"])
                   for t in train_trials if t["isolated_features"] is not None]
    X_ha = np.stack([r[0] for r in active_rows])
    y_ha = np.asarray([r[1] for r in active_rows])
    hand_active = _fit_expert("hands", HAND_ACTIVE_FEATURES, X_ha, y_ha, c_reg=c_reg, weight=w_hand)

    pair_rows = [(t["isolated_features"].hand_vector[len(HAND_ACTIVE_FEATURES):], t["label"])
                 for t in train_trials
                 if (t["isolated_features"] is not None
                     and t["isolated_features"].active_hand_count == 2
                     and t["isolated_features"].two_hand_coverage >= 0.35)]
    hand_pair = None
    if len(pair_rows) >= 6 and len({r[1] for r in pair_rows}) >= 2:
        X_hp = np.stack([r[0] for r in pair_rows])
        y_hp = np.asarray([r[1] for r in pair_rows])
        hand_pair = _fit_expert("hand_pair", HAND_PAIR_FEATURES, X_hp, y_hp, c_reg=c_reg, weight=w_pair)

    face_rows = [(t["isolated_features"].face_vector, t["label"])
                 for t in train_trials
                 if t["isolated_features"] is not None and t["isolated_features"].face_vector is not None]
    face_expert = None
    if len(face_rows) >= 8 and len({r[1] for r in face_rows}) >= 2:
        X_fa = np.stack([r[0] for r in face_rows])
        y_fa = np.asarray([r[1] for r in face_rows])
        face_expert = _fit_expert("face", FACE_FEATURE_NAMES, X_fa, y_fa, c_reg=c_reg, weight=w_face)

    body_rows = [(t["isolated_features"].body_vector, t["label"])
                 for t in train_trials
                 if t["isolated_features"] is not None and t["isolated_features"].body_vector is not None]
    body_expert = None
    if len(body_rows) >= 8 and len({r[1] for r in body_rows}) >= 2:
        X_bo = np.stack([r[0] for r in body_rows])
        y_bo = np.asarray([r[1] for r in body_rows])
        body_expert = _fit_expert("body", BODY_FEATURE_NAMES, X_bo, y_bo, c_reg=c_reg, weight=w_body)

    return BodyAwareWordModel(
        labels=_TARGET_WORDS,
        hand_active_expert=hand_active,
        hand_pair_expert=hand_pair,
        face_expert=face_expert,
        body_expert=body_expert,
        min_confidence=dict.fromkeys(_TARGET_WORDS, 0.45),
        max_ood=dict.fromkeys(_TARGET_WORDS, 3.2),
        default_min_confidence=0.45,
        default_max_ood=3.2,
        word_margin=word_margin,
        other_margin=other_margin,
        min_duration_ms=450,
    )


def _calibrate_on_validation(model: BodyAwareWordModel, val_trials: list[dict]) -> BodyAwareWordModel:
    """Calibrate per-word confidence floors & OOD ceilings strictly on validation data."""
    # Gather raw predictions without confidence/OOD rejection first to inspect validation distributions.
    unfiltered = BodyAwareWordModel(
        labels=model.labels,
        hand_active_expert=model.hand_active_expert,
        hand_pair_expert=model.hand_pair_expert,
        face_expert=model.face_expert,
        body_expert=model.body_expert,
        min_confidence=dict.fromkeys(_TARGET_WORDS, 0.0),
        max_ood=dict.fromkeys(_TARGET_WORDS, 99.0),
        default_min_confidence=0.0,
        default_max_ood=99.0,
        word_margin=model.word_margin,
        other_margin=model.other_margin,
        min_duration_ms=model.min_duration_ms,
        min_excursion_palm=model.min_excursion_palm,
    )

    whole_matches: dict[str, list[tuple[float, float]]] = {w: [] for w in _TARGET_WORDS}
    causal_prefix_matches: dict[str, list[tuple[float, float]]] = {w: [] for w in _TARGET_WORDS}
    false_ceilings: dict[str, list[float]] = {w: [] for w in _TARGET_WORDS}

    for t in val_trials:
        feats_list = [t["isolated_features"], *(lw[3] for lw in t["live_windows"])]
        for feat in feats_list:
            if feat is None:
                continue
            dec = unfiltered.predict_features(feat)
            if dec.label is None or dec.confidence is None or dec.ood_distance is None:
                continue
            if dec.label == t["label"]:
                whole_matches[dec.label].append((dec.confidence, dec.ood_distance))
            else:
                false_ceilings[dec.label].append(dec.confidence)
        if t["label"] in _TARGET_WORDS and t["window_ms"] is not None:
            lo, hi = t["window_ms"]
            cutoff = lo + (hi - lo) * 60 // 100
            segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
            for ts, hands, _face, _body, valid in t["rows"]:
                if ts > cutoff:
                    break
                clip = segmenter.update(ts, hands, aspect=t["aspect"], valid=valid)
                if clip is not None:
                    p_feat = _cached_features(t, clip.start_ms, clip.end_ms)
                    dec_p = unfiltered.predict_features(p_feat)
                    if dec_p.label is not None and dec_p.confidence is not None and dec_p.ood_distance is not None:
                        causal_prefix_matches[dec_p.label].append((dec_p.confidence, dec_p.ood_distance))
                    break

    min_conf = {}
    max_ood = {}
    for w in _TARGET_WORDS:
        ceiling = max(false_ceilings[w], default=0.35)
        valid_confs = sorted({c for c, _ in whole_matches[w] if c > ceiling})
        candidates = sorted({max(0.50, ceiling + 0.05), *valid_confs})
        best_conf = max(0.52, ceiling + 0.06)
        best_score = (-10**9, -10**9, 0.0)
        for thr in candidates:
            hits = sum(c >= thr for c, _ in whole_matches[w])
            false_hits = sum(c >= thr for c in false_ceilings[w])
            cpref_hits = sum(c >= thr for c, _ in causal_prefix_matches[w])
            key = (-false_hits, hits - cpref_hits, -thr)
            if key > best_score:
                best_score = key
                best_conf = thr
        # Center the floor cleanly between unknown/control false ceilings and accepted validation wins
        # so natural webcam takes are not rejected by an artificially tight ceiling.
        accepted_confs = [c for c, _ in whole_matches[w] if c >= best_conf]
        if accepted_confs:
            safe_floor = max(ceiling + 0.08, 0.56)
            lowest_acc = min(accepted_confs)
            if lowest_acc > safe_floor:
                centered = 0.45 * safe_floor + 0.55 * lowest_acc
                chosen = min(lowest_acc, max(safe_floor, min(0.75, centered))) if ceiling < 0.68 else best_conf
            else:
                chosen = max(safe_floor, best_conf)
            min_conf[w] = round(float(max(0.54, min(0.84, chosen))), 4)
        else:
            min_conf[w] = round(float(max(0.52, best_conf)), 4)

        valid_oods = [o for c, o in whole_matches[w] if c >= min_conf[w]]
        max_ood[w] = round(float(max(2.2, min(3.8, (max(valid_oods) + 0.75) if valid_oods else 2.6))), 4)

    return BodyAwareWordModel(
        labels=model.labels,
        hand_active_expert=model.hand_active_expert,
        hand_pair_expert=model.hand_pair_expert,
        face_expert=model.face_expert,
        body_expert=model.body_expert,
        min_confidence=min_conf,
        max_ood=max_ood,
        default_min_confidence=0.55,
        default_max_ood=2.8,
        word_margin=model.word_margin,
        other_margin=model.other_margin,
        min_duration_ms=model.min_duration_ms,
        min_excursion_palm=model.min_excursion_palm,
    )


def _replay_live_stream(model: BodyAwareWordModel, trial: dict) -> tuple[list[str], list[dict]]:
    """Run causal frame-by-frame live segmentation + BodyAwareWordModel exactly as on webcam."""
    segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
    accepted = []
    candidates = []
    aspect = trial["aspect"]
    for ts, hands, _face, _body, valid in trial["rows"]:
        clip = segmenter.update(ts, hands, aspect=aspect, valid=valid)
        if clip is not None:
            feat = _cached_features(trial, clip.start_ms, clip.end_ms)
            dec = model.predict_features(feat)
            if dec.label is not None:
                if segmenter.boundary == "held_after_motion":
                    segmenter.confirm_end_hold()
                accepted.append(dec.label)
            candidates.append({
                "boundary": segmenter.boundary,
                "observed_ms": ts,
                "start_ms": clip.start_ms,
                "end_ms": clip.end_ms,
                "hands": clip.hands,
                "label": dec.label,
                "candidate": dec.candidate,
                "confidence": dec.confidence,
                "ood_distance": dec.ood_distance,
                "reason": dec.reason,
                "evidence": dec.evidence,
                "modalities_used": list(dec.modalities_used),
            })
    return accepted, candidates


def _evaluate_body_model(model: BodyAwareWordModel, trials: list[dict], *, stream: bool) -> dict:
    truth = [t["label"] for t in trials]
    trial_rows = []
    for t in trials:
        if stream:
            accepted, cands = _replay_live_stream(model, t)
        else:
            if t["isolated_features"] is None:
                accepted, cands = [], []
            else:
                dec = model.predict_features(t["isolated_features"])
                accepted = [dec.label] if dec.label is not None else []
                cands = [{
                    "start_ms": t["isolated_features"].start_ms,
                    "end_ms": t["isolated_features"].end_ms,
                    "hands": t["isolated_features"].hand_count,
                    "active_hands": t["isolated_features"].active_hand_count,
                    "label": dec.label,
                    "candidate": dec.candidate,
                    "confidence": dec.confidence,
                    "ood_distance": dec.ood_distance,
                    "reason": dec.reason,
                    "evidence": dec.evidence,
                    "modalities_used": list(dec.modalities_used),
                }]
        outcome = "OTHER" if not accepted else accepted[0] if len(accepted) == 1 else "MULTIPLE"
        trial_rows.append({
            "take_id": t["id"],
            "label": t["label"],
            "intended_prompt": t["intended_prompt"],
            "source": t["source"],
            "signer_id": t["signer_id"],
            "recording_group": t["recording_group"],
            "outcome": outcome,
            "accepted_events": accepted,
            "word_candidates": cands,
        })

    preds = [r["outcome"] for r in trial_rows]
    columns = (*_TARGET_WORDS, "OTHER", "MULTIPLE")
    targets = [r for r in trial_rows if r["label"] in _TARGET_WORDS]
    controls = [r for r in trial_rows if r["label"] == "OTHER"]
    per_word = {}
    for w in _TARGET_WORDS:
        sub = [r for r in targets if r["label"] == w]
        ok = sum(r["outcome"] == w for r in sub)
        tp = ok
        fp = sum(r["outcome"] == w for r in trial_rows if r["label"] != w)
        fn = len(sub) - ok
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = ok / len(sub) if sub else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_word[w] = {"videos": len(sub), "correct": ok, "accuracy": rec,
                       "precision": prec, "recall": rec, "f1": f1}
    by_source = {}
    for src in sorted({r["source"] for r in trial_rows}):
        sub = [r for r in trial_rows if r["source"] == src]
        t_sub = [r for r in sub if r["label"] in _TARGET_WORDS]
        c_sub = [r for r in sub if r["label"] == "OTHER"]
        by_source[src] = {
            "target_clips": len(t_sub),
            "target_correct": sum(r["outcome"] == r["label"] for r in t_sub),
            "with_segment": sum(bool(r["word_candidates"]) for r in t_sub),
            "control_clips": len(c_sub),
            "control_false_accepts": sum(bool(r["accepted_events"]) for r in c_sub),
        }
    em_sub = [r for r in trial_rows if r["signer_id"] is not None]
    em_targets = [r for r in em_sub if r["label"] in _TARGET_WORDS]
    em_controls = [r for r in em_sub if r["label"] == "OTHER"]
    return {
        "recordings": len(trial_rows),
        "accuracy": sum(a == b for a, b in zip(truth, preds, strict=True)) / len(trial_rows),
        "target_accuracy": sum(r["outcome"] == r["label"] for r in targets) / len(targets),
        "target_correct": sum(r["outcome"] == r["label"] for r in targets),
        "target_total": len(targets),
        "with_segment": sum(bool(r["word_candidates"]) for r in targets),
        "false_accepts_other": sum(bool(r["accepted_events"]) for r in controls),
        "control_total": len(controls),
        "false_rejection_rate": sum(r["outcome"] == "OTHER" for r in targets) / len(targets),
        "false_acceptance_rate": sum(bool(r["accepted_events"]) for r in controls) / len(controls) if controls else 0.0,
        "per_word": per_word,
        "by_source": by_source,
        "participant_disjoint_emergency": {
            "participants": len({r["signer_id"] for r in em_sub}),
            "target_clips": len(em_targets),
            "target_correct": sum(r["outcome"] == r["label"] for r in em_targets),
            "control_clips": len(em_controls),
            "control_false_accepts": sum(bool(r["accepted_events"]) for r in em_controls),
        },
        "confusion_labels": list(columns),
        "confusion_matrix": confusion_matrix(truth, preds, labels=columns).tolist(),
        "classification_report": classification_report(
            truth, preds, labels=(*_TARGET_WORDS, "OTHER"), output_dict=True, zero_division=0,
        ),
        "trials": trial_rows,
    }


def _evaluate_prefixes(model: BodyAwareWordModel, trials: list[dict]) -> dict:
    isolated = Counter()
    causal_live = Counter()
    for t in trials:
        if t["label"] not in _TARGET_WORDS:
            continue
        if t["prefix_features"] is not None:
            dec = model.predict_features(t["prefix_features"])
            isolated[dec.label or "WITHHELD"] += 1
        else:
            isolated["WITHHELD"] += 1
        if t["window_ms"] is not None:
            lo, hi = t["window_ms"]
            cutoff = lo + (hi - lo) * 60 // 100
            segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
            hit = None
            for ts, hands, _face, _body, valid in t["rows"]:
                if ts > cutoff:
                    break
                clip = segmenter.update(ts, hands, aspect=t["aspect"], valid=valid)
                if clip is not None:
                    feat = _cached_features(t, clip.start_ms, clip.end_ms)
                    dec = model.predict_features(feat)
                    if dec.label is not None:
                        hit = dec.label
                        break
            causal_live[hit or "WITHHELD"] += 1
        else:
            causal_live["WITHHELD"] += 1
    total = sum(isolated.values())
    return {
        "total_targets": total,
        "isolated": dict(isolated),
        "isolated_accepted": total - isolated["WITHHELD"],
        "causal_live": dict(causal_live),
        "causal_live_accepted": total - causal_live["WITHHELD"],
    }


def _coverage_summary(trials: list[dict]) -> dict:
    by_source = defaultdict(Counter)
    overall = Counter()
    for t in trials:
        fs = t["frame_stats"]
        overall.update(fs)
        by_source[t["source"]].update(fs)
    def rates(c: Counter) -> dict:
        hf = max(1, c["hand_frames"])
        return {
            "frames": c["frames"],
            "hand_frames": c["hand_frames"],
            "face_given_hand_rate": c["face_frames"] / hf,
            "body_given_hand_rate": c["body_frames"] / hf,
            "chest_given_hand_rate": c["chest_frames"] / hf,
            "elbow_given_hand_rate": c["elbow_frames"] / hf,
            "both_given_hand_rate": c["both_frames"] / hf,
        }
    return {"overall": rates(overall), "by_source": {s: rates(c) for s, c in sorted(by_source.items())}}


def _summarize_v5(v5_eval: dict, split: str) -> dict:
    iso = v5_eval[split] if split == "testing" else v5_eval["validation"]
    live = v5_eval["live_boundary_replay"][split]
    def extract(block: dict) -> dict:
        targets = [r for r in block["trials"] if r["label"] in _TARGET_WORDS]
        controls = [r for r in block["trials"] if r["label"] == "OTHER"]
        return {
            "recordings": block["recordings"],
            "accuracy": block["accuracy"],
            "target_accuracy": block["gesture_accuracy"],
            "target_correct": sum(r["outcome"] == r["label"] for r in targets),
            "target_total": len(targets),
            "false_accepts_other": block["false_accepts_other"],
            "control_total": len(controls),
            "per_word": block["per_word"],
        }
    return {"isolated": extract(iso), "live_replay": extract(live)}


def _benchmark_media(entries_and_reviews, model: BodyAwareWordModel, dataset: Path) -> dict:
    """Measure live end-to-end decoding + hand + face + pose + segmentation + model timing on test videos."""
    hand_ms_all, face_ms_all, pose_ms_all, total_ms_all = [], [], [], []
    events_delivered = {}
    with HolisticTracker(
        hand_model=HAND_MODEL_PATH,
        face_interval_ms=100,
        pose_interval_ms=120,
        full_frame_face_fallback=True,
        stagger_pose=True,
    ) as tracker:
        base_ts = 0
        for entry, _ in entries_and_reviews:
            seq = load_sequence(dataset, entry)
            aspect = seq.height / seq.width if seq.width else 1.0
            segmenter = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
            buf = []
            events = []
            tracker.reset_state()
            last_raw_ts = -1
            with closing(frame_stream(entry.video.path)) as stream:
                for frame in stream:
                    raw_ts = max(int(frame.timestamp_ms), last_raw_ts + 1)
                    last_raw_ts = raw_ts
                    media_ts = base_ts + raw_ts
                    t0 = perf_counter()
                    hf = tracker.observe(frame.bgr, media_ts)
                    buf.append((raw_ts, hf.hands, hf.face, hf.upper_body, frame.bgr is not None))
                    while buf and raw_ts - buf[0][0] > 7_000:
                        buf.pop(0)
                    clip = segmenter.update(raw_ts, hf.hands, aspect=aspect, valid=frame.bgr is not None)
                    if clip is not None:
                        feat = extract_body_aware_features(buf, aspect=aspect, start_ms=clip.start_ms, end_ms=clip.end_ms)
                        dec = model.predict_features(feat)
                        if dec.label is not None:
                            if segmenter.boundary == "held_after_motion":
                                segmenter.confirm_end_hold()
                            events.append(dec.label)
                    total_ms_all.append((perf_counter() - t0) * 1000)
                    hand_ms_all.append(hf.hand_ms)
                    face_ms_all.append(hf.face_ms)
                    pose_ms_all.append(hf.pose_ms)
            base_ts += max(last_raw_ts, 0) + 1000
            events_delivered[entry.id] = events
    def stats(arr):
        a = np.asarray(arr, dtype=float)
        return {"mean_ms": float(a.mean()), "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95))}
    mean_tot = float(np.mean(total_ms_all))
    return {
        "videos": len(entries_and_reviews),
        "frames": len(total_ms_all),
        "processing_fps": 1000.0 / mean_tot if mean_tot > 0 else 0.0,
        "total_per_frame": stats(total_ms_all),
        "hand_stage": stats(hand_ms_all),
        "face_stage_amortized": stats(face_ms_all),
        "pose_stage_amortized": stats(pose_ms_all),
        "face_calls": tracker.face_tracker.calls if tracker.face_tracker is not None else 0,
        "pose_calls": tracker.body_tracker.calls if tracker.body_tracker is not None else 0,
        "events": events_delivered,
    }


def train_body_words(
    dataset: Path = EXPANDED_DATASET,
    parent: Path = DEFAULT_WORD_DATASET,
    holistic_cache: Path = HOLISTIC_CACHE,
    v5_model_dir: Path = V5_MODEL,
    output: Path = DEFAULT_BODY_WORD_MODEL,
    *,
    publisher_baseline: bool = False,
    validation_only: bool = False,
    benchmark_media: bool = False,
) -> dict:
    if not validation_only and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Choose a new output directory: {output}.")
    holistic_summary = check_holistic_cache(dataset, holistic_cache)
    partitions, _, manifest, statuses = _partitions(dataset, parent, publisher_baseline)

    train_trials = [_extract_trial(e, r, dataset, holistic_cache, include_replay=False) for e, r in partitions["training"]]
    val_trials = [_extract_trial(e, r, dataset, holistic_cache, include_replay=True) for e, r in partitions["validation"]]

    # Hyperparameter & weight selection strictly on validation (never touching testing).
    candidates = []
    for c_reg in (0.25, 0.5, 1.0, 2.0):
        for weights in ((1.0, 0.9, 1.1, 1.1), (1.0, 1.1, 1.3, 1.3), (0.8, 1.0, 1.2, 1.2)):
            raw = _fit_candidate(train_trials, c_reg=c_reg, weights=weights)
            calibrated = _calibrate_on_validation(raw, val_trials)
            val_iso = _evaluate_body_model(calibrated, val_trials, stream=False)
            val_live = _evaluate_body_model(calibrated, val_trials, stream=True)
            val_pref = _evaluate_prefixes(calibrated, val_trials)
            false_accepts = val_iso["false_accepts_other"] + val_live["false_accepts_other"]
            macro_iso = sum(v["accuracy"] for v in val_iso["per_word"].values()) / len(_TARGET_WORDS)
            macro_live = sum(v["accuracy"] for v in val_live["per_word"].values()) / len(_TARGET_WORDS)
            causal_pref_rate = val_pref["causal_live_accepted"] / max(1, val_pref["total_targets"])
            iso_pref_rate = val_pref["isolated_accepted"] / max(1, val_pref["total_targets"])
            score = (-false_accepts, 2.0 * macro_live + macro_iso - 2.0 * causal_pref_rate, -causal_pref_rate, -iso_pref_rate, -c_reg)
            candidates.append((score, c_reg, weights, calibrated, val_iso, val_live, val_pref))

    best = max(candidates, key=lambda item: item[0])
    _, best_c, best_weights, model, val_iso, val_live, val_pref = best

    report = {
        "dataset": str(dataset),
        "inventory_sha256": file_digest(dataset / "inventory.json"),
        "holistic_cache": str(holistic_cache),
        "holistic_summary": holistic_summary,
        "publisher_baseline": publisher_baseline,
        "review_status_counts": dict(statuses),
        "selected_hyperparameters": {"C": best_c, "weights": best_weights},
        "coverage": {
            "training": _coverage_summary(train_trials),
            "validation": _coverage_summary(val_trials),
        },
        "validation_isolated": val_iso,
        "validation_live_replay": val_live,
        "validation_prefixes": val_pref,
        "min_confidence": model.min_confidence,
        "max_ood": model.max_ood,
    }
    if validation_only:
        return report

    # Freeze model and evaluate once on held-out testing partition.
    test_trials = [_extract_trial(e, r, dataset, holistic_cache, include_replay=True) for e, r in partitions["testing"]]
    test_iso = _evaluate_body_model(model, test_trials, stream=False)
    test_live = _evaluate_body_model(model, test_trials, stream=True)
    test_pref = _evaluate_prefixes(model, test_trials)

    v5_eval = json.loads((v5_model_dir / "evaluation.json").read_text(encoding="utf-8"))
    report.update({
        "coverage": report["coverage"] | {"testing": _coverage_summary(test_trials)},
        "testing_isolated": test_iso,
        "testing_live_replay": test_live,
        "testing_prefixes": test_pref,
        "v5_baseline": {
            "model_dir": str(v5_model_dir),
            "model_sha256": file_digest(v5_model_dir / "model.json"),
            "validation": _summarize_v5(v5_eval, "validation"),
            "testing": _summarize_v5(v5_eval, "testing"),
        },
        "testing_videos": [{"id": t["id"], "sha256": t["sha256"]} for t in test_trials],
    })
    if benchmark_media:
        report["media_benchmark_testing"] = _benchmark_media(partitions["testing"], model, dataset)

    with staged_output(output) as stage:
        (stage / "model.json").write_text(
            json.dumps(model.document(), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8",
        )
        (stage / "evaluation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("dataset", EXPANDED_DATASET),
        ("parent", DEFAULT_WORD_DATASET),
        ("holistic-cache", HOLISTIC_CACHE),
        ("v5-model-dir", V5_MODEL),
        ("output", DEFAULT_BODY_WORD_MODEL),
    ):
        cli.add_argument(f"--{name}", type=Path, default=default)
    cli.add_argument("--publisher-baseline", action="store_true")
    cli.add_argument("--validation-only", action="store_true")
    cli.add_argument("--benchmark-media", action="store_true")
    result = train_body_words(**vars(cli.parse_args()))
    print("Selected:", result["selected_hyperparameters"])
    for key in ("validation_isolated", "validation_live_replay", "testing_isolated", "testing_live_replay"):
        if key in result:
            b = result[key]
            print(key, f"targets={b['target_correct']}/{b['target_total']} ({b['target_accuracy']:.1%})",
                  f"unknown_fa={b['false_accepts_other']}/{b['control_total']}",
                  {w: f"{m['correct']}/{m['videos']}" for w, m in b["per_word"].items()})
