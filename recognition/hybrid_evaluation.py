"""Train static_numbers_v1 (0-9) and run fair hand-only vs hybrid & 4-state evaluations."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from config.settings import HAND_MODEL_PATH
from dataset.manifest import file_digest
from dataset.word_expanded_catalog import (
    BODY_V3_WORDS,
    EXPANDED_V2_DATASET,
    HOLISTIC_V2_CACHE,
    V3_LABEL_PROMOTIONS,
)
from dataset.word_holistic import HOLISTIC_CACHE
from dataset.word_import import DEFAULT_WORD_DATASET, load_entries
from dataset.word_sources import BODY_V2_WORDS, DEFAULT_PROMOTIONS
from hand_features import FeatureExtractor
from hand_tracking.holistic import HolisticTracker
from recognition.alphabet_data import DEFAULT_ARCHIVE, DEFAULT_CACHE, DEFAULT_DATASET, load_features, load_realsign
from recognition.alphabet_training import CLASSES as ALPHA_CLASSES, _mirror_single_hand_features
from recognition.classifier import StaticClassifier
from recognition.confidence_state import (
    DEFAULT_DYNAMIC_JZ_PROFILE,
    DEFAULT_NUMBER_PROFILE,
    DEFAULT_STATIC_ALPHABET_PROFILE,
    DEFAULT_WORD_PROFILE,
    RecognitionState,
    classify_confidence_state,
    distance_to_confidence,
)
from recognition.dynamic_jz import DEFAULT_MODEL as DYNAMIC_MODEL_PATH
from recognition.dynamic_training import DEFAULT_ISLAN_DYNAMIC, _extract_islan_segments
from recognition.hybrid_features import (
    HYBRID_BODY_COLUMNS,
    HYBRID_FACE_COLUMNS,
    extract_hybrid_observation,
)
from recognition.live_models import ALPHABET_MIN_MODEL_SCORE, ALPHABET_SCORE_FLOORS, OVERLAPPING_LETTERS
from recognition.static_features import TWO_HAND_COLUMNS, read_feature_rows
from recognition.training import DEFAULT_SEED, _groups, _near_pairs, write_static_model
from recognition.word_body_model import BodyAwareWordModel, DEFAULT_BODY_V2_MODEL, DEFAULT_BODY_V3_MODEL
from recognition.word_body_training import (
    EXPANDED_DATASET,
    _body_partitions,
    _extract_trial,
    _replay_live_stream,
)
from utils.artifacts import staged_output

DIGIT_CLASSES = tuple(str(d) for d in range(10))
RAW_NUMBERS_DIR = Path("dataset/raw/static-numbers")
PROCESSED_NUMBERS_DIR = Path("dataset/processed/static_numbers")
NUMBERS_MODEL_DIR = Path("model/trained/static_numbers_v1")
HYBRID_REPORT_PATH = Path("reports/hybrid_evaluation_report.json")


def _four_state_summary(decisions_and_truth: list[tuple[object, str, bool]]) -> dict:
    """Summarize 4-state accuracy, coverage, FAR, and unknown rejection.

    Each tuple is `(ConfidenceDecision, ground_truth_label, is_oov_control)`.
    """
    total = len(decisions_and_truth)
    in_vocab = [(d, y) for d, y, is_oov in decisions_and_truth if not is_oov]
    oov = [(d, y) for d, y, is_oov in decisions_and_truth if is_oov]

    conf_in = [(d, y) for d, y in in_vocab if d.state is RecognitionState.CONFIRMED]
    tent_in = [(d, y) for d, y in in_vocab if d.state is RecognitionState.TENTATIVE]
    unc_in = [(d, y) for d, y in in_vocab if d.state is RecognitionState.UNCERTAIN]
    unk_in = [(d, y) for d, y in in_vocab if d.state is RecognitionState.UNKNOWN]

    conf_acc = sum(d.label == y for d, y in conf_in) / len(conf_in) if conf_in else None
    tent_acc = sum(d.candidate == y for d, y in tent_in) / len(tent_in) if tent_in else None
    comb_in = conf_in + tent_in
    comb_acc = sum(d.candidate == y for d, y in comb_in) / len(comb_in) if comb_in else None

    oov_confirmed = sum(d.state is RecognitionState.CONFIRMED for d, _ in oov)
    oov_tentative = sum(d.state is RecognitionState.TENTATIVE for d, _ in oov)
    oov_rejected = sum(d.state in (RecognitionState.UNKNOWN, RecognitionState.UNCERTAIN) for d, _ in oov)
    n_iv = max(1, len(in_vocab))
    n_oov = max(1, len(oov))

    return {
        "total_samples": total,
        "in_vocab_samples": len(in_vocab),
        "oov_samples": len(oov),
        "counts_in_vocab": {
            "CONFIRMED": len(conf_in),
            "TENTATIVE": len(tent_in),
            "UNCERTAIN": len(unc_in),
            "UNKNOWN": len(unk_in),
        },
        "confirmed_coverage": len(conf_in) / n_iv,
        "confirmed_accuracy": conf_acc,
        "tentative_coverage": len(tent_in) / n_iv,
        "tentative_accuracy": tent_acc,
        "confirmed_plus_tentative_coverage": len(comb_in) / n_iv,
        "confirmed_plus_tentative_accuracy": comb_acc,
        "missed_rate_in_vocab": (len(unc_in) + len(unk_in)) / n_iv,
        "unknown_sign_rejection_rate": (oov_rejected / len(oov)) if oov else None,
        "oov_false_acceptance_confirmed_rate": (oov_confirmed / len(oov)) if oov else None,
        "oov_false_tentative_rate": (oov_tentative / len(oov)) if oov else None,
    }


def train_and_evaluate_numbers(
    *,
    raw_dir: Path = RAW_NUMBERS_DIR,
    processed_dir: Path = PROCESSED_NUMBERS_DIR,
    output_dir: Path = NUMBERS_MODEL_DIR,
) -> dict:
    """Train static_numbers_v1 (0-9) and compare Hand-Only vs Hand+Body vs Hand+Body+Face."""
    rows_manifest = [
        json.loads(line)
        for line in (processed_dir / "manifests" / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    splits_doc = json.loads((processed_dir / "manifests" / "splits.json").read_text(encoding="utf-8"))
    records = {r["sample_id"]: r for r in rows_manifest}
    csv_rows = read_feature_rows(processed_dir / "static" / "features.csv", (1,))
    pairs = _near_pairs(records, splits_doc["near_duplicate_pairs"])
    groups_map = _groups(records, pairs)

    ids = [sid for sid in sorted(csv_rows) if sid in records and records[sid]["status"] == "accepted"]
    # Pad 140-col 1-hand features into 282-col TWO_HAND_COLUMNS for shared live/media inference.
    X_hand_140 = np.array([csv_rows[sid][1] for sid in ids], dtype=np.float32)
    X_hand = np.zeros((len(ids), len(TWO_HAND_COLUMNS)), dtype=np.float32)
    X_hand[:, :X_hand_140.shape[1]] = X_hand_140
    y = np.array([records[sid]["label"] for sid in ids])
    groups = np.array([groups_map[sid] for sid in ids])

    extractor = FeatureExtractor()
    body_vecs, face_vecs = [], []
    body_hits = face_hits = 0
    with HolisticTracker(static_images=True, verify_hashes=False) as ht:
        for idx, sid in enumerate(ids):
            bgr = cv2.imread(str(raw_dir / records[sid]["media_path"]))
            obs = ht.observe(bgr, idx * 10)
            h, w = bgr.shape[:2]
            ff = extractor.extract(obs.hands, frame_width=w, frame_height=h, timestamp_ms=idx * 10)
            hy = extract_hybrid_observation(ff, obs.hands, face=obs.face, upper_body=obs.upper_body, aspect=h / w)
            body_hits += hy.body is not None
            face_hits += hy.face is not None
            body_vecs.append(hy.vector_for(HYBRID_BODY_COLUMNS, fill_missing=True))
            face_vecs.append(hy.vector_for(HYBRID_FACE_COLUMNS, fill_missing=True))

    X_body = np.asarray(body_vecs, dtype=np.float32)
    X_face = np.asarray(face_vecs, dtype=np.float32)
    X_hb = np.hstack([X_hand, X_body])
    X_hbf = np.hstack([X_hand, X_body, X_face])

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=DEFAULT_SEED)
    folds = list(skf.split(X_hand, y, groups))

    def _run_cv(X_mat: np.ndarray) -> dict:
        oof_prob = np.zeros((len(y), len(DIGIT_CLASSES)), dtype=float)
        oof_pred = np.empty(len(y), dtype="<U2")
        for tr, te in folds:
            m_tr = X_mat[tr].copy()
            m_tr[:, :len(TWO_HAND_COLUMNS)] = _mirror_single_hand_features(m_tr[:, :len(TWO_HAND_COLUMNS)])
            Xtr_aug = np.vstack([X_mat[tr], m_tr])
            ytr_aug = np.concatenate([y[tr], y[tr]])
            clf = ExtraTreesClassifier(
                n_estimators=160,
                max_depth=None,
                min_samples_leaf=1,
                max_features="sqrt",
                class_weight="balanced",
                random_state=DEFAULT_SEED,
                n_jobs=4,
            ).fit(Xtr_aug, np.searchsorted(DIGIT_CLASSES, ytr_aug))
            probs = clf.predict_proba(X_mat[te])
            oof_prob[te] = probs
            oof_pred[te] = np.asarray(DIGIT_CLASSES)[probs.argmax(axis=1)]
        rep = classification_report(y, oof_pred, labels=DIGIT_CLASSES, output_dict=True, zero_division=0)
        return {
            "accuracy": float(accuracy_score(y, oof_pred)),
            "macro_f1": float(f1_score(y, oof_pred, labels=DIGIT_CLASSES, average="macro", zero_division=0)),
            "per_class": {c: rep[c] for c in DIGIT_CLASSES},
            "confusion_labels": list(DIGIT_CLASSES),
            "confusion_matrix": confusion_matrix(y, oof_pred, labels=DIGIT_CLASSES).tolist(),
            "_probs": oof_prob,
        }

    res_hand = _run_cv(X_hand)
    res_hb = _run_cv(X_hb)
    res_hbf = _run_cv(X_hbf)

    # Fit final 10-digit static_numbers_v1 (Hand-Only 282-col ExtraTrees so zero face framing bias and full live/media compat)
    mirror_all = _mirror_single_hand_features(X_hand)
    X_full = np.vstack([X_hand, mirror_all])
    y_full = np.concatenate([y, y])
    final_forest = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced",
        random_state=DEFAULT_SEED,
        n_jobs=4,
    ).fit(X_full, np.searchsorted(DIGIT_CLASSES, y_full))

    # Measure OOV rejection of RealSign alphabet controls under 4-state DEFAULT_NUMBER_PROFILE
    oov_cache = np.load(DEFAULT_CACHE / "validation" / "features.npz")
    oov_ok = oov_cache["geometry"][oov_cache["statuses"] == "ok"][:260]
    decisions_and_truth = []
    for idx, prob_vec in enumerate(res_hand["_probs"]):
        prob_dict = {c: float(p) for c, p in zip(DIGIT_CLASSES, prob_vec, strict=True)}
        dec = classify_confidence_state(prob_dict, profile=DEFAULT_NUMBER_PROFILE)
        decisions_and_truth.append((dec, str(y[idx]), False))

    if (output_dir / "evaluation.json").is_file():
        loaded = StaticClassifier.load(output_dir)
        for row in oov_ok:
            vote = loaded.predict(loaded.columns, row)
            dec = classify_confidence_state(vote.probabilities, profile=DEFAULT_NUMBER_PROFILE)
            decisions_and_truth.append((dec, "OOV_ALPHA", True))
        eval_doc = {
            "model_version": "static_numbers_v1",
            "classes": list(DIGIT_CLASSES),
            "total_usable": len(ids),
            "unique_groups": int(len(set(groups))),
            "holistic_coverage": {"body_detected": body_hits, "face_detected": face_hits, "total": len(ids)},
            "hand_only": {k: v for k, v in res_hand.items() if k != "_probs"},
            "hand_plus_body": {k: v for k, v in res_hb.items() if k != "_probs"},
            "hand_plus_body_plus_face": {k: v for k, v in res_hbf.items() if k != "_probs"},
            "four_state_oof_and_oov": _four_state_summary(decisions_and_truth),
        }
        (output_dir / "evaluation.json").write_text(
            json.dumps(eval_doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return eval_doc
    if not output_dir.exists():
        metadata = {
            "model_version": "static_numbers_v1",
            "classes": list(DIGIT_CLASSES),
            "source": "Multimodal v2 (Hambir et al. 2026, DOI 10.17632/2tj6c7pzfk.2, CC-BY-4.0)",
            "samples_per_class": dict(sorted(Counter(y.tolist()).items())),
            "mirrored_augmented_samples": int(len(X_full)),
            "group_count": int(len(set(groups))),
            "near_duplicate_pairs": len(pairs),
            "signer_independent": False,
        }
        with staged_output(output_dir) as staged:
            _, ver_idx = np.unique(y, return_index=True)
            loaded = write_static_model(
                staged, final_forest, DIGIT_CLASSES, (1, 2), metadata, X_hand[ver_idx], compact=True,
            )
            for row in oov_ok:
                vote = loaded.predict(loaded.columns, row)
                dec = classify_confidence_state(vote.probabilities, profile=DEFAULT_NUMBER_PROFILE)
                decisions_and_truth.append((dec, "OOV_ALPHA", True))
            eval_doc = {
                "model_version": "static_numbers_v1",
                "classes": list(DIGIT_CLASSES),
                "total_usable": len(ids),
                "unique_groups": int(len(set(groups))),
                "holistic_coverage": {"body_detected": body_hits, "face_detected": face_hits, "total": len(ids)},
                "hand_only": {k: v for k, v in res_hand.items() if k != "_probs"},
                "hand_plus_body": {k: v for k, v in res_hb.items() if k != "_probs"},
                "hand_plus_body_plus_face": {k: v for k, v in res_hbf.items() if k != "_probs"},
                "four_state_oof_and_oov": _four_state_summary(decisions_and_truth),
            }
            (staged / "evaluation.json").write_text(
                json.dumps(eval_doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            return eval_doc
    else:
        loaded = StaticClassifier.load(output_dir)
        for row in oov_ok:
            vote = loaded.predict(loaded.columns, row)
            dec = classify_confidence_state(vote.probabilities, profile=DEFAULT_NUMBER_PROFILE)
            decisions_and_truth.append((dec, "OOV_ALPHA", True))
        return {
            "model_version": "static_numbers_v1",
            "total_usable": len(ids),
            "holistic_coverage": {"body_detected": body_hits, "face_detected": face_hits, "total": len(ids)},
            "hand_only": {k: v for k, v in res_hand.items() if k != "_probs"},
            "hand_plus_body": {k: v for k, v in res_hb.items() if k != "_probs"},
            "hand_plus_body_plus_face": {k: v for k, v in res_hbf.items() if k != "_probs"},
            "four_state_oof_and_oov": _four_state_summary(decisions_and_truth),
        }


def evaluate_alphabet_and_jz() -> dict:
    """Evaluate static_alphabet_v2 (+ OOV digit rejection) & dynamic_jz_v1 under 4-state confidence."""
    data = load_realsign(DEFAULT_DATASET, DEFAULT_ARCHIVE)
    test_cache = np.load(DEFAULT_CACHE / "testing" / "features.npz")
    ok = test_cache["statuses"] == "ok"
    X_test = test_cache["geometry"][ok]
    y_test = np.array([s.label for s, flag in zip(data.partitions["testing"], ok, strict=True) if flag])

    alpha_clf = StaticClassifier.load(Path("model/trained/static_alphabet_v2"))
    rows = []
    t0 = perf_counter()
    for row, label in zip(X_test, y_test, strict=True):
        vote = alpha_clf.predict(alpha_clf.columns, row)
        floor = ALPHABET_SCORE_FLOORS.get(vote.label, ALPHABET_MIN_MODEL_SCORE)
        dec = classify_confidence_state(vote.probabilities, profile=DEFAULT_STATIC_ALPHABET_PROFILE, confirm_override=floor)
        rows.append((dec, str(label), False))
    inf_ms_per_sample = (perf_counter() - t0) * 1000.0 / max(1, len(X_test))

    # Dynamic J/Z 4-state evaluation on held-out ISLAN Testing clips + non-alphabet ISL OTHER controls
    from recognition.dynamic_jz import DynamicModel
    from recognition.dynamic_training import _PUBLIC_SPLITS, _segment_word_sequence

    dyn_model = DynamicModel.load(DYNAMIC_MODEL_PATH)
    manifest = [
        json.loads(l)
        for l in (DEFAULT_ISLAN_DYNAMIC / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    test_signers = _PUBLIC_SPLITS["testing"]
    test_dyn = [r for r in manifest if r.get("signer_id") in test_signers and r.get("landmarks")]
    dyn_eval_items: list[tuple[str, tuple]] = []
    for sample in test_dyn:
        lm = DEFAULT_ISLAN_DYNAMIC / "technical" / sample["landmarks"]
        dyn_eval_items.append((sample["label"], _extract_islan_segments(sample, lm)))
        dyn_eval_items.append(("OTHER", _extract_islan_segments(sample, lm, fraction=0.55)))

    from recognition.word_expanded_training import _partitions

    word_parts, *_ = _partitions(EXPANDED_DATASET, Path("dataset/processed/words_online_v1"), True)
    for entry, _ in word_parts["testing"]:
        segs = _segment_word_sequence(entry, EXPANDED_DATASET)
        if segs:
            dyn_eval_items.append(("OTHER", (max(segs, key=lambda m: m.frames),)))

    dyn_rows = []
    for truth_label, motions in dyn_eval_items:
        if not motions:
            dec = classify_confidence_state(None, profile=DEFAULT_DYNAMIC_JZ_PROFILE, hard_rejection="no_motion")
            dyn_rows.append((dec, truth_label, truth_label == "OTHER"))
            continue
        md = dyn_model.predict(motions[0])
        conf, margin = distance_to_confidence(md.distance, dyn_model.max_distance, md.runner_up_distance)
        r_conf = max(0.0, conf - margin) if md.runner_up else 0.0
        probs = {md.candidate: conf} if md.candidate else None
        if md.runner_up and probs is not None:
            probs[md.runner_up] = r_conf
        dec = classify_confidence_state(
            probs,
            profile=DEFAULT_DYNAMIC_JZ_PROFILE,
            hard_rejection=None if md.reason == "recognized" else md.reason,
        )
        dyn_rows.append((dec, truth_label, truth_label == "OTHER"))

    return {
        "static_alphabet_v2": {
            "inference_ms_per_frame": round(inf_ms_per_sample, 4),
            "four_state_testing": _four_state_summary(rows),
        },
        "dynamic_jz_v1": {
            "four_state_testing": _four_state_summary(dyn_rows),
        },
    }


def _ablate_word_model(model: BodyAwareWordModel, keep: tuple[str, ...]) -> BodyAwareWordModel:
    return BodyAwareWordModel(
        labels=model.labels,
        hand_active_expert=model.hand_active_expert,
        hand_pair_expert=model.hand_pair_expert if "hand_pair" in keep else None,
        face_expert=model.face_expert if "face" in keep else None,
        body_expert=model.body_expert if "body" in keep else None,
        min_confidence=model.min_confidence,
        max_ood=model.max_ood,
        default_min_confidence=model.default_min_confidence,
        default_max_ood=model.default_max_ood,
        word_margin=model.word_margin,
        other_margin=model.other_margin,
        min_duration_ms=model.min_duration_ms,
        min_excursion_palm=model.min_excursion_palm,
    )


def _eval_word_variant(model: BodyAwareWordModel, trials: list[dict], *, stream: bool) -> dict:
    from recognition.word_recognition import WordSegmenter, BODY_AWARE_WORD_PROFILE
    from recognition.word_body_training import _cached_features

    target_set = set(model.labels)
    rows = []
    correct_raw = 0
    for t in trials:
        truth = t["label"]
        is_oov = truth == "OTHER"
        dec_list = []
        if stream:
            seg = WordSegmenter(profile=BODY_AWARE_WORD_PROFILE, end_hold=True)
            for ts, hands, _f, _b, valid in t["rows"]:
                clip = seg.update(ts, hands, aspect=t["aspect"], valid=valid)
                if clip is not None:
                    feat = _cached_features(t, clip.start_ms, clip.end_ms)
                    dec = model.predict_features(feat)
                    if dec.label is not None and seg.boundary == "held_after_motion":
                        seg.confirm_end_hold()
                    dec_list.append(dec)
        else:
            if t["isolated_features"] is not None:
                dec_list.append(model.predict_features(t["isolated_features"]))

        if not dec_list:
            cdec = classify_confidence_state(None, profile=DEFAULT_WORD_PROFILE, hard_rejection="word_incomplete")
            pred_word = "OTHER"
        else:
            best_dec = dec_list[0]
            pred_word = best_dec.label or "OTHER"
            probs = {}
            if best_dec.channel_probs and best_dec.candidate:
                # Reconstruct fused class probability estimate around top candidates cleanly
                cand = best_dec.candidate
                c = best_dec.confidence or 0.0
                r = best_dec.runner_up
                r_c = max(0.0, 1.0 - best_dec.runner_up_distance) if best_dec.runner_up_distance is not None else 0.0
                probs[cand] = c
                if r:
                    probs[r] = min(c, r_c)
            elif best_dec.candidate and best_dec.confidence is not None:
                probs[best_dec.candidate] = best_dec.confidence
            hard_rej = None
            if best_dec.reason == "word_control_match":
                hard_rej = "word_control_match"
            elif best_dec.reason in ("word_ambiguous", "word_modality_disagreement"):
                hard_rej = "ambiguous_model_vote"
            elif best_dec.reason != "recognized":
                hard_rej = best_dec.reason
            floor = model.min_confidence.get(best_dec.candidate, model.default_min_confidence) if best_dec.candidate else 0.55
            ood_ceil = model.max_ood.get(best_dec.candidate, model.default_max_ood) if best_dec.candidate else 2.8
            ood_val = best_dec.ood_distance or 0.0
            ood_rej = ood_val > ood_ceil * 1.25
            ood_near = ood_val > ood_ceil and not ood_rej
            cdec = classify_confidence_state(
                probs,
                profile=DEFAULT_WORD_PROFILE,
                confirm_override=floor,
                hard_rejection=hard_rej,
                ood_rejected=ood_rej,
                ood_near_miss=ood_near,
            )
        if pred_word == truth:
            correct_raw += 1
        rows.append((cdec, truth, is_oov))
    return {
        "raw_binary_accuracy": correct_raw / max(1, len(trials)),
        "four_state": _four_state_summary(rows),
    }


def evaluate_word_models() -> dict:
    """Compare Hand-Only vs Hand+Body vs Hand+Body+Face on identical held-out testing videos."""
    report = {}
    configs = (
        ("word_signs_body_v2", DEFAULT_BODY_V2_MODEL, EXPANDED_DATASET, Path("dataset/processed/words_online_v1"), HOLISTIC_CACHE, BODY_V2_WORDS, DEFAULT_PROMOTIONS),
        ("word_signs_body_v3", DEFAULT_BODY_V3_MODEL, EXPANDED_V2_DATASET, EXPANDED_DATASET, HOLISTIC_V2_CACHE, BODY_V3_WORDS, V3_LABEL_PROMOTIONS),
    )
    for name, model_dir, dataset_dir, parent_dir, hol_dir, target_words, promotions in configs:
        model = BodyAwareWordModel.load(model_dir)
        parts, _, _, _ = _body_partitions(dataset_dir, parent_dir, True, target_words, promotions)
        test_entries = parts["testing"]
        test_trials = [
            _extract_trial(
                entry, review, dataset_dir, hol_dir,
                include_replay=False, target_words=target_words, label_promotions=promotions,
            )
            for entry, review in test_entries
        ]
        variants = {}
        for vname, keep in (
            ("hand_only", ("hand_pair",)),
            ("hand_plus_body", ("hand_pair", "body")),
            ("hand_plus_body_plus_face", ("hand_pair", "body", "face")),
        ):
            ablated = _ablate_word_model(model, keep)
            variants[vname] = {
                "isolated": _eval_word_variant(ablated, test_trials, stream=False),
                "live_replay": _eval_word_variant(ablated, test_trials, stream=True),
            }
        report[name] = {
            "vocabulary_size": len(target_words),
            "testing_clips": len(test_trials),
            "variants": variants,
        }
    return report


def run_all_evaluations(save_path: Path = HYBRID_REPORT_PATH) -> dict:
    nums = train_and_evaluate_numbers()
    alpha = evaluate_alphabet_and_jz()
    words = evaluate_word_models()
    out = {
        "numbers_0_9": nums,
        "alphabet_and_jz": alpha,
        "word_mode": words,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_all_evaluations()
    print(json.dumps({
        "numbers_hand_only": {k: res["numbers_0_9"]["hand_only"][k] for k in ("accuracy", "macro_f1")},
        "numbers_hand_body": {k: res["numbers_0_9"]["hand_plus_body"][k] for k in ("accuracy", "macro_f1")},
        "numbers_hand_body_face": {k: res["numbers_0_9"]["hand_plus_body_plus_face"][k] for k in ("accuracy", "macro_f1")},
        "numbers_4state": res["numbers_0_9"]["four_state_oof_and_oov"],
        "alphabet_4state": res["alphabet_and_jz"]["static_alphabet_v2"],
        "dynamic_jz_4state": res["alphabet_and_jz"]["dynamic_jz_v1"],
        "word_v2": {k: {s: v[s]["four_state"] for s in ("isolated", "live_replay")} for k, v in res["word_mode"]["word_signs_body_v2"]["variants"].items()},
        "word_v3": {k: {s: v[s]["four_state"] for s in ("isolated", "live_replay")} for k, v in res["word_mode"]["word_signs_body_v3"]["variants"].items()},
    }, indent=2))
