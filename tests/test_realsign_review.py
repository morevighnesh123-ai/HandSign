import csv
import hashlib
import io
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools.realsign_review.review import (
    DECISIONS, LETTERS, PUBLISHER_SPLITS, REVIEW_TARGET, Sample, accepted_candidates_csv, build_extension_plan,
    load_decisions, read_member, save_decision, select_samples,
)

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT / "dataset/raw/online/other/realsign/Dataset.zip"
MANIFEST = (
    PROJECT / "reports/dataset_compatibility_audit/realsign_archive_investigation"
    / "prepared_v1/realsign_deduplicated_manifest.csv"
)
REVIEWED_MANIFEST = MANIFEST.with_name("realsign_reviewed_manifest.csv")
BASELINE = MANIFEST.parents[1] / "review/realsign_review_decisions.csv"


def write_manifest(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("archive_member", "sha256", "label", "bytes", "selected_representative"))
        writer.writerows(records)


def test_sampling_is_unique_balanced_and_independent_of_row_order(tmp_path):
    records = [
        (f"Training/{label}/{index}.jpg", hashlib.sha256(f"{label}/{index}".encode()).hexdigest(),
         label, 200, "true")
        for label in LETTERS for index in range(12)
    ]
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, records)
    selected = select_samples(manifest)
    assert Counter(sample.label for sample in selected) == dict.fromkeys(LETTERS, 10)
    assert len({sample.sha256 for sample in selected}) == len(selected) == 260
    write_manifest(manifest, reversed(records))
    assert select_samples(manifest) == selected
    assert select_samples(manifest, seed=53) != selected


def test_manifest_rejects_duplicate_hashes_across_original_splits(tmp_path):
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, [
        ("Training/A/1.jpg", "a" * 64, "A", 10, "true"),
        ("Testing/A/2.jpg", "a" * 64, "A", 10, "true"),
    ])
    with pytest.raises(ValueError, match="Repeated sample"):
        select_samples(manifest)


def test_read_member_checks_path_size_and_digest_without_extracting(tmp_path):
    archive = tmp_path / "original.zip"
    payload = b"example bytes"
    sample = Sample("Training/A/1.jpg", hashlib.sha256(payload).hexdigest(), "A", len(payload))
    with ZipFile(archive, "w") as source:
        source.writestr(sample.archive_member, payload)
    original = archive.read_bytes()
    assert read_member(archive, sample) == payload
    cases = [
        (Sample("Testing/A/1.jpg", sample.sha256, "A", len(payload)), "missing"),
        (Sample(sample.archive_member, sample.sha256, "A", len(payload) + 1), "size"),
        (Sample(sample.archive_member, "0" * 64, "A", len(payload)), "SHA-256"),
    ]
    for invalid, message in cases:
        with pytest.raises(ValueError, match=message):
            read_member(archive, invalid)
    assert archive.read_bytes() == original
    assert list(tmp_path.iterdir()) == [archive]


def test_csv_persists_notes_and_resumes_completed_samples(tmp_path):
    path = tmp_path / "review" / "decisions.csv"
    samples = tuple(Sample(f"Testing/A/{index}.jpg", str(index) * 64, "A", 100) for index in range(4))
    notes = 'two lines, with "quotes"\nतस्वीर'
    assert load_decisions(path, samples) == {}
    for sample, decision in zip(samples, DECISIONS, strict=True):
        save_decision(path, samples, sample, decision, notes)
        saved = load_decisions(path, samples)
        assert saved[sample.sha256].notes == notes
        assert saved[sample.sha256].decision == decision
        assert saved[sample.sha256].assigned_label == "A"
    original = path.read_bytes()
    assert list(load_decisions(path, samples)) == [sample.sha256 for sample in samples]
    with pytest.raises(ValueError, match="already has a saved decision"):
        save_decision(path, samples, samples[0], "Incorrect", "second review")
    assert path.read_bytes() == original


def test_concurrent_saves_preserve_both_decisions(tmp_path):
    path = tmp_path / "decisions.csv"
    samples = (Sample("Training/A/1.jpg", "a" * 64, "A", 100),
               Sample("Training/B/1.jpg", "b" * 64, "B", 100))
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(save_decision, path, samples, sample, "Correct", "") for sample in samples]
        for future in futures:
            future.result()
    assert set(load_decisions(path, samples)) == {sample.sha256 for sample in samples}


@pytest.fixture
def extension_inputs(tmp_path):
    manifest, baseline = tmp_path / "reviewed.csv", tmp_path / "baseline.csv"
    samples = tuple(
        Sample(member, hashlib.sha256(member.encode()).hexdigest(), letter, 100)
        for letter in LETTERS for split in PUBLISHER_SPLITS for number in range(5)
        for member in (f"{split}/{letter}/{number}.jpg",)
    )
    decisions = dict(zip(samples[:3], ("Correct", "Questionable", "Incorrect"), strict=True))
    for sample, decision in decisions.items():
        save_decision(baseline, samples, sample, decision, "original")

    def write(order):
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("archive_member", "sha256", "label", "bytes", "selected_representative",
                             "publisher_split", "manual_review_status"))
            for sample in order:
                writer.writerow((sample.archive_member, sample.sha256, sample.label, sample.size, "true",
                                 sample.publisher_split, decisions.get(sample, "NotReviewed")))

    write(samples)
    return manifest, baseline, samples, write


def test_extension_balances_missing_splits_and_preserves_queue_across_row_order(extension_inputs):
    manifest, baseline, samples, write = extension_inputs
    plan = build_extension_plan(manifest, baseline, target=6)
    first_a = plan.candidates[:plan.remaining_at_start("A")]
    assert plan.remaining_at_start("A") == 3
    assert [sample.publisher_split for sample in first_a] == ["Testing", "Validation", "Testing"]
    assert not {sample.sha256 for sample in plan.candidates} & plan.baseline.keys()
    assert len({sample.sha256 for sample in plan.candidates}) == len(plan.candidates)
    write(reversed(samples))
    assert build_extension_plan(manifest, baseline, target=6) == plan


def test_extension_refuses_conflicting_legacy_sources(extension_inputs):
    manifest, baseline, _, _ = extension_inputs
    content = baseline.read_text(encoding="utf-8-sig")
    baseline.write_text(content.replace("Questionable,", "Correct,"), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="original decision CSV disagree"):
        build_extension_plan(manifest, baseline, target=6)


def test_extension_keeps_originals_and_excludes_noncorrect_decisions(extension_inputs, tmp_path):
    manifest, baseline, samples, _ = extension_inputs
    originals = manifest.read_bytes(), baseline.read_bytes()
    plan = build_extension_plan(manifest, baseline, target=4)
    output = tmp_path / "extension.csv"
    first, second, third = plan.candidates[:3]
    options = {"remaining_at_start": plan.remaining_at_start("A")}
    with pytest.raises(ValueError, match="from the review plan"):
        save_decision(output, plan.candidates, samples[0], "Correct", "", **options)
    save_decision(output, plan.candidates, first, "Skip", "replacement needed", **options)
    save_decision(output, plan.candidates, second, "Correct", "new review", **options)
    contents = output.read_bytes()
    with pytest.raises(ValueError, match="already has a saved decision"):
        save_decision(output, plan.candidates, second, "Incorrect", "", **options)
    with pytest.raises(ValueError, match="target for A has already been reached"):
        save_decision(output, plan.candidates, third, "Correct", "", **options)
    assert output.read_bytes() == contents
    assert originals == (manifest.read_bytes(), baseline.read_bytes())
    decisions = plan.baseline | load_decisions(output, plan.candidates)
    exported = list(csv.DictReader(io.StringIO(accepted_candidates_csv(decisions))))
    assert {row["sha256"] for row in exported} == {samples[0].sha256, second.sha256}
    assert {row["manual_review_status"] for row in exported} == {"Correct"}
    assert {row["evaluation_eligible"] for row in exported} == {"false"}


@pytest.fixture
def local_release():
    if not ARCHIVE.is_file() or not MANIFEST.is_file():
        pytest.skip("The RealSign release and prepared_v1 manifest are local artifacts.")
    return ARCHIVE, MANIFEST


def test_all_selected_members_exist_in_the_real_archive(local_release):
    archive, manifest = local_release
    plan = select_samples(manifest)
    assert len(plan) == 260
    with ZipFile(archive) as source:
        assert all(source.getinfo(sample.archive_member).file_size == sample.size for sample in plan)
    assert read_member(archive, plan[0])


def test_real_extension_schedules_40_new_members_per_letter(local_release):
    if not REVIEWED_MANIFEST.is_file() or not BASELINE.is_file():
        pytest.skip("The original reviews are local artifacts.")
    archive, _ = local_release
    plan = build_extension_plan(REVIEWED_MANIFEST, BASELINE)
    assert Counter(row.assigned_label for row in plan.baseline.values()) == dict.fromkeys(LETTERS, 10)
    by_letter = defaultdict(list)
    for sample in plan.candidates:
        by_letter[sample.label].append(sample)
    initial = [sample for label in LETTERS for sample in by_letter[label][:plan.remaining_at_start(label)]]
    assert Counter(sample.label for sample in initial) == dict.fromkeys(LETTERS, REVIEW_TARGET - 10)
    assert len({sample.sha256 for sample in initial}) == len(initial) == 1040
    assert not {sample.sha256 for sample in initial} & plan.baseline.keys()
    original_counts = Counter((row.assigned_label, row.archive_member.split("/", 1)[0])
                              for row in plan.baseline.values())
    split_counts = original_counts + Counter((sample.label, sample.publisher_split) for sample in initial)
    assert all(sorted(split_counts[label, split] for split in PUBLISHER_SPLITS) == [16, 17, 17] for label in LETTERS)
    with ZipFile(archive) as source:
        assert all(source.getinfo(sample.archive_member).file_size == sample.size for sample in initial)


def test_streamlit_review_flow_preserves_choices_across_sessions(local_release, tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    if not REVIEWED_MANIFEST.is_file() or not BASELINE.is_file():
        pytest.skip("The original reviews are local artifacts.")
    archive, _ = local_release
    path = tmp_path / "decisions.csv"
    script = (
        "from pathlib import Path\n"
        "from tools.realsign_review.app import run_app\n"
        f"run_app(Path({str(archive)!r}), Path({str(REVIEWED_MANIFEST)!r}), Path({str(path)!r}), "
        f"baseline_path=Path({str(BASELINE)!r}))\n"
    )
    plan = build_extension_plan(REVIEWED_MANIFEST, BASELINE)
    app = testing.AppTest.from_string(script, default_timeout=15).run()
    assert not app.exception and not app.error
    assert app.header[0].value == "Assigned letter A"
    assert app.code[0].value == plan.candidates[0].archive_member
    assert any(caption.value == "10 / 50 reviewed for A" for caption in app.caption)
    app.text_area[0].set_value("Recorded notes")
    next(button for button in app.button if button.label == "Correct").click().run()
    assert not app.exception and not app.error
    assert app.code[0].value == plan.candidates[1].archive_member
    assert app.text_area[0].value == ""
    app.selectbox[0].select("Z").run()
    assert app.header[0].value == "Assigned letter Z"
    skipped = app.code[0].value
    next(button for button in app.button if button.label == "Skip").click().run()
    assert not app.exception and not app.error
    assert app.code[0].value != skipped
    assert any(caption.value == "10 / 50 reviewed for Z" for caption in app.caption)
    resumed = testing.AppTest.from_string(script, default_timeout=15).run()
    assert not resumed.exception and resumed.code[0].value == plan.candidates[1].archive_member
    saved = load_decisions(path, plan.candidates)
    assert [(row.assigned_label, row.decision, row.notes) for row in saved.values()] == [
        ("A", "Correct", "Recorded notes"), ("Z", "Skip", ""),
    ]
