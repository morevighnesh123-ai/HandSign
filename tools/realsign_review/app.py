"""Run the local RealSign manual review application with Streamlit."""

import csv
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import streamlit as st
from streamlit.errors import StreamlitAPIException

from tools.realsign_review.review import (
    DECISIONS, LETTERS, accepted_candidates_csv, build_extension_plan, load_decisions, read_member, save_decision,
)

PROJECT = Path(__file__).resolve().parents[2]
INVESTIGATION = PROJECT / "reports/dataset_compatibility_audit/realsign_archive_investigation"
ARCHIVE = PROJECT / "dataset/raw/online/other/realsign/Dataset.zip"
MANIFEST = INVESTIGATION / "prepared_v1/realsign_reviewed_manifest.csv"
BASELINE = INVESTIGATION / "review/realsign_review_decisions.csv"
REVIEWS = INVESTIGATION / "review/realsign_review_extension_decisions.csv"


@st.cache_resource(show_spinner=False)
def _review_plan(manifest: Path, baseline: Path, file_versions: tuple[int, ...]):
    return build_extension_plan(manifest, baseline)


def run_app(
    archive: Path = ARCHIVE, manifest: Path = MANIFEST, review_path: Path = REVIEWS, *, baseline_path: Path = BASELINE,
) -> None:
    st.set_page_config(page_title="RealSign Review", layout="wide")
    st.title("RealSign alphabet review")
    try:
        if review_path.resolve() in {path.resolve() for path in (archive, manifest, baseline_path)}:
            raise ValueError("Choose a separate path for new decisions.")
        versions = tuple(value for path in (manifest, baseline_path)
                         for stat in (path.stat(),) for value in (stat.st_mtime_ns, stat.st_size))
        plan = _review_plan(manifest, baseline_path, versions)
        new_decisions = load_decisions(review_path, plan.candidates)
        decisions = plan.baseline | new_decisions
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Could not start the review. {error}")
        return

    if last_saved := st.session_state.pop("last_saved", None):
        st.success(f"Saved {last_saved}.")
    outcomes = {key: Counter() for key in LETTERS}
    for row in decisions.values():
        outcomes[row.assigned_label][row.decision] += 1
    totals = {key: counts.total() - counts["Skip"] for key, counts in outcomes.items()}
    if any(count > plan.target_per_letter for count in totals.values()):
        st.error("The decision files exceed the review target for one or more letters.")
        return
    reviewed = sum(totals.values())
    target = plan.target_per_letter * len(LETTERS)
    accepted = sum(counts["Correct"] for counts in outcomes.values())
    skipped = sum(counts["Skip"] for counts in outcomes.values())
    st.progress(reviewed / target, text=f"{reviewed:,} / {target:,} reviewed")
    st.caption(f"{accepted:,} accepted for development · {skipped:,} skipped")
    letter = st.selectbox("Filter by letter", ("All letters", *LETTERS))

    with st.expander("Progress by letter"):
        st.dataframe([{"Letter": key, "Reviewed": totals[key], "Target": plan.target_per_letter,
                       **{action: outcomes[key][action] for action in DECISIONS}} for key in LETTERS],
                     hide_index=True, width="stretch")
        st.download_button("Download accepted candidates", accepted_candidates_csv(decisions),
                           file_name="realsign_accepted_candidates.csv", mime="text/csv", on_click="ignore")

    if reviewed == target:
        st.info("Review complete.")
        return
    if letter != "All letters" and totals[letter] == plan.target_per_letter:
        st.info(f"All {plan.target_per_letter} reviews for {letter} are complete.")
        return
    sample = next((item for item in plan.candidates
                   if totals[item.label] < plan.target_per_letter and item.sha256 not in new_decisions
                   and (letter == "All letters" or item.label == letter)), None)
    if sample is None:
        st.warning("No remaining samples match this filter.")
        return

    image_column, review_column = st.columns([3, 2])
    with review_column:
        st.header(f"Assigned letter {sample.label}")
        st.caption(f"{totals[sample.label]} / {plan.target_per_letter} reviewed for {sample.label}")
        st.code(sample.archive_member, language=None)
        with st.form(f"review_{sample.sha256}"):
            notes = st.text_area("Notes", placeholder="Optional")
            buttons = st.columns(2)
            clicked = [
                action for index, action in enumerate(DECISIONS)
                if buttons[index % len(buttons)].form_submit_button(action, width="stretch")
            ]
        if clicked:
            try:
                save_decision(review_path, plan.candidates, sample, clicked[0], notes,
                              remaining_at_start=plan.remaining_at_start(sample.label))
            except (OSError, ValueError, csv.Error) as error:
                st.error(f"Could not save the decision. {error}")
            else:
                st.session_state["last_saved"] = f"{sample.label} as {clicked[0]}"
                st.rerun()
    with image_column:
        try:
            st.image(read_member(archive, sample), width="stretch")
        except (OSError, ValueError, BadZipFile, StreamlitAPIException) as error:
            st.error(f"Could not display this sample. {error}")


if __name__ == "__main__":
    run_app()
