# RealSign review

Run from the HandSign project folder in PowerShell. Install the app requirements in the existing virtual environment if Streamlit is missing.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\tools\realsign_review\requirements.txt
.\.venv\Scripts\python.exe -B -m streamlit run .\tools\realsign_review\app.py --server.address 127.0.0.1
```

The app resumes with the first 260 decisions and aims for 50 judged images per letter, or 1,300 total. The next 40 per letter come from a deterministic queue that favors publisher splits with fewer reviews. Publisher split names are used for review coverage. The letter filter and progress table show how many judgments each letter still needs.

Compare the displayed pose with the intended ISL letter. Choose **Correct**, **Questionable**, **Incorrect**, or **Skip**. Add optional notes before clicking a button. All four actions are recorded immediately. A skip is logged and replaced by the next unseen sample. Open the app again to resume. **Progress by letter → Download accepted candidates** exports only images marked Correct across both rounds. [ISLRTC alphabet chart](https://cdnbbsr.s3waas.gov.in/s3f7e2b2b75b04175610e5a00c1e221ebb/uploads/2025/06/202506021220778202.pdf)

New judgments are saved to `review/realsign_review_extension_decisions.csv` with their archive path, SHA-256, original label, notes and UTC time. The app reads one image at a time from the ZIP. The original decision CSV and reviewed manifest provide the starting state. [Review files](../../reports/dataset_compatibility_audit/realsign_archive_investigation/review/)
