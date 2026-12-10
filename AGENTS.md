## Automatic GitHub Backup

After completing every development task:

1. Review all modified, added, and deleted files using Git.
2. Run relevant tests and checks.
3. Review the changes to ensure no secrets, API keys, credentials, virtual environments, raw datasets, temporary files, or unnecessary large files are included.
4. Stage only the relevant project changes.
5. Create a descriptive Git commit.
6. Push the commit to the configured remote repository on the current branch.
7. Verify that the push succeeded.

Rules:

- Do this automatically after every completed development task without waiting for me to ask.
- Never commit unfinished or untested changes.
- Never force-push.
- Never amend or rewrite previous commits unless I explicitly request it.
- Never delete or overwrite existing Git history.
- Never change the remote repository URL or GitHub account.
- If tests fail, Git authentication fails, or a push is rejected, stop and explain the problem.
- Do not bypass Git safety checks.
- If there are unrelated pre-existing changes, do not include them in the commit.
- Report the commit hash and push result after each completed task.
