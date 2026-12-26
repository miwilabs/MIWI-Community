# Working together

Use a fork if you do not have write access. Keep one change per branch. For example, one collaborator can own the shot timeline while the other tests project memory.

1. Update main with `git pull --ff-only` and create a branch with `git switch -c feature/shot-undo`.
2. Write one failing example with synthetic data. Explain what must stay unchanged.
3. Make the smallest change. Run both commands in the README. For model changes record checkpoint hashes, exact hardware, seeds, fixed inputs, failures and resource use.
4. Stage only named source and test paths. Inspect `git diff --cached`. Never stage local profiles, user media, model downloads, secrets, generated files or private logs. Review any dependency licenses.
5. Push your branch to your fork and open a draft pull request. Ask the other person to replay the example independently and check rollback before merging.

Submit only work you may distribute under this repository's license. No production services or private machines are required. Use synthetic reproduction steps in public issues. Report sensitive problems privately to the maintainer.
