# Release record

Copy this checklist into the release record for one full git commit SHA.
Restart it if HEAD changes.

- [ ] Record git rev-parse HEAD and check that git status --porcelain is empty.
- [ ] Run brokkr check including text rules and Lua contract tests.
- [ ] Complete reference/whisper-cpu.md.
- [ ] Record the successful Release check URL and compare its head SHA with the recorded SHA.
- [ ] Run BROKKR_CARGO=1 cargo publish -p roest-whisper -p roest -p roest-dictation --dry-run.
- [ ] Check cleanliness and HEAD again before publishing. Tag the recorded SHA and verify the tag resolves to it.
