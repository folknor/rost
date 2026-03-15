# Røst v2 — TODO

## Open

- [ ] **Permission hooks** — Claude Code invokes hooks on permission prompts. Options: (a) voice-based approve/deny (needs separate mic/STT in hook process, conflicts with main audio capture), (b) phone approval (already scaffolded in `dd2da2c`), (c) notification sound + auto-allow for allowlisted tools. Decision deferred.
- [ ] **Error recovery** — mic disconnect, Claude timeout, graceful degradation.
- [ ] **Wire custom enrollment into main pipeline** — the `enroll`/`detect` CLI works standalone; integrate DTW-based detection as an alternative to ONNX classifiers for wake/submit/cancel words in the main loop.
