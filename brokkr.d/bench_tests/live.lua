local vad = project_root .. "/models/vad/silero_vad.onnx"

local function replay()
    return {
        jobs = 77, busy_us = 28000000, updates = 75, first_update_us = 368000,
        gap_median_us = 228000, gap_max_us = 1549000, age_median_us = 227000,
        age_max_us = 1549000, final_after_end_us = 1338000, pieces = 1, withdrawals = 24,
        cancelled = 0,
        words_erased = 0, max_erased = 0, revisions = 0,
        work = { windows = 0, overlap_frames = 0, recovery_halves = 0,
            fallbacks = 0, recovery_failures = 0, computed_frames = 0, reused_frames = 0 },
    }
end

-- The live fixtures pin the window replay count from bench.toml.
-- Brokkr requires static responses before exposing argv. Probing for the count
-- would derive the expected argv from the script under test. When recalibrating,
-- update the fixtures and preserve the assertions that inspect the second replay.
local function report(passes)
    local list = {}
    for i = 1, passes do list[i] = replay() end
    return {
        report_schema = 3,
        preview_margin = 100, preview_wait = 8,
        build = "rost-whisper, Avx2", threads_requested = 6, threads_used = 6, slowdown = 1, samples = 430960,
        passes = list, text = "00112233445566ff",
    }
end

local function live(response, params)
    return run { bench = "live", params = params or {}, calls = { response } }
end

test("the replays reach the harness with the detector, and the verdict is the digest", function()
    local r = live({ stdout = json.encode(report(2)) })
    assert(r.outcome == "completed", r.reason)
    local argv = " " .. table.concat(r.calls[1].argv, " ") .. " "
    assert(string.find(argv, " %-%-json ") and string.find(argv, " %-%-passes 2 "), argv)
    assert(string.find(argv, vad, 1, true), argv)
    assert(not string.find(argv, " --show-text ", 1, true), argv)
    assert(string.find(argv, " --preview-margin 100 ", 1, true), argv)
    assert(string.find(argv, " --preview-wait 8 ", 1, true), argv)
    assert(r.calls[1].measured, "the process is not measured")
    assert(r.verdict == "00112233445566ff", r.verdict)
    assert(r.record.passes[2].final_after_end_us == 1338000, "wrong record")
end)

test("finals only requires a harness that disabled previews", function()
    local result = report(2)
    local params = { "--previews", "off" }
    assert(live({ stdout = json.encode(result) }, params).outcome == "failed")
    result.previews = false
    result.mode = "whole-finals"
    result.rustflags = "-Ctarget-cpu=native -Ctarget-feature=+sse4.2,-avx2 --cfg private"
    local r = live({ stdout = json.encode(result) }, params)
    assert(r.outcome == "completed", r.reason)
    local argv = " " .. table.concat(r.calls[1].argv, " ") .. " "
    assert(string.find(argv, " --previews off ", 1, true), argv)
    assert(r.record.mode == "whole-finals")
    assert(r.record.rustflags == "-Ctarget-cpu=native -Ctarget-feature=+sse4.2,-avx2 [redacted] [redacted]")
end)

test("preview overrides reach the harness including a zero wait", function()
    local result = report(2)
    result.preview_margin = 50
    result.preview_wait = 0
    local r = live({ stdout = json.encode(result) },
        { "--preview-margin", "50", "--preview-wait", "0" })
    assert(r.outcome == "completed", r.reason)
    local argv = " " .. table.concat(r.calls[1].argv, " ") .. " "
    assert(string.find(argv, " --preview-margin 50 ", 1, true), argv)
    assert(string.find(argv, " --preview-wait 0 ", 1, true), argv)
end)

test("only known fields of a replay are stored", function()
    local all = report(2)
    all.passes[1].text = "noe noen sa"
    local r = live({ stdout = json.encode(all) })
    assert(r.outcome == "completed", r.reason)
    assert(not string.find(json.encode(r.record), "noe noen sa", 1, true), "speech was stored")
end)

test("too few replays or a missing field fail the run", function()
    local r = live({ stdout = json.encode(report(1)) })
    assert(r.outcome == "failed" and string.find(r.reason, "1 replays, not 2", 1, true), r.reason)
    local cut = report(2)
    cut.passes[2].jobs = nil
    r = live({ stdout = json.encode(cut) })
    assert(r.outcome == "failed" and string.find(r.reason, "no jobs", 1, true), r.reason)
end)

test("every replay measures cancellation", function()
    local all = report(2)
    all.passes[2].cancelled = 1
    local r = live({ stdout = json.encode(all) })
    assert(r.outcome == "completed", r.reason)
    assert(r.record.passes[2].cancelled == 1, "cancellation was lost")
    all.passes[2].cancelled = nil
    r = live({ stdout = json.encode(all) })
    assert(r.outcome == "failed" and string.find(r.reason, "no cancelled", 1, true), r.reason)
end)

test("only counts of work and changed words are stored, per replay", function()
    local all = report(2)
    all.passes[2].work = { windows = 3, overlap_frames = 1, recovery_halves = 2,
        fallbacks = 5, recovery_failures = 1, computed_frames = 10, reused_frames = 32, text = "secret" }
    all.passes[2].words_erased = 8
    all.passes[2].max_erased = 3
    all.passes[2].revisions = 4
    local r = live({ stdout = json.encode(all) })
    assert(r.outcome == "completed", r.reason)
    local second = r.record.passes[2]
    assert(second.work.fallbacks == 5 and second.work.reused_frames == 32)
    assert(second.work.recovery_failures == 1)
    assert(second.words_erased == 8 and second.max_erased == 3 and second.revisions == 4)
    assert(second.work.text == nil and r.record.passes[1].work.windows == 0)
    all.passes[2].work.windows = nil
    assert(live({ stdout = json.encode(all) }).outcome == "failed")
end)

test("zero and one update can leave timings null", function()
    local all = report(2)
    for i, pass in ipairs(all.passes) do
        pass.updates = i - 1
        pass.gap_median_us = json.null
        pass.gap_max_us = json.null
    end
    all.passes[1].first_update_us = json.null
    all.passes[1].age_median_us = json.null
    all.passes[1].age_max_us = json.null
    local r = live({ stdout = json.encode(all) })
    assert(r.outcome == "completed", r.reason)
    assert(r.record.passes[1].first_update_us == json.null)
    assert(r.record.passes[2].gap_median_us == json.null)
    assert(r.record.passes[2].age_median_us == all.passes[2].age_median_us)
end)

test("preview settings, timing types and thread counts must match", function()
    for field, value in pairs({ preview_margin = 0, preview_wait = 0, threads_used = 5,
        slowdown = 2, build = "SPEECH_MARKER" }) do
        local bad = report(2)
        bad[field] = value
        assert(live({ stdout = json.encode(bad) }).outcome == "failed", field)
    end
    local bad = report(2)
    bad.passes[2].busy_us = "SPEECH_MARKER"
    assert(live({ stdout = json.encode(bad) }).outcome == "failed")
end)
