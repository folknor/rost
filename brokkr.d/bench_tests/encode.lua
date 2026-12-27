local model = project_root .. "/models/stt/nb-whisper-small-q5_0.bin"
local recording = project_root .. "/brokkr.d/speech/window.wav"

-- Keep the fixture counts in sync with the recording passes in bench.toml.
-- Brokkr takes static responses before it exposes the observed argv. A probe
-- run would add another invocation and derive the expected count from the
-- same script whose argv this test checks.
local function report(passes)
    local list = {}
    for i = 1, passes do list[i] = 500 + i end
    return {
        report_schema = 3,
        encoder_weights = "as-stored", decoder_weights = "as-stored", audio_cache = "f32",
        beam = 5, margin = 100, context = "fit",
        build = "rost-whisper, Avx2", threads_requested = 6, threads_used = 6, positions = 1447, frames = 2894,
        samples = 430960, load_us = 80, best_pass_us = 501, pass_us = list, mel_us = list,
    }
end

test("the defaults reach the harness on warm files, and there is no verdict", function()
    local r = run { bench = "encode", params = {}, calls = { { stdout = json.encode(report(130)) } } }
    assert(r.outcome == "completed", r.reason)
    local call = r.calls[1]
    assert(call.argv[1] == "encode" and call.measured, "not the measured encode")
    local expected = {
        ["--model"] = model, ["--recording"] = recording, ["--beam"] = "5", ["--threads"] = "6",
        ["--passes"] = "130", ["--context"] = "fit", ["--margin"] = "100",
        ["--encoder-weights"] = "as-stored", ["--audio-cache"] = "f32",
    }
    for i = 2, #call.argv, 2 do
        local flag = call.argv[i]
        assert(expected[flag] ~= nil and call.argv[i + 1] == expected[flag], flag)
        expected[flag] = nil
    end
    for flag in pairs(expected) do error("missing " .. flag) end
    assert(call.warm[1] == model and call.warm[2] == recording, "the files are not warm")
    assert(r.verdict == nil, "a verdict")
    assert(r.record.positions == 1447 and r.record.pass_us[2] == 502, "wrong record")
end)

test("the record keeps separate encoder and projection settings", function()
    local result = report(130)
    result.encoder_weights = "f32"
    result.decoder_weights = "as-stored"
    local r = run { bench = "encode", params = { "--encoder-weights", "f32" },
        calls = { { stdout = json.encode(result) } } }
    assert(r.outcome == "completed", r.reason)
    assert(r.record.encoder_weights == "f32" and r.record.decoder_weights == "as-stored")
end)

test("a harness that leaves something out or runs too few passes fails the run", function()
    local cut = report(130)
    cut.mel_us = nil
    local r = run { bench = "encode", params = {}, calls = { { stdout = json.encode(cut) } } }
    assert(r.outcome == "failed" and string.find(r.reason, "no mel_us", 1, true), r.reason)
    r = run { bench = "encode", params = {}, calls = { { stdout = json.encode(report(3)) } } }
    assert(r.outcome == "failed" and string.find(r.reason, "3 passes, not 130", 1, true), r.reason)
end)

test("the minimum, mel timings, context and settings must agree with the request", function()
    for field, value in pairs({ best_pass_us = 500, mel_us = { 1 }, threads_used = 5,
        encoder_weights = "f32", frames = 2893, context = "full", audio_cache = "bf16" }) do
        local bad = report(130)
        bad[field] = value
        local r = run { bench = "encode", params = {}, calls = { { stdout = json.encode(bad) } } }
        assert(r.outcome == "failed", field)
    end
end)

test("an encoder experiment records only checked bands and projection measurements", function()
    local result = report(1)
    result.build = "rost-whisper, Avx"
    local call = { bands = { { { 720, 727 } } }, projections = { { cold = true, us = 42 } },
        checks = 0, stage = "", max_gap_us = 0, extra = "private" }
    result.sandy = { settings = "scratch16,band2", calls = { call } }
    local function check()
        return run { bench = "encode", params = { "--recording", "npsc-window-once",
            "--experiment", "scratch16+band2" }, calls = { { stdout = json.encode(result) } } }
    end
    local r = check()
    assert(r.outcome == "completed", r.reason)
    local argv = table.concat(r.calls[1].argv, " ")
    assert(argv:find("--isa avx", 1, true) and argv:find("--experiment scratch16,band2", 1, true))
    local stored = r.record.sandy.calls[1]
    assert(stored.extra == nil and stored.bands[1][1][2] == 727 and stored.projections[1].us == 42)
    for key, value in pairs({ bands = { { { "private" } } }, checks = -1, stage = "private",
        projections = { { cold = 0, us = 1 } }, max_gap_us = "42" }) do
        local saved = call[key]
        call[key] = value
        assert(check().outcome == "failed", key)
        call[key] = saved
    end
    result.sandy.settings = "scratch8"
    assert(check().outcome == "failed")
    result.sandy = nil
    assert(check().outcome == "failed")
end)
