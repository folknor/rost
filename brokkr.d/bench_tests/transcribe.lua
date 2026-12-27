local model = project_root .. "/models/stt/nb-whisper-small-q5_0.bin"
local recording = project_root .. "/brokkr.d/speech/window.wav"
-- Keep the fixture counts in sync with the recording passes in bench.toml.
-- Brokkr takes static responses before it exposes the observed argv. A probe
-- run would add another invocation and derive the expected count from the
-- same script whose argv this test checks.
local PASSES = 50

local function pass_list(n)
    local list = {}
    for i = 1, n do list[i] = 1000 + i end
    return list
end

local function report(changes)
    local all = {
        report_schema = 3,
        context = "fit", margin = 100,
        engine = "whisper.cpp", build = "whisper.cpp 1", threads_requested = 6, beam = 5, fallback = true,
        audio_context = 1447, samples = 430960, load_us = 100, best_pass_us = 1001,
        pass_us = pass_list(PASSES), text = "00112233445566ff",
    }
    if changes and changes.engine == "rost" then
        all.build = "rost-whisper, Avx2"
        all.encoder_weights = "as-stored"
        all.work = { windows = 1, overlap_frames = 0, recovery_halves = 0, recovery_failures = 0,
            fallbacks = 0, computed_frames = 2894, reused_frames = 0 }
    end
    for key, value in pairs(changes or {}) do all[key] = value end
    return all
end

local function transcribe(response, params, engine)
    local words = { "--engine", engine or "whisper.cpp" }
    for _, word in ipairs(params or {}) do words[#words + 1] = word end
    return run { bench = "transcribe", params = words, calls = { response } }
end

local function value_of(argv, flag)
    for i, word in ipairs(argv) do
        if word == flag then return argv[i + 1] end
    end
end

local function expect_failure(r, reason)
    assert(r.outcome == "failed", r.outcome)
    assert(string.find(r.reason, reason, 1, true), r.reason)
end

test("the benchmark defaults reach the harness, on warm files, and the process is what counts", function()
    local r = transcribe({ stdout = json.encode(report()) })
    assert(r.outcome == "completed", r.reason)
    local call = r.calls[1]
    assert(call.argv[1] == "transcribe", call.argv[1])
    local expected = {
        ["--engine"] = "whisper.cpp", ["--model"] = model, ["--recording"] = recording,
        ["--beam"] = "5", ["--threads"] = "6", ["--fallback"] = "on", ["--passes"] = "50",
        ["--context"] = "fit", ["--margin"] = "100",
    }
    for i = 2, #call.argv, 2 do
        local flag = call.argv[i]
        assert(expected[flag] ~= nil and call.argv[i + 1] == expected[flag], flag)
        expected[flag] = nil
    end
    for flag in pairs(expected) do error("missing " .. flag) end
    assert(call.measured, "the process is not measured")
    assert(call.warm[1] == model and call.warm[2] == recording, "the files are not warm")
end)

test("params reach the harness, and the recording decides the passes", function()
    local r = transcribe({ stdout = json.encode(report({ pass_us = pass_list(800), threads_requested = 12,
        beam = 1, fallback = false, context = "full", margin = 50, audio_context = 1500 })) },
        { "--threads", "12", "--beam", "1", "--fallback", "off", "--recording", "short",
          "--context", "full", "--margin", "50" })
    assert(r.outcome == "completed", r.reason)
    local argv = r.calls[1].argv
    assert(value_of(argv, "--threads") == "12" and value_of(argv, "--beam") == "1")
    assert(value_of(argv, "--fallback") == "off" and value_of(argv, "--passes") == "800")
    assert(value_of(argv, "--context") == "full" and value_of(argv, "--margin") == "50")
end)

test("rost receives its prompt, weights, and cache format", function()
    local r = transcribe({ stdout = json.encode(report({ engine = "rost", threads_used = 6,
        encoder_weights = "f32", audio_cache = "bf16" })) },
        { "--prompt", "words", "--encoder-weights", "f32", "--audio-cache", "bf16" }, "rost")
    assert(r.outcome == "completed", r.reason)
    local argv = r.calls[1].argv
    assert(value_of(argv, "--engine") == "rost")
    assert(string.find(value_of(argv, "--prompt"), "Stavanger", 1, true), "no prompt")
    assert(value_of(argv, "--encoder-weights") == "f32")
    assert(value_of(argv, "--audio-cache") == "bf16")
    assert(r.record.engine == "rost" and r.record.audio_cache == "bf16")
end)

test("rost is told in so many words that there is no prompt", function()
    local r = transcribe({ stdout = json.encode(report({ engine = "rost", threads_used = 6, audio_cache = "f32" })) },
        {}, "rost")
    assert(r.outcome == "completed", r.reason)
    assert(value_of(r.calls[1].argv, "--prompt") == "", "the prompt is not an empty argument")
end)

test("whisper.cpp is refused what only this crate's engine has", function()
    for _, words in ipairs({ { "--prompt", "words" }, { "--encoder-weights", "f32" },
        { "--context", "fit-then-full" }, { "--audio-cache", "bf16" } }) do
        local params = { "--engine", "whisper.cpp" }
        for _, word in ipairs(words) do params[#params + 1] = word end
        local r = run { bench = "transcribe", params = params }
        assert(r.stage == "validate" and r.outcome == "refused", r.stage)
    end
end)

test("the verdict is the digest, and only known fields are stored", function()
    local r = transcribe({ stdout = json.encode(report({ words = "noe noen sa" })) })
    assert(r.verdict == "00112233445566ff", r.verdict)
    assert(r.record.load_us == 100 and r.record.pass_us[3] == 1003, "wrong record")
    assert(not string.find(json.encode(r.record), "noe noen sa", 1, true), "speech was stored")
end)

test("a harness that fails or leaves something out fails the run", function()
    expect_failure(transcribe({ exit = 1, stderr = "Error: pass 2 produced different text than pass 1\n" }),
        "pass 2 produced different text than pass 1")
    local cut = report()
    cut.load_us = nil
    expect_failure(transcribe({ stdout = json.encode(cut) }), "reported no load_us")
    cut = report()
    cut.text = nil
    expect_failure(transcribe({ stdout = json.encode(cut) }), "no digest of the text")
    expect_failure(transcribe({ stdout = json.encode(report({ pass_us = { 1 } })) }),
        "reported 1 passes, not 50")
    assert(transcribe({ stdout = "not json" }).outcome == "failed")
end)

test("files that cannot be kept in the page cache are refused before the build", function()
    local r = run {
        bench = "transcribe",
        params = { "--engine", "whisper.cpp" },
        page_cache = { [model] = "not yours" },
    }
    assert(r.stage == "preflight" and r.outcome == "refused", r.stage)
end)

test("rost work counts are stored without other fields", function()
    local work = { windows = 2, overlap_frames = 7, recovery_halves = 2,
        recovery_failures = 1,
        fallbacks = 4, computed_frames = 3001, reused_frames = 0, text = "secret" }
    local all = report({ engine = "rost", threads_used = 6, audio_cache = "f32", work = work })
    local r = transcribe({ stdout = json.encode(all) }, {}, "rost")
    assert(r.outcome == "completed", r.reason)
    assert(r.record.work.overlap_frames == 7 and r.record.work.recovery_halves == 2)
    assert(r.record.work.recovery_failures == 1)
    assert(r.record.work.text == nil)
    work.fallbacks = nil
    expect_failure(transcribe({ stdout = json.encode(all) }, {}, "rost"), "missing count")
end)

test("historical harness reports must match the current schema", function()
    local old = report()
    old.report_schema = nil
    old.work = { windows = 1 }
    expect_failure(transcribe({ stdout = json.encode(old) }),
        "incompatible harness report schema (expected 3, got missing)")
    old.report_schema = 1
    expect_failure(transcribe({ stdout = json.encode(old) }),
        "incompatible harness report schema (expected 3, got 1)")
end)

test("speech in a known field cannot reach the record or verdict", function()
    for _, field in ipairs({ "text", "engine", "load_us", "pass_us", "fallback", "margin", "beam" }) do
        local bad = report()
        bad[field] = "SPEECH_MARKER"
        local r = transcribe({ stdout = json.encode(bad) })
        assert(r.outcome == "failed", field)
        assert(not string.find(r.reason, "SPEECH_MARKER", 1, true), field)
    end
    -- The version is kept, and nothing that follows it.
    for build, kept in pairs({ ["whisper.cpp 1 SPEECH_MARKER"] = "whisper.cpp 1",
        ["whisper.cpp 1.8.3, AVX = 1 | SPEECH_MARKER"] = "whisper.cpp 1.8.3" }) do
        local r = transcribe({ stdout = json.encode(report({ build = build })) })
        assert(r.outcome == "completed", r.reason)
        assert(r.record.build == kept, r.record.build)
        assert(not string.find(json.encode(r.record), "SPEECH_MARKER", 1, true))
    end
    expect_failure(transcribe({ stdout = json.encode(report({ build = "whisper.cpp SPEECH_MARKER" })) }),
        "invalid build")
end)

test("transcribe-rost selects AVX for diagnostics and records the cancellation gap", function()
    local result = report({ engine = "rost", threads_used = 6, audio_cache = "f32",
        pass_us = pass_list(1), build = "rost-whisper, Avx" })
    local function check(name)
        return run { bench = "transcribe-rost", params = { "--diagnostics", name,
            "--recording", "npsc-window-once" }, calls = { { stdout = json.encode(result) } } }
    end
    local r = check("off")
    assert(r.outcome == "completed", r.reason)
    assert(not value_of(r.calls[1].argv, "--isa") and not value_of(r.calls[1].argv, "--diagnostics"))
    assert(not r.record.diagnostics)
    result.diagnostics = { mode = "trace", calls = { { checks = 13, stage = "decoder layer group",
        max_gap_us = 18, bands = { { { 1447 } } }, projections = { { cold = true, us = 5 } } } } }
    r = check("trace")
    assert(r.outcome == "completed", r.reason)
    assert(value_of(r.calls[1].argv, "--isa") == "avx")
    assert(value_of(r.calls[1].argv, "--diagnostics") == "trace")
    assert(r.record.diagnostics.calls[1].max_gap_us == 18)
    result.build = "rost-whisper, Avx2"
    assert(check("trace").outcome == "failed")
end)
