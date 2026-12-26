-- Keep the count in sync with the recording's passes in bench.toml.
local function report()
    return { report_schema = 1, samples = 430960, frames = 842, count = 2400, load_us = 900,
        vad_us = 87000000, best_pass_us = 36000, output = "00112233445566ff" }
end

local function vad(response)
    return run { bench = "vad", params = {}, calls = { { stdout = json.encode(response) } } }
end

test("the model and the passes reach the harness, and the digest is the verdict", function()
    local r = vad(report())
    assert(r.outcome == "completed", r.reason)
    local call = r.calls[1]
    assert(call.argv[1] == "vad" and call.measured, "not the measured vad")
    local expected = {
        ["--silero"] = project_root .. "/models/vad/silero_vad.onnx", ["--passes"] = "2400",
        ["--recording"] = project_root .. "/brokkr.d/speech/window.wav",
    }
    for i = 2, #call.argv, 2 do
        local flag = call.argv[i]
        assert(expected[flag] ~= nil and call.argv[i + 1] == expected[flag], flag)
        expected[flag] = nil
    end
    for flag in pairs(expected) do error("missing " .. flag) end
    assert(#call.warm == 2, "the files are not warm")
    assert(r.verdict == "00112233445566ff" and r.record.output == nil, "wrong verdict")
    assert(r.record.vad_us == 87000000 and r.record.frames == 842, "wrong record")
end)

test("missing passes, frames, fields or a bad digest fail the run", function()
    for field, bad in pairs({ count = 2399, frames = 841, vad_us = -1, output = "SPEECH_MARKER",
        report_schema = 2, samples = 0, best_pass_us = 36251 }) do
        local wrong = report()
        wrong[field] = bad
        assert(vad(wrong).outcome == "failed", field)
    end
    local empty = report()
    empty.samples, empty.frames = 0, 0
    assert(vad(empty).outcome == "failed")
    local cut = report()
    cut.vad_us = nil
    assert(vad(cut).outcome == "failed")
end)
