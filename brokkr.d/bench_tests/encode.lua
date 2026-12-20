local model = project_root .. "/models/stt/nb-whisper-small-q5_0.bin"
local recording = project_root .. "/brokkr.d/speech/window.wav"

local function report(passes)
    local list = {}
    for i = 1, passes do list[i] = 500 + i end
    return {
        build = "rost-whisper, Avx2", threads = 4, positions = 1447, frames = 2894,
        samples = 430960, load_us = 80, best_pass_us = 501, pass_us = list, mel_us = list,
    }
end

local function value_of(argv, flag)
    for i, word in ipairs(argv) do
        if word == flag then return argv[i + 1] end
    end
end

test("the defaults reach the harness on warm files, and there is no verdict", function()
    local r = run { bench = "encode", params = {}, calls = { { stdout = json.encode(report(130)) } } }
    assert(r.outcome == "completed", r.reason)
    local call = r.calls[1]
    assert(call.argv[1] == "encode" and call.measured, "not the measured encode")
    local expected = {
        ["--model"] = model, ["--recording"] = recording, ["--beam"] = "5", ["--threads"] = "4",
        ["--passes"] = "130", ["--context"] = "fit", ["--margin"] = "100",
        ["--encoder-weights"] = "as-stored", ["--audio-cache"] = "f32",
    }
    for flag, value in pairs(expected) do
        assert(value_of(call.argv, flag) == value, flag)
    end
    assert(#call.argv == 19, "unexpected arguments")
    assert(call.warm[1] == model and call.warm[2] == recording, "the files are not warm")
    assert(r.verdict == nil, "a verdict")
    assert(r.record.positions == 1447 and r.record.pass_us[2] == 502, "wrong record")
end)

test("a harness that leaves something out or runs too few passes fails the run", function()
    local cut = report(130)
    cut.mel_us = nil
    local r = run { bench = "encode", params = {}, calls = { { stdout = json.encode(cut) } } }
    assert(r.outcome == "failed" and string.find(r.reason, "no mel_us", 1, true), r.reason)
    r = run { bench = "encode", params = {}, calls = { { stdout = json.encode(report(3)) } } }
    assert(r.outcome == "failed" and string.find(r.reason, "3 passes, not 130", 1, true), r.reason)
end)
