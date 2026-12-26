local models = project_root .. "/models/wake_word/"

-- Keep the count in sync with the recording's passes in bench.toml.
local function report(passes)
    local list = {}
    for i = 1, passes do list[i] = 500 + i end
    return { report_schema = 1, samples = 430960, embeddings = 327, load_us = 80,
        front_end_us = list, word_us = list, output = "00112233445566ff" }
end

local function wake(response)
    return run { bench = "wake", params = {}, calls = { { stdout = json.encode(response) } } }
end

test("the models and the passes reach the harness, and the digest is the verdict", function()
    local r = wake(report(400))
    assert(r.outcome == "completed", r.reason)
    local call = r.calls[1]
    assert(call.argv[1] == "wake" and call.measured, "not the measured wake")
    local expected = {
        ["--mel"] = models .. "melspectrogram.onnx", ["--embedding"] = models .. "embedding_model.onnx",
        ["--word"] = models .. "hey_jarvis_v0.1.onnx", ["--passes"] = "400",
        ["--recording"] = project_root .. "/brokkr.d/speech/window.wav",
    }
    for i = 2, #call.argv, 2 do
        local flag = call.argv[i]
        assert(expected[flag] ~= nil and call.argv[i + 1] == expected[flag], flag)
        expected[flag] = nil
    end
    for flag in pairs(expected) do error("missing " .. flag) end
    assert(#call.warm == 4, "the files are not warm")
    assert(r.verdict == "00112233445566ff" and r.record.output == nil, "wrong verdict")
    assert(r.record.front_end_us[2] == 502 and r.record.embeddings == 327, "wrong record")
end)

test("missing passes, embeddings, fields or a bad digest fail the run", function()
    assert(wake(report(3)).outcome == "failed")
    for field, bad in pairs({ embeddings = 326, word_us = { 1 }, output = "SPEECH_MARKER",
        report_schema = 2, samples = 0 }) do
        local wrong = report(400)
        wrong[field] = bad
        assert(wake(wrong).outcome == "failed", field)
    end
    local cut = report(400)
    cut.front_end_us = nil
    assert(wake(cut).outcome == "failed")
end)
