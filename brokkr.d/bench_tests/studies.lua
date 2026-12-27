local function study(bench, response, params)
    return run { bench = bench, params = params or {}, calls = { { stdout = json.encode(response) } } }
end

test("prefill stores the complete grid, checks its digests and needs no recording", function()
    local result = { report_schema = 1, mode = "prompt-prefill", rustflags = "",
        threads_used = 6, build = "rost-whisper, Avx", settings = "default", audio_cache = "f32", cases = {} }
    local digest = "0123456789abcdef"
    for _, positions in ipairs({ 300, 1372 }) do
        for _, rows in ipairs({ 36, 37, 97, 192 }) do
            table.insert(result.cases, { positions = positions, rows = rows, output = digest, pass_us = { 123, 118, 119, 120, 121 } })
        end
    end
    local r = study("prefill", result)
    assert(r.outcome == "completed", r.reason)
    local argv = table.concat(r.calls[1].argv, " ")
    assert(r.calls[1].measured and argv:find("encode ", 1, true) == 1)
    assert(argv:find("--prefill true", 1, true) and not argv:find("--recording", 1, true))
    assert(not argv:find("--experiment", 1, true) and not argv:find("--isa", 1, true))
    assert(#r.record.cases == 8 and r.record.cases[8].output == digest and r.verdict)
    result.settings = "blocks"
    result.sandy = { settings = "blocks", calls = {} }
    local function blocks() return study("prefill", result, { "--experiment", "blocks" }) end
    r = blocks()
    assert(r.outcome == "completed", r.reason)
    argv = table.concat(r.calls[1].argv, " ")
    assert(argv:find("--experiment blocks", 1, true) and argv:find("--isa avx", 1, true))
    for field, bad in pairs({ output = "private", rows = 38, pass_us = { "12" } }) do
        local case = result.cases[2]
        local saved = case[field]
        case[field] = bad
        assert(blocks().outcome == "failed", field)
        case[field] = saved
    end
    table.remove(result.cases)
    assert(blocks().outcome == "failed")
end)

test("spectrogram stores each pair and checks the times and logical bytes", function()
    local result = { report_schema = 1, mode = "spectrogram-requests", rustflags = "",
        threads_used = 6, build = "rost-whisper, Avx2", settings = "default", frames = 3000, samples = 32000, cases = {} }
    for i, reused in ipairs({ 0, 99, 99, 199 }) do
        local seconds = math.ceil(i / 2)
        local frames = 100 * seconds + 2
        result.cases[i] = { samples = 16000 * seconds, repeated = i % 2 == 0, pass = 1,
            request_ns = 20, copy_ns = 5, computed_frames = frames - reused, reused_frames = reused,
            cached_read_bytes = reused * 320, fresh_bytes = (frames - reused) * 320,
            scaled_bytes = frames * 320, copy_read_bytes = frames * 320, copy_written_bytes = 960000 }
    end
    local r = study("spectrogram", result)
    assert(r.outcome == "completed", r.reason)
    local argv = table.concat(r.calls[1].argv, " ")
    assert(argv:find("encode ", 1, true) == 1 and argv:find("--spectrogram true", 1, true))
    assert(#r.calls[1].warm == 2 and r.calls[1].measured and not r.verdict)
    assert(#r.record.cases == 4 and r.record.cases[3].reused_frames == 99)
    for key, bad in pairs({ repeated = 0, request_ns = "5", copy_ns = -1, scaled_bytes = 0 }) do
        local saved = result.cases[1][key]
        result.cases[1][key] = bad
        assert(study("spectrogram", result).outcome == "failed", key)
        result.cases[1][key] = saved
    end
end)
