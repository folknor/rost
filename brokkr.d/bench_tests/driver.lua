local function group(count, us)
    return { count = count, worker_us = us }
end

local function report()
    return {
        report_schema = 1, mode = "driver", rustflags = "", ends = true,
        build = "rost-whisper, Avx", threads_requested = 6, threads_used = 6,
        samples = 3380000, quiet_frames = 0, repeats = 2, resume_clips = 0,
        passes = { {
            text = "0123456789abcdef", refused_sample = json.null, mailbox_peak = 512,
            sealed_peak = 400000, drain_us = 250000,
            seals = { {through = 400000, waiting = 400000, last = false},
                {through = 3380000, waiting = 200000, last = true} },
            started = group(4, 411), completed = group(3, 400), cancelled = group(1, 11),
            committed = group(1, 200), discarded = group(2, 200),
            shown_discarded = group(1, 120), unused = group(1, 80),
            final_start_us = 211250000, final_duration_us = 200000, final_predicted = false,
            confirmed_us = 211250000, done_us = 211490000,
            endpoint_us = json.null, quiet_start_us = json.null, paused_us = json.null,
            speech_us = json.null, resume_us = json.null, unpaused_us = json.null,
            preview_start_us = json.null, preview_finish_us = json.null, preview_cancelled = json.null,
            preview_from = json.null, preview_to = json.null, visible_us = json.null,
            visible_from = json.null, visible_to = json.null,
        } },
    }
end

local function driver(result, params)
    return run { bench = "driver", params = params or {}, calls = { { stdout = json.encode(result) } } }
end

test("the sustained plan repeats in memory and records only known fields", function()
    local result = report()
    local pass = result.passes[1]
    pass.seals[1].words = "secret"
    pass.discarded.text = "secret"
    local r = driver(result)
    assert(r.outcome == "completed", r.reason)
    local argv = " " .. table.concat(r.calls[1].argv, " ") .. " "
    assert(string.find(argv, " driver ", 1, true) and r.calls[1].measured)
    assert(string.find(argv, " --repeats 2 ", 1, true), argv)
    assert(string.find(argv, " --ends on ", 1, true), argv)
    local i = 1
    for _, name in ipairs({"npsc-long", "short", "npsc-window", "npsc-short", "window"}) do
        local _, last = string.find(argv, "/speech/" .. name .. ".wav ", i, true)
        assert(last, argv)
        i = last
    end
    assert(r.verdict == pass.text)
    assert(r.record.passes[1].discarded.worker_us == 200)
    assert(not string.find(json.encode(r.record), "secret", 1, true))
end)

test("refused input is a measurement", function()
    local result = report()
    result.passes[1].refused_sample = 3379712
    local r = driver(result)
    assert(r.outcome == "completed", r.reason)
    assert(r.verdict == "refused" and r.record.passes[1].refused_sample == 3379712)
end)

test("the resumed plan keeps duplicate clips and permits no visible change", function()
    local result = report()
    result.ends, result.repeats, result.quiet_frames, result.resume_clips = false, 1, 50, 1
    local pass = result.passes[1]
    pass.paused_us, pass.resume_us, pass.speech_us, pass.unpaused_us = 8000000, 8400000, 8496000, 8432000
    pass.quiet_start_us = 6800000
    for _, name in ipairs({"started", "completed", "cancelled", "committed", "discarded",
        "shown_discarded", "unused"}) do pass[name] = group(0, 0) end
    for i = 2, 4 do result.passes[i] = pass end
    local params = {"--plan", "resume", "--ends", "off"}
    local r = driver(result, params)
    assert(r.outcome == "completed", r.reason)
    local argv = " " .. table.concat(r.calls[1].argv, " ") .. " "
    assert(string.find(argv, " --quiet-frames 50 ", 1, true), argv)
    assert(string.find(argv, " --ends off ", 1, true), argv)
    local _, count = string.gsub(argv, "/speech/short%.wav", "")
    assert(count == 2, argv)
    assert(r.record.passes[4].visible_us == json.null)
    pass.paused_us = json.null
    assert(driver(result, params).outcome == "failed")
end)

test("refuse incompatible or unsafe driver reports", function()
    for _, change in ipairs({
        function(r) r.report_schema = 3 end,
        function(r) r.ends = false end,
        function(r) r.passes[1].text = "secret" end,
        function(r) r.passes[1].seals[2].through = "secret" end,
        function(r) r.passes[1].completed.count = 4 end,
        function(r) r.passes[1].unused.worker_us = nil end,
    }) do
        local result = report()
        change(result)
        assert(driver(result).outcome == "failed")
    end
end)
