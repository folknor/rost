local function kernel(response, params)
    return run { bench = "kernel", params = params, calls = { response } }
end

local report = { report_schema = 2, isa = "avx", threads_requested = 2, threads_used = 1, count = 2500000,
    setup_us = 5, kernel_us = 80, output = "00112233445566ff" }

test("the kernel's name and count, the instructions and the threads reach the harness", function()
    local r = kernel({ stdout = json.encode(report) },
        { "--kernel", "softmax", "--isa", "avx", "--threads", "2" })
    assert(r.outcome == "completed", r.reason)
    local call = r.calls[1]
    assert(call.measured, "the process is not measured")
    local argv = " " .. table.concat(call.argv, " ") .. " "
    assert(string.find(argv, "^ kernel %-%-count %d+ %-%-isa avx %-%-kernel softmax %-%-threads 2 $"),
        argv)
    assert(r.verdict == report.output, r.verdict)
    assert(r.record.kernel_us == 80 and r.record.output == nil, "wrong record")
    assert(r.record.threads_requested == 2 and r.record.threads_used == 1, "wrong threads")
end)

test("count, threads and instructions must match the request", function()
    local params = { "--kernel", "softmax", "--isa", "avx", "--threads", "2" }
    for field, bad in pairs({ count = 9, threads_used = 2, threads_requested = 1,
        isa = "avx2", output = "SPEECH_MARKER", kernel_us = -1 }) do
        local copy = {}
        for key, value in pairs(report) do copy[key] = value end
        copy[field] = bad
        assert(kernel({ stdout = json.encode(copy) }, params).outcome == "failed", field)
    end
end)

test("a harness from before version 2 still gives a whole record", function()
    -- The counts are those of bench.toml, for each thread where the kernel shares its work.
    for name, case in pairs({
        softmax = { count = 2500000, used = 1 },
        ["layer-norm"] = { count = 2 * 400000, used = 2 },
    }) do
        local old = { report_schema = 1, isa = "avx", threads = 2, count = case.count, setup_us = 5,
            kernel_us = 80, output = "00112233445566ff" }
        local r = kernel({ stdout = json.encode(old) },
            { "--kernel", name, "--isa", "avx", "--threads", "2" })
        assert(r.outcome == "completed", r.reason)
        assert(r.record.threads_requested == 2 and r.record.threads_used == case.used, name)
        assert(r.record.count == case.count and r.record.threads == nil, "wrong record")
        assert(r.verdict == old.output, r.verdict)
    end
end)

test("no instruction set is assumed", function()
    local r = run { bench = "kernel", params = { "--kernel", "softmax" } }
    assert(r.stage == "bind" and r.outcome == "refused", r.stage)
end)

test("a CPU without the instructions, a missing field or an unknown version fails the run", function()
    local words = { "--kernel", "softmax", "--isa", "avx2" }
    local r = kernel({ exit = 1, stderr = "Error: this CPU does not have them\n" }, words)
    assert(r.outcome == "failed" and string.find(r.reason, "this CPU", 1, true), r.reason)
    local cut = {}
    for field, value in pairs(report) do cut[field] = value end
    cut.isa = nil
    r = kernel({ stdout = json.encode(cut) }, words)
    assert(r.outcome == "failed" and string.find(r.reason, "reported no isa", 1, true), r.reason)
    r = kernel({ stdout = json.encode({ report_schema = 3 }) }, words)
    assert(r.outcome == "failed" and string.find(r.reason, "expected 2, got 3", 1, true), r.reason)
end)

test("both kernel lengths pass only explicit diagnostics", function()
    for bench, count in pairs({ kernel = 1500000, ["kernel-brief"] = 100000 }) do
        for _, name in ipairs({ "off", "measure" }) do
            local response = { report_schema = 2, isa = "avx", threads_requested = 1,
                threads_used = 1, count = count, setup_us = 2, kernel_us = 45, output = report.output }
            if name == "measure" then response.diagnostics = { mode = name, calls = {} } end
            local r = run { bench = bench, params = { "--kernel", "layer-small-one-q5_0",
                "--isa", "avx", "--diagnostics", name }, calls = { { stdout = json.encode(response) } } }
            assert(r.outcome == "completed", r.reason)
            local argv = table.concat(r.calls[1].argv, " ")
            if name == "measure" then
                assert(argv:find("--diagnostics measure", 1, true) and r.record.diagnostics.mode == name)
            else
                assert(not argv:find("--diagnostics", 1, true) and not r.record.diagnostics)
            end
        end
    end
end)
