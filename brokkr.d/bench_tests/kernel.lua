local function kernel(response, params)
    return run { bench = "kernel", params = params, calls = { response } }
end

local report = { report_schema = 1, isa = "avx", threads = 2, count = 9, setup_us = 5, kernel_us = 80,
    output = "00112233445566ff" }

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
end)

test("no instruction set is assumed", function()
    local r = run { bench = "kernel", params = { "--kernel", "softmax" } }
    assert(r.stage == "bind" and r.outcome == "refused", r.stage)
end)

test("a CPU without the instructions, or a missing field, fails the run", function()
    local words = { "--kernel", "softmax", "--isa", "avx2" }
    local r = kernel({ exit = 1, stderr = "Error: this CPU does not have them\n" }, words)
    assert(r.outcome == "failed" and string.find(r.reason, "this CPU", 1, true), r.reason)
    r = kernel({ stdout = json.encode({ report_schema = 1 }) }, words)
    assert(r.outcome == "failed" and string.find(r.reason, "reported no isa", 1, true), r.reason)
end)
