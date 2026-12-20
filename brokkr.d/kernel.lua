-- The script behind [bench.kernel] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, which runs the kernel as often as [data.kernels] says.

local FIELDS = { "isa", "threads", "count", "setup_us", "kernel_us" }

function bench(params, keys)
    local r = binary_with({ measured = true }, "kernel", {
        kernel = keys.kernel,
        count = params.kernel.count,
        isa = params.isa,
        threads = params.threads,
    }):ok()
    local report = json.decode(r.stdout)
    for _, field in ipairs(FIELDS) do
        if report[field] == nil then fail("the harness reported no " .. field) end
        record[field] = report[field]
    end
    if report.output == nil then fail("the harness reported no digest of the output") end
    return report.output
end
