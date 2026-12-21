-- The script behind [bench.kernel] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, which runs the kernel as often as [data.kernels] says.

local fields = require("report")

local FIELDS = { "isa", "threads", "count", "setup_us", "kernel_us" }

function bench(params, keys)
    local r = binary_with({ measured = true }, "kernel", {
        kernel = keys.kernel,
        count = params.kernel.count,
        isa = params.isa,
        threads = params.threads,
    }):ok()
    local report = fields.decode(r.stdout)
    fields.copy_required(report, record, FIELDS)
    if report.output == nil then fail("the harness reported no digest of the output") end
    return report.output
end
