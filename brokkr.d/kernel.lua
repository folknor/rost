-- The script behind [bench.kernel] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, which runs the kernel as often as [data.kernels] says.

local fields = require("report")

function bench(params, keys)
    local flags = {
        kernel = keys.kernel,
        count = params.kernel.count,
        isa = params.isa,
        threads = params.threads,
    }
    fields.diagnostics(params, flags)
    local r = binary_with({ measured = true }, "kernel", flags):ok()
    local report = fields.decode(r.stdout, "kernel", {
        -- Kernels are compared with those of commits from before version 2. Its `threads` was the
        -- number asked for, and it already ran `count` times for each thread that the kernel had.
        [1] = function(old)
            old.threads_requested = old.threads
            old.threads_used = old.count / params.kernel.count
        end,
    })
    fields.copy(report, record, "kernel")
    local single = keys.kernel == "gelu" or keys.kernel == "softmax" or keys.kernel == "log-sum-exp"
    local threads = tonumber(params.threads)
    local team = single and 1 or threads
    fields.expect(record, { isa = params.isa, threads_requested = threads,
        threads_used = team, count = params.kernel.count * team })
    local encoder = keys.kernel == "feed-forward-encoder-q5_0" or keys.kernel == "feed-forward-encoder-f32"
    fields.calls(report, params, encoder and 1 or 0)
    return report.output
end
