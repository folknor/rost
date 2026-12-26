-- The script behind [bench.vad] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, with the model and the recording in the page cache when it starts.
-- The process fails if its passes do not all compute the same.

local fields = require("report")

local function files(params)
    return { params.vad.file, params.recording.file }
end

function preflight(params)
    for _, file in ipairs(files(params)) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function bench(params)
    local passes = params.recording.passes.vad
    local r = binary_with({ warm = files(params), measured = true }, "vad", {
        silero = params.vad.file,
        recording = params.recording.file,
        passes = passes,
    }):ok()
    local report = fields.decode(r.stdout, "vad")
    fields.copy(report, record, "vad")
    if record.samples == 0 then fail("empty recording") end
    fields.expect(record, { count = passes, frames = math.ceil(record.samples / 512) })
    if record.best_pass_us * passes > record.vad_us then fail("the best pass is longer than the average") end
    return report.output
end
