-- The script behind [bench.encode] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, with the model and the recording in the page cache when it starts.

local fields = require("report")


function preflight(params)
    for _, file in ipairs({ params.model.file, params.recording.file }) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function bench(params)
    local inputs = { params.model.file, params.recording.file }
    local passes = params.recording.passes.encode
    local flags = {
        model = params.model.file,
        recording = params.recording.file,
        beam = params.beam,
        threads = params.threads,
        passes = passes,
        context = params.context,
        margin = params.margin,
        ["encoder-weights"] = params["encoder-weights"],
        ["audio-cache"] = params["audio-cache"],
    }
    fields.diagnostics(params, flags)
    local r = binary_with({ warm = inputs, measured = true }, "encode", flags):ok()
    local report = fields.decode(r.stdout, "speech")
    fields.speech(report, params, "encode")
end
