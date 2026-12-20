-- The script behind [bench.encode] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, with the model and the recording in the page cache when it starts.

local FIELDS = { "build", "threads", "positions", "frames", "samples", "load_us", "best_pass_us",
    "pass_us", "mel_us" }

function preflight(params)
    for _, file in ipairs({ params.model.file, params.recording.file }) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function bench(params)
    local inputs = { params.model.file, params.recording.file }
    local passes = params.recording.passes.encode
    local r = binary_with({ warm = inputs, measured = true }, "encode", {
        model = params.model.file,
        recording = params.recording.file,
        beam = params.beam,
        threads = params.threads,
        passes = passes,
        context = params.context,
        margin = params.margin,
        ["encoder-weights"] = params["encoder-weights"],
        ["audio-cache"] = params["audio-cache"],
    }):ok()
    local report = json.decode(r.stdout)
    for _, field in ipairs(FIELDS) do
        if report[field] == nil then fail("the harness reported no " .. field) end
        record[field] = report[field]
    end
    if #report.pass_us ~= passes then
        fail("the harness reported " .. #report.pass_us .. " passes, not " .. passes)
    end
end
