-- The script behind [bench.transcribe] (bench.toml says how to read its results). One iteration is
-- one process of crates/rost-bench, with the model and the recording in the page cache when it
-- starts. The process fails if its passes do not all give the same text.

local FIELDS = { "engine", "build", "threads", "beam", "fallback", "audio_context", "samples",
    "load_us", "best_pass_us", "pass_us" }

function validate(params, keys)
    if params.engine ~= "whisper.cpp" then return end
    if keys.prompt ~= "none" or params["encoder-weights"] ~= "as-stored" then
        fail("whisper.cpp takes no --prompt or --encoder-weights here")
    end
    if params.context == "fit-then-full" then
        fail("whisper.cpp has no retry at the full context here")
    end
end

function preflight(params)
    for _, file in ipairs({ params.model.file, params.recording.file }) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function bench(params)
    local inputs = { params.model.file, params.recording.file }
    local passes = params.recording.passes.transcribe
    local flags = {
        engine = params.engine,
        model = params.model.file,
        recording = params.recording.file,
        beam = params.beam,
        threads = params.threads,
        fallback = params.fallback,
        passes = passes,
        context = params.context,
        margin = params.margin,
        ["encoder-weights"] = params["encoder-weights"],
    }
    if params.prompt.text ~= "" then flags.prompt = params.prompt.text end
    local r = binary_with({ warm = inputs, measured = true }, "transcribe", flags):ok()
    local report = json.decode(r.stdout)
    -- Only these, so that nothing the harness may print one day is stored by accident.
    for _, field in ipairs(FIELDS) do
        if report[field] == nil then fail("the harness reported no " .. field) end
        record[field] = report[field]
    end
    -- Older builds and whisper.cpp have no work counts.
    if type(report.work) == "table" then
        local work = {}
        for _, field in ipairs({ "windows", "overlap_frames", "fallbacks", "recovery_halves",
            "computed_frames", "reused_frames" }) do
            local count = report.work[field]
            if type(count) ~= "number" then fail("missing count for " .. field) end
            work[field] = count
        end
        record.work = work
    end
    if #report.pass_us ~= passes then
        fail("the harness reported " .. #report.pass_us .. " passes, not " .. passes)
    end
    if report.text == nil then fail("the harness reported no digest of the text") end
    return report.text
end
