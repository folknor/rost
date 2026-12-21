-- The script behind [bench.transcribe] (bench.toml says how to read its results). One iteration is
-- one process of crates/rost-bench, with the model and the recording in the page cache when it
-- starts. The process fails if its passes do not all give the same text.

local fields = require("report")


-- Brokkr validates before it builds the selected harness. These defaults
-- are neutral selections for flags that the whisper.cpp CLI never receives.
function validate(params, keys)
    if params.engine ~= "whisper.cpp" then return end
    if keys.prompt ~= "none" or params["encoder-weights"] ~= "as-stored" then
        fail("whisper.cpp takes no --prompt or --encoder-weights here")
    end
    if params["audio-cache"] ~= "f32" then
        fail("whisper.cpp takes no --audio-cache here")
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
    }
    if params.engine == "rost" then
        flags["encoder-weights"] = params["encoder-weights"]
        flags["audio-cache"] = params["audio-cache"]
        flags.prompt = params.prompt.text
    end
    local r = binary_with({ warm = inputs, measured = true }, "transcribe", flags):ok()
    local report = fields.decode(r.stdout, "transcribe")
    fields.copy(report, record, "transcribe")
    if params.engine == "rost" then
        if record.audio_cache ~= params["audio-cache"] then
            fail("the harness reported a different audio cache format")
        end
    end
    if #report.pass_us ~= passes then
        fail("the harness reported " .. #report.pass_us .. " passes, not " .. passes)
    end
    return report.text
end
