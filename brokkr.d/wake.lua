-- The script behind [bench.wake] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, with the models and the recording in the page cache when it starts.
-- The process fails if its passes do not all compute the same.

local fields = require("report")

local function files(params)
    return { params.mel.file, params.embedding.file, params.word.file, params.recording.file }
end

function preflight(params)
    for _, file in ipairs(files(params)) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function bench(params)
    local passes = params.recording.passes.wake
    local r = binary_with({ warm = files(params), measured = true }, "wake", {
        mel = params.mel.file,
        embedding = params.embedding.file,
        word = params.word.file,
        recording = params.recording.file,
        passes = passes,
    }):ok()
    local report = fields.decode(r.stdout, "wake")
    fields.copy(report, record, "wake")
    for _, field in ipairs({ "front_end_us", "word_us" }) do
        if #record[field] ~= passes then
            fail("the harness reported " .. #record[field] .. " passes in " .. field .. ", not " .. passes)
        end
    end
    -- The first embedding takes 13280 samples and each after it 1280.
    fields.expect(record, { embeddings = math.floor((record.samples - 13280) / 1280) + 1 })
    return report.output
end
