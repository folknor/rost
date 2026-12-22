-- The script behind [bench.live] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, with the models and the recording in the page cache when it starts.
-- The process fails if its replays do not all end with the same text.

local M = {}
local fields = require("report")

function M.preflight(params)
    for _, file in ipairs({ params.model.file, params.vad.file, params.recording.file }) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function M.bench(params)
    local inputs = { params.model.file, params.vad.file, params.recording.file }
    local passes = params.recording.passes.live
    local r = binary_with({ warm = inputs, measured = true }, "live", {
        json = true,
        model = params.model.file,
        silero = params.vad.file,
        recording = params.recording.file,
        threads = params.threads,
        slowdown = params.slowdown,
        ["preview-margin"] = params["preview-margin"],
        ["preview-wait"] = params["preview-wait"],
        passes = passes,
    }):ok()
    local report = fields.decode(r.stdout, "speech")
    fields.copy(report, record, "live")
    if #report.passes ~= passes then
        fail("the harness reported " .. #report.passes .. " replays, not " .. passes)
    end
    local replays = {}
    for i, replay in ipairs(report.passes) do
        local kept = {}
        fields.copy(replay, kept, "live_pass")
        replays[i] = kept
    end
    record.passes = replays
    return report.text
end

return M
