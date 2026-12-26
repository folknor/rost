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
        previews = params.previews == "off" and "off" or nil,
        ["preview-margin"] = params["preview-margin"],
        ["preview-wait"] = params["preview-wait"],
        passes = passes,
    }):ok()
    local report = fields.decode(r.stdout, "speech")
    fields.speech(report, params, "live")
    -- Older harnesses always enabled previews.
    if report.previews == nil then record.previews = true end
    fields.expect(record, { previews = params.previews == "on" })
    fields.expect(record, { slowdown = tonumber(params.slowdown),
        preview_margin = tonumber(params["preview-margin"]), preview_wait = tonumber(params["preview-wait"]) })
    if #report.passes ~= passes then
        fail("the harness reported " .. #report.passes .. " replays, not " .. passes)
    end
    local replays = {}
    for i, replay in ipairs(report.passes) do
        local kept = {}
        fields.copy(replay, kept, "live_pass")
        if (kept.first_update_us ~= json.null) ~= (kept.updates > 0)
            or (kept.gap_max_us ~= json.null) ~= (kept.updates > 1)
            or (kept.gap_median_us ~= json.null) ~= (kept.updates > 1)
            or (kept.age_median_us == json.null) ~= (kept.age_max_us == json.null)
            or (kept.age_max_us ~= json.null and kept.age_median_us > kept.age_max_us)
            or (kept.gap_max_us ~= json.null and kept.gap_median_us > kept.gap_max_us)
            or kept.max_erased > kept.words_erased or kept.revisions > kept.updates then
            fail("invalid replay statistics")
        end
        replays[i] = kept
    end
    record.passes = replays
    return report.text
end

return M
