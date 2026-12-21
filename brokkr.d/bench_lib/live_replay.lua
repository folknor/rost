-- The script behind [bench.live] and [bench.live-clock] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, with the models and the recording in the page cache when it starts.
-- The process fails if its replays do not all end with the same text.

local M = {}
local fields = require("report")

local FIELDS = { "build", "threads", "slowdown", "samples" }
local PASS_FIELDS = { "jobs", "busy_us", "updates", "final_after_end_us", "pieces", "withdrawals" }
local OPTIONAL_PASS_FIELDS = { "first_update_us", "gap_median_us", "gap_max_us", "age_median_us",
    "age_max_us", "words_erased", "max_erased", "revisions" }

function M.preflight(params)
    for _, file in ipairs({ params.model.file, params.vad.file, params.recording.file }) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function M.bench(params, clocked)
    local inputs = { params.model.file, params.vad.file, params.recording.file }
    local passes = params.recording.passes.live
    local r = binary_with({ warm = inputs, measured = true }, "live", {
        json = true,
        clocked = clocked,
        model = params.model.file,
        silero = params.vad.file,
        recording = params.recording.file,
        threads = params.threads,
        slowdown = params.slowdown,
        passes = passes,
    }):ok()
    local report = fields.decode(r.stdout)
    fields.copy_required(report, record, FIELDS)
    fields.copy_required(report, {}, { "passes" })
    if #report.passes ~= passes then
        fail("the harness reported " .. #report.passes .. " replays, not " .. passes)
    end
    -- Only these, so that nothing the harness may print one day is stored by accident.
    local replays = {}
    for i, replay in ipairs(report.passes) do
        local kept = {}
        fields.copy_required(replay, kept, PASS_FIELDS)
        fields.copy_optional(replay, kept, OPTIONAL_PASS_FIELDS)
        kept.work = fields.work(replay.work)
        if clocked then fields.copy_required(replay, kept, { "cancelled" }) end
        replays[i] = kept
    end
    record.passes = replays
    if report.text == nil then fail("the harness reported no digest of the text") end
    return report.text
end

return M
