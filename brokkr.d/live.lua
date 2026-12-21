-- The script behind [bench.live] and [bench.live-clock] (bench.toml says how to read its results). One iteration is one
-- process of crates/rost-bench, with the models and the recording in the page cache when it starts.
-- The process fails if its replays do not all end with the same text.

local FIELDS = { "build", "threads", "slowdown", "samples", "passes" }
local PASS_FIELDS = { "jobs", "busy_us", "updates", "first_update_us", "gap_median_us",
    "gap_max_us", "age_median_us", "age_max_us", "final_after_end_us", "pieces", "withdrawals" }

function preflight(params)
    for _, file in ipairs({ params.model.file, params.vad.file, params.recording.file }) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function bench(params)
    local inputs = { params.model.file, params.vad.file, params.recording.file }
    local passes = params.recording.passes.live
    local r = binary_with({ warm = inputs, measured = true }, "live", {
        json = true,
        clocked = params.clock and true or nil,
        model = params.model.file,
        silero = params.vad.file,
        recording = params.recording.file,
        threads = params.threads,
        slowdown = params.slowdown,
        passes = passes,
    }):ok()
    local report = json.decode(r.stdout)
    for _, field in ipairs(FIELDS) do
        if report[field] == nil then fail("the harness reported no " .. field) end
    end
    if #report.passes ~= passes then
        fail("the harness reported " .. #report.passes .. " replays, not " .. passes)
    end
    -- Only these, so that nothing the harness may print one day is stored by accident.
    local replays = {}
    for i, replay in ipairs(report.passes) do
        local kept = {}
        for _, field in ipairs(PASS_FIELDS) do
            if replay[field] == nil then fail("the harness reported no " .. field) end
            kept[field] = replay[field]
        end
        -- Older commits lack the extra counters. Keep their records comparable.
        for _, field in ipairs({ "words_erased", "max_erased", "revisions" }) do
            if replay[field] ~= nil then kept[field] = replay[field] end
        end
        if type(replay.work) == "table" then
            local work = {}
            for _, field in ipairs({ "windows", "overlap_frames", "fallbacks", "recovery_halves",
                "computed_frames", "reused_frames" }) do
                local count = replay.work[field]
                if type(count) ~= "number" then fail("missing count for " .. field) end
                work[field] = count
            end
            kept.work = work
        end
        if params.clock then
            if replay.cancelled == nil then fail("the harness reported no cancelled") end
            kept.cancelled = replay.cancelled
        end
        replays[i] = kept
    end
    record.build = report.build
    record.threads = report.threads
    record.slowdown = report.slowdown
    record.samples = report.samples
    record.passes = replays
    if report.text == nil then fail("the harness reported no digest of the text") end
    return report.text
end
