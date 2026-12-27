local M = {}
local schema = require("report_schema")

-- Never copy untrusted strings or nested objects into the record. Errors name
-- the field alone, since even a timing or verdict can contain speech.
local function uint(value)
    return type(value) == "number" and value >= 0 and value <= 9007199254740991 and value % 1 == 0
end

local function digest(value)
    return type(value) == "string" and #value == 16 and string.find(value, "^[0-9a-f]+$")
end

local function object(value)
    return type(value) == "table" and value ~= json.null
end

local function array(value, check)
    if not object(value) or #value == 0 then return false end
    local entries = 0
    for i, entry in pairs(value) do
        entries = entries + 1
        if not uint(i) or i < 1 or i > #value or not check(entry) then return false end
    end
    return entries == #value
end

local function build(value)
    return type(value) == "string" and (value == "rost-whisper, Scalar"
        or value == "rost-whisper, Avx" or value == "rost-whisper, Avx2")
end

local function time(value)
    return type(value) == "number" and value >= 0 and value < 9007199254740992
end

local function boolean(value) return type(value) == "boolean" end

local driver_groups = { started = true, completed = true, cancelled = true, committed = true,
    discarded = true, shown_discarded = true, unused = true }
local checks = {
    repeated = boolean,
    ends = boolean, last = boolean, preview_cancelled = boolean, final_predicted = boolean,
    previews = function(value) return type(value) == "boolean" end,
    busy_us = time,
    first_update_us = time,
    gap_median_us = time,
    gap_max_us = time,
    age_median_us = time,
    age_max_us = time,
    final_after_end_us = function(v) return type(v) == "number" and math.abs(v) < 9007199254740992 end,
    text = function(v) return v == "no text" or digest(v) end,
    output = digest,
    pass_us = function(v) return array(v, uint) end,
    mel_us = function(v) return array(v, uint) end,
    front_end_us = function(v) return array(v, uint) end,
    word_us = function(v) return array(v, uint) end,
    passes = function(v) return array(v, object) end,
    fallback = function(v) return type(v) == "boolean" end,
    build = build,
    audio_cache = { f32 = true, bf16 = true },
    context = { fit = true, full = true, ["fit-then-full"] = true },
    encoder_weights = { ["as-stored"] = true, f32 = true },
    decoder_weights = { ["as-stored"] = true, f32 = true },
    engine = { rost = true, ["whisper.cpp"] = true },
    isa = { scalar = true, avx = true, avx2 = true },
}
local unrecorded = { report_schema = true, text = true, output = true, passes = true }
local labels = { text = "digest of the text", output = "digest of the output" }

function M.decode(stdout, family, older)
    local report = json.decode(stdout)
    if not object(report) then fail("the harness did not report a JSON object") end
    -- Older harnesses lack both fields. Leave their provenance explicitly unknown.
    record.mode = "unknown"
    record.rustflags = "unknown"
    if report.mode ~= nil then
        local modes = { ["isolated-kernel"] = true, ["fixed-context-beam-rows"] = true,
            ["fixed-context"] = true, ["fixed-context-fresh-state"] = true,
            ["whole-previews"] = true, ["whole-finals"] = true, ["one-wake-word"] = true,
            ["prompt-prefill"] = true, ["spectrogram-requests"] = true,
            driver = true, ["speech-detector"] = true }
        if not modes[report.mode] then fail("invalid measurement mode") end
        record.mode = report.mode
        if type(report.rustflags) ~= "string" then fail("invalid compiler flags") end
        -- Keep arbitrary paths and user-defined cfg values out of stored records.
        local flags = {}
        for token in report.rustflags:gmatch("%S+") do
            if token == "-C" or token:match("^%-?C?target%-cpu=[%w_-]+$")
                or token:match("^%-?C?target%-feature=[%w_+,.-]+$")
                or token:match("^%-?C?opt%-level=[0-3sz]$") then
                flags[#flags + 1] = token
            else
                flags[#flags + 1] = "[redacted]"
            end
        end
        record.rustflags = table.concat(flags, " ")
    end
    local expected, actual = schema.versions[family], report.report_schema
    if actual == expected then return report end
    if not uint(actual) then
        actual = (actual == nil or actual == json.null) and "missing" or "invalid"
    elseif older and older[actual] then
        if not uint(report.count) then fail("invalid count") end
        older[actual](report)
        return report
    end
    fail("incompatible harness report schema (expected " .. expected .. ", got " .. actual .. ")")
end

local function valid(field, value)
    if field == "slowdown" then return time(value) and value >= 1 and value <= 100 end
    local check = checks[field] or uint
    if type(check) == "table" then return check[value] == true end
    return check(value)
end

function M.copy(source, target, bench)
    if not object(source) then fail("invalid " .. bench) end
    for field, required in pairs(schema[bench]) do
        local value = source[field]
        if value == nil or value == json.null then
            if required or (bench == "driver_pass" and value == nil) then
                if bench == "work" then fail("missing count for " .. field) end
                fail("the harness reported no " .. (labels[field] or field))
            end
            target[field] = value
        elseif bench == "driver_pass" and driver_groups[field] then
            target[field] = {}
            M.copy(value, target[field], "group")
        elseif bench == "driver_pass" and field == "seals" then
            if not array(value, object) then fail("invalid seals") end
            target.seals = {}
            for i, seal in ipairs(value) do
                target.seals[i] = {}
                M.copy(seal, target.seals[i], "seal")
            end
        elseif field == "work" then
            target.work = {}
            M.copy(value, target.work, "work")
            if target.work.recovery_halves % 2 ~= 0 then fail("incomplete recovery pair") end
        elseif field == "build" and source.engine == "whisper.cpp" and bench == "transcribe" then
            -- Native system info after the version is free text. Keep the name and the version,
            -- which decides the times as much as our own commit does.
            local build = type(value) == "string" and string.match(value, "^whisper%.cpp %d[%d.]*")
            if not build then fail("invalid build") end
            target.build = build
        elseif field == "build" and bench == "transcribe" and source.engine ~= "rost" then
            fail("invalid engine")
        elseif not valid(field, value) then
            fail("invalid " .. field)
        elseif not unrecorded[field] then
            target[field] = value
        end
    end
end

function M.expect(actual, expected)
    for field, value in pairs(expected) do
        if actual[field] ~= value then fail("the harness disagrees on " .. field) end
    end
end

-- Brokkr separates comparison arms with commas. Use + within an arm and
-- send the harness its canonical spelling. Never store arbitrary strings.
local order = { four = 1, bytes = 1, scratch16 = 2, scratch8 = 2, scratch4x16 = 2,
    scratch8x8 = 2, permanent = 2, band1 = 3, band2 = 3, band3 = 3,
    adjacent = 4, blocks = 5, trace = 6, measure = 7 }

local function settings(params)
    local value = params.experiment or "default"
    if value == "default" then return value end
    local last, names = 0, {}
    for name in value:gmatch("[^+,]+") do
        if not order[name] or order[name] <= last then fail("unknown or out of order experiment") end
        names[#names + 1] = name
        last = order[name]
    end
    if last == 0 or table.concat(names, ",") ~= value:gsub("%+", ",") then fail("invalid experiment") end
    return table.concat(names, ",")
end

function M.experiment(params, flags)
    local wanted = settings(params)
    if wanted ~= "default" then
        if flags.isa and flags.isa ~= "avx" then fail("experiments require --isa avx") end
        flags.experiment = wanted
        flags.isa = "avx"
    end
end

local stages = { [""] = true, start = true, spectrogram = true, ["spectrogram request"] = true,
    ["spectrogram rows"] = true, ["window planning"] = true, ["first convolution"] = true,
    ["second convolution"] = true, ["encoder attention"] = true, ["encoder band products"] = true,
    ["audio normalization"] = true, ["audio projection"] = true, ["audio projection rows"] = true,
    ["audio publish"] = true, ["decoder layer group"] = true, ["vocabulary scoring"] = true,
    search = true }

local function list(value, check)
    return object(value) and (next(value) == nil or array(value, check))
end

local function window(value)
    return array(value, function(loop)
        return array(loop, function(n) return uint(n) and n > 0 end)
    end)
end

function M.sandy(report, params, count)
    local wanted = settings(params)
    if wanted == "default" then
        if report.sandy ~= nil then fail("unexpected experiment") end
        return
    end
    if params.isa == nil then M.expect(report, { build = "rost-whisper, Avx" }) end
    local data = report.sandy
    if not object(data) or data.settings ~= wanted then fail("wrong experiment") end
    if not list(data.calls, object) or #data.calls ~= count then fail("invalid experiment calls") end
    local calls = {}
    for i, call in ipairs(data.calls) do
        if not list(call.bands, window) then fail("invalid bands") end
        if not uint(call.checks) or not uint(call.max_gap_us) or not stages[call.stage] then
            fail("invalid cancellation trace")
        end
        if not list(call.projections, object) then fail("invalid projections") end
        local projections = {}
        for j, p in ipairs(call.projections) do
            if not boolean(p.cold) or not uint(p.us) then fail("invalid projection") end
            projections[j] = { cold = p.cold, us = p.us }
        end
        calls[i] = { bands = call.bands, checks = call.checks, stage = call.stage,
            max_gap_us = call.max_gap_us, projections = projections }
    end
    record.sandy = { settings = wanted, calls = calls }
end

local function model_digest(params)
    -- Brokkr stores the build commit and the pinned input digests with the run.
    -- Copy only the validated model digest here so exported records identify it too.
    local model = params.model.xxhash
    if type(model) ~= "string" or #model ~= 32 or not string.find(model, "^[0-9a-f]+$") then
        fail("invalid model digest")
    end
    record.model_xxhash = model
end

function M.study(stdout, params, mode, kind)
    local report = M.decode(stdout, "study")
    local wanted = settings(params)
    M.expect(report, { mode = mode, threads_used = tonumber(params.threads), settings = wanted })
    if not build(report.build) or not array(report.cases, object) then fail("invalid study") end
    model_digest(params)
    M.sandy(report, params, 0)
    record.build = report.build
    record.threads_used = report.threads_used
    record.settings = wanted
    local cases = {}
    for i, case in ipairs(report.cases) do
        local entry = {}
        M.copy(case, entry, kind)
        if kind == "prompt_case" then entry.output = case.output end
        cases[i] = entry
    end
    record.cases = cases
    return report, cases
end

function M.speech(report, params, bench)
    M.copy(report, record, bench)
    model_digest(params)
    local threads = tonumber(params.threads)
    M.expect(record, { threads_requested = threads })
    if params.engine == "whisper.cpp" then
        for _, field in ipairs({ "threads_used", "work", "audio_cache", "encoder_weights" }) do
            if record[field] ~= nil and record[field] ~= json.null then fail("unexpected rost settings") end
        end
    else
        M.expect(record, { threads_used = threads })
        if bench == "transcribe" and (not record.work or record.work == json.null) then fail("missing work") end
    end
    if record.samples == 0 then fail("empty recording") end
    if bench == "live" or bench == "driver" then return end

    local passes = params.recording.passes[bench]
    if #record.pass_us ~= passes then
        fail("the harness reported " .. #record.pass_us .. " passes, not " .. passes)
    end
    M.sandy(report, params, passes * (params.context == "fit-then-full" and 2 or 1))
    local best = record.pass_us[1]
    for i, elapsed in ipairs(record.pass_us) do
        best = math.min(best, elapsed)
        if record.mel_us and (not record.mel_us[i] or record.mel_us[i] > elapsed) then
            fail("invalid mel_us")
        end
    end
    if record.mel_us and #record.mel_us ~= passes then fail("wrong mel_us length") end
    local margin = tonumber(params.margin)
    local positions = math.ceil(math.floor(record.samples / 160) / 2) + margin
    if params.context == "full" then positions = 1500 end
    positions = math.max(1, math.min(1500, positions))
    M.expect(record, { best_pass_us = best, beam = tonumber(params.beam),
        context = params.context, margin = margin })
    if params.engine ~= "whisper.cpp" then
        M.expect(record, { audio_cache = params["audio-cache"], encoder_weights = params["encoder-weights"] })
    end
    if bench == "encode" then
        M.expect(record, { positions = positions, frames = positions * 2, decoder_weights = "as-stored" })
    else
        M.expect(record, { engine = params.engine, fallback = params.fallback == "on", audio_context = positions })
    end
end

return M
