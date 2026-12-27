local fields = require("report")

local function inputs(params, keys)
    local files, seen, order = { params.model.file, params.vad.file }, {}, {}
    local clips = {}
    for i, name in ipairs(keys.clips) do clips[name] = params.clips[i].file end
    for i, name in ipairs(params.plan.order) do
        if not clips[name] then fail("missing plan input " .. name) end
        order[i] = clips[name]
        if not seen[name] then
            files[#files + 1] = clips[name]
            seen[name] = true
        end
    end
    return files, order
end

function preflight(params, keys)
    local files = inputs(params, keys)
    for _, file in ipairs(files) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

local function sum(total, a, b)
    if total.count ~= a.count + b.count or total.worker_us ~= a.worker_us + b.worker_us then
        fail("inconsistent prediction totals")
    end
end

local function together(...)
    local values = {...}
    for i = 2, #values do
        if (values[1] == json.null) ~= (values[i] == json.null) then fail("incomplete timing") end
    end
end

local function replay(pass, plan, samples)
    local kept = {}
    fields.copy(pass, kept, "driver_pass")
    kept.text = pass.text
    together(kept.final_start_us, kept.final_duration_us, kept.final_predicted)
    together(kept.preview_start_us, kept.preview_finish_us, kept.preview_cancelled,
        kept.preview_from, kept.preview_to)
    together(kept.visible_us, kept.visible_from, kept.visible_to)
    if kept.preview_start_us ~= json.null and (kept.preview_finish_us < kept.preview_start_us
        or kept.preview_from >= kept.preview_to or kept.preview_to > samples) then
        fail("invalid preview")
    end
    if kept.visible_us ~= json.null and (kept.visible_from >= kept.visible_to
        or kept.visible_to > samples or kept.visible_us > kept.confirmed_us) then
        fail("invalid visible change")
    end
    sum(kept.started, kept.completed, kept.cancelled)
    sum(kept.completed, kept.committed, kept.discarded)
    sum(kept.discarded, kept.shown_discarded, kept.unused)
    local peak = 0
    for i, seal in ipairs(kept.seals) do
        if seal.last ~= (i == #kept.seals) or seal.through > samples then fail("invalid seal") end
        peak = math.max(peak, seal.waiting)
    end
    if kept.sealed_peak ~= peak or kept.done_us < kept.confirmed_us then fail("invalid replay") end
    if kept.refused_sample ~= json.null then
        if not kept.refused_sample or kept.refused_sample >= samples then fail("invalid refusal") end
    elseif plan.quiet > 0 then
        if kept.paused_us == json.null or kept.quiet_start_us == json.null
            or kept.paused_us <= kept.quiet_start_us then fail("missing pause") end
        if plan.after > 0 then
            if kept.resume_us == json.null or kept.unpaused_us == json.null or kept.speech_us == json.null
                or kept.paused_us > kept.resume_us or kept.unpaused_us < kept.resume_us
                or kept.speech_us <= kept.resume_us then fail("invalid resumption") end
        elseif kept.endpoint_us == json.null or kept.endpoint_us < kept.paused_us then
            fail("invalid endpoint")
        end
    end
    return kept
end

function bench(params, keys)
    local files, order = inputs(params, keys)
    local plan = params.plan
    local r = binary_with({ warm = files, measured = true }, "driver", {
        model = params.model.file, silero = params.vad.file, threads = params.threads,
        recording = order, repeats = plan.repeats, ["quiet-frames"] = plan.quiet,
        ["resume-clips"] = plan.after, ends = params.ends, passes = plan.passes,
    }):ok()
    local report = fields.decode(r.stdout, "driver")
    fields.speech(report, params, "driver")
    fields.expect(record, { mode = "driver", ends = params.ends == "on", repeats = plan.repeats,
        quiet_frames = plan.quiet, resume_clips = plan.after })
    if #report.passes ~= plan.passes then fail("wrong replay count") end
    local verdict, refused
    record.passes = {}
    for i, pass in ipairs(report.passes) do
        local kept = replay(pass, plan, report.samples)
        if not record.ends and plan.quiet > 0 and kept.started.count > 0 then fail("unexpected prediction") end
        record.passes[i] = kept
        if kept.refused_sample ~= json.null then
            refused = true
        elseif verdict and verdict ~= kept.text then
            fail("different final digests for complete replays")
        else
            verdict = kept.text
        end
    end
    if refused then return "refused" end
    return verdict
end
