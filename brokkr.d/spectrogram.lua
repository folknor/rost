-- Each pair requests exactly the same samples from the same spectrogram.
local fields = require("report")

function preflight(params)
    for _, file in ipairs({ params.model.file, params.recording.file }) do
        local why = page_cache(file, "warm")
        if why then fail(why) end
    end
end

function bench(params)
    local files = { params.model.file, params.recording.file }
    local flags = { model = files[1], recording = files[2], threads = params.threads,
        spectrogram = "true", passes = 1, beam = 1, context = "full", margin = 0,
        ["audio-cache"] = "f32", ["encoder-weights"] = "as-stored" }
    local r = binary_with({ warm = files, measured = true }, "encode", flags):ok()
    local report, cases = fields.study(r.stdout, params, "spectrogram-requests", "mel_case")
    fields.expect(report, { frames = 3000 })
    fields.expect(report, { samples = cases[#cases].samples })
    if report.samples == 0 then fail("missing spectrogram request") end
    record.frames = report.frames
    record.samples = report.samples
    if #cases ~= 2 * math.ceil(record.samples / 16000) then fail("incomplete spectrogram grid") end
    -- Both pinned models use 80 mel bins of four bytes each.
    local row = 80 * 4
    for i, case in ipairs(cases) do
        local samples = math.min(math.ceil(i / 2) * 16000, record.samples)
        local frames = math.ceil((samples + 200) / 160)
        fields.expect(case, { pass = 1, samples = samples, repeated = i % 2 == 0,
            computed_frames = frames - case.reused_frames,
            cached_read_bytes = case.reused_frames * row, fresh_bytes = case.computed_frames * row,
            scaled_bytes = frames * row, copy_read_bytes = math.min(frames, record.frames) * row,
            copy_written_bytes = record.frames * row })
    end
end
