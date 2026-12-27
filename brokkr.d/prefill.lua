-- One projection per audio length. Only the decoder's prompt call is in pass_us.
local fields = require("report")

function preflight(params)
    local why = page_cache(params.model.file, "warm")
    if why then fail(why) end
end

function bench(params)
    local flags = { model = params.model.file, threads = params.threads, prefill = "true",
        passes = 5, beam = 1, context = "full", margin = 0,
        ["audio-cache"] = "f32", ["encoder-weights"] = "as-stored" }
    fields.experiment(params, flags)
    local r = binary_with({ warm = { params.model.file }, measured = true }, "encode", flags):ok()
    local report, cases = fields.study(r.stdout, params, "prompt-prefill", "prompt_case")
    fields.expect(report, { audio_cache = "f32" })
    record.audio_cache = report.audio_cache
    if #cases ~= 8 then fail("incomplete prompt grid") end
    local outputs = {}
    for _, positions in ipairs({ 300, 1372 }) do
        for _, rows in ipairs({ 36, 37, 97, 192 }) do
            local case = cases[#outputs + 1]
            fields.expect(case, { positions = positions, rows = rows })
            if #case.pass_us ~= flags.passes then fail("wrong prompt pass count") end
            outputs[#outputs + 1] = case.output
        end
    end
    return table.concat(outputs, ":")
end
