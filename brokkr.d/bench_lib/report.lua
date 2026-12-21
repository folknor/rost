local M = {}

local work_fields = { "windows", "overlap_frames", "fallbacks", "recovery_halves",
    "recovery_failures", "computed_frames", "reused_frames" }

function M.copy_required(source, target, fields)
    for _, field in ipairs(fields) do
        local value = source[field]
        if value == nil or value == json.null then fail("the harness reported no " .. field) end
        target[field] = value
    end
end

function M.copy_optional(source, target, fields)
    for _, field in ipairs(fields) do
        target[field] = source[field]
    end
end

function M.work(counts)
    if counts == nil or counts == json.null then return nil end
    if type(counts) ~= "table" then fail("the harness reported invalid work counts") end
    local kept = {}
    for _, field in ipairs(work_fields) do
        local count = counts[field]
        if type(count) ~= "number" then fail("missing count for " .. field) end
        kept[field] = count
    end
    return kept
end

return M
