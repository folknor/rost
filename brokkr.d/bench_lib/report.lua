local M = {}
-- Must match report::SCHEMA in rost-bench. This is independent of timing versions.
local report_schema = 1

function M.decode(stdout)
    local report = json.decode(stdout)
    if type(report) ~= "table" or report == json.null then
        fail("the harness did not report a JSON object")
    end
    if report.report_schema ~= report_schema then
        local actual = report.report_schema
        if type(actual) ~= "number" then
            actual = (actual == nil or actual == json.null) and "missing" or "invalid"
        end
        fail("incompatible harness report schema (expected " .. report_schema .. ", got " .. actual .. ")")
    end
    return report
end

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
