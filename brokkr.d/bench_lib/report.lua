local M = {}
-- Must match report::SCHEMA in rost-bench. This is independent of timing versions.
-- The kernel harness uses the original report contract.
local kernel_schema = 1
local schema = require("report_schema")

function M.decode(stdout, bench)
    local expected = bench and schema.version or kernel_schema
    local report = json.decode(stdout)
    if type(report) ~= "table" or report == json.null then
        fail("the harness did not report a JSON object")
    end
    if report.report_schema ~= expected then
        local actual = report.report_schema
        if type(actual) ~= "number" then
            actual = (actual == nil or actual == json.null) and "missing" or "invalid"
        end
        fail("incompatible harness report schema (expected " .. expected .. ", got " .. actual .. ")")
    end
    return report
end

function M.copy_required(source, target, fields)
    for _, field in ipairs(fields) do
        local value = source[field]
        if value == nil or value == json.null then fail("the harness reported no " .. field) end
        target[field] = value
    end
end

local function work(counts)
    if counts == nil or counts == json.null then return nil end
    if type(counts) ~= "table" then fail("the harness reported invalid work counts") end
    local kept = {}
    for field in pairs(schema.work) do
        local count = counts[field]
        if type(count) ~= "number" then fail("missing count for " .. field) end
        kept[field] = count
    end
    return kept
end

function M.copy(source, target, bench)
    for field, required in pairs(schema[bench]) do
        local value = source[field]
        if required and (value == nil or value == json.null) then
            local label = field == "text" and "digest of the text" or field
            fail("the harness reported no " .. label)
        end
        if field == "work" then
            target.work = work(value)
        elseif field ~= "report_schema" and field ~= "text" and field ~= "passes" then
            target[field] = value
        end
    end
end

return M
