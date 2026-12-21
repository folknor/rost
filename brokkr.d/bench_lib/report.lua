local M = {}
-- The versions and fields come from the report structs in rost-bench, through its schema command.
-- They are independent of the benches' timing versions.
local schema = require("report_schema")

-- These say what the harness computed, for the verdict and the script. The record does not get them.
local UNRECORDED = { report_schema = true, text = true, output = true, passes = true }
local LABELS = { text = "digest of the text", output = "digest of the output" }

-- Reads a report of `family`, "speech" or "kernel". `older` can have a function for an older version,
-- which turns such a report into one of today's.
function M.decode(stdout, family, older)
    local report = json.decode(stdout)
    if type(report) ~= "table" or report == json.null then
        fail("the harness did not report a JSON object")
    end
    local expected, actual = schema.versions[family], report.report_schema
    if actual == expected then return report end
    if type(actual) ~= "number" then
        actual = (actual == nil or actual == json.null) and "missing" or "invalid"
    elseif older and older[actual] then
        older[actual](report)
        return report
    end
    fail("incompatible harness report schema (expected " .. expected .. ", got " .. actual .. ")")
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
            fail("the harness reported no " .. (LABELS[field] or field))
        end
        if field == "work" then
            target.work = work(value)
        elseif not UNRECORDED[field] then
            target[field] = value
        end
    end
end

return M
