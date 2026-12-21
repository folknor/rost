local replay = require("live_replay")
preflight = replay.preflight

function bench(params)
    return replay.bench(params, true)
end
