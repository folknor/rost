// Runs the tests of roest's speech detection as WebAssembly, for wasm32-unknown-unknown, which is what
// a browser gets. In the Linux workflow cargo calls it as the runner of that target, with the compiled
// tests. brokkr check only compiles them, since it takes no runner and wants a report from the tests.
//
// Such a module has no files, arguments or output, so crates/roest/src/fixtures/host.rs asks for the
// model here and writes here. A test that fails ends the module with a trap.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";

// The tests that use the model. If one did not run, the rest would say little.
const expected = [
  "silero_gives_what_onnx_runtime_gave",
  "streams_do_not_affect_each_other_and_forget_bad_audio",
  "the_endpointer_hears_where_the_signal_ends",
  "the_transform_is_the_product_with_the_basis_in_the_file",
];

const [file, ...options] = process.argv.slice(2);
// Every test runs, whatever is asked for, so refuse to be asked for anything.
if (!file || options.length > 0) {
  console.error(`usage: wasm-tests.mjs TESTS.wasm, cannot do: ${options.join(" ")}`);
  process.exit(2);
}

const folder = process.env.ROST_TEST_VAD_MODEL_DIR || join(import.meta.dirname, "../models/vad");
const model = readFileSync(join(folder, "silero_vad.onnx"));

let line = [];
const lines = [];
const imports = {
  roest_tests: {
    model_byte: (at) => model[at] ?? -1,
    write: (byte) => {
      if (byte !== 10) {
        line.push(byte);
        return;
      }
      lines.push(Buffer.from(line).toString("utf8"));
      console.log(lines.at(-1));
      line = [];
    },
  },
};

const { instance } = await WebAssembly.instantiate(readFileSync(file), imports);
// The arguments of C's main, of which there are none.
const status = instance.exports.main(0, 0);
if (status !== 0) {
  console.error(`the tests returned ${status}`);
  process.exit(1);
}
const passed = lines.filter((text) => text.startsWith("passed ")).map((text) => text.slice(7));
if (!isDeepStrictEqual(passed.sort(), expected.sort())) {
  console.error(`expected each of these to pass once: ${expected.join(", ")}`);
  process.exit(1);
}
console.log("wasm tests ok");
