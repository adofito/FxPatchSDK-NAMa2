// Checks the web page's generator (docs/nam_patch.js) against the build script: filling the
// template with captures must give exactly the bytes that building with those captures gives.
//
// Run from the repository root, with the template up to date:
//   examples/nam_a2/build.sh --template
//   examples/nam_a2/build.sh first.nam second.nam
//   node examples/nam_a2/test/web_test.js build/nam_a2/nam_a2_*.endl first.nam second.nam

"use strict";

const fs = require("fs");
const path = require("path");
const NamPatch = require(path.join(__dirname, "../../../docs/nam_patch.js"));

const [builtPath, ...capturePaths] = process.argv.slice(2);
if (!builtPath || capturePaths.length === 0) {
    console.error("usage: web_test.js built.endl capture.nam [another.nam ...]");
    process.exit(2);
}

const template = new Uint8Array(
    fs.readFileSync(path.join(__dirname, "../../../docs/nam_a2_template.endl"))
);
const built = new Uint8Array(fs.readFileSync(builtPath));
const captures = capturePaths.map((file) => NamPatch.parseCapture(fs.readFileSync(file, "utf8")));
const made = NamPatch.buildPatch(template, captures);

let failures = 0;
function check(condition, message) {
    console.log((condition ? "ok   " : "FAIL ") + message);
    if (!condition) {
        ++failures;
    }
}

let firstDifference = -1;
for (let i = 0; i < Math.max(made.length, built.length); ++i) {
    if (made[i] !== built[i]) {
        firstDifference = i;
        break;
    }
}
check(
    made.length === built.length && firstDifference < 0,
    "page output is identical to the build script's patch (" +
        made.length + " bytes" + (firstDifference < 0 ? "" : ", first difference at " + firstDifference) + ")"
);

// The template itself must be left untouched.
const table = NamPatch.findTable(template);
check(new DataView(template.buffer).getUint32(table.countOffset, true) === 0, "template is not modified");

// Files that must be refused, each with a message rather than a crash.
function refuses(text, description) {
    try {
        NamPatch.parseCapture(text);
        check(false, "refuses " + description);
    } catch (error) {
        check(!(error instanceof TypeError) && error.message.length > 0, "refuses " + description + ": " + error.message);
    }
}
const good = JSON.parse(fs.readFileSync(capturePaths[0], "utf8"));
const clone = () => JSON.parse(JSON.stringify(good));
refuses("this is not json", "a file that is not JSON");
refuses("{}", "an empty document");
refuses('{"architecture":"SlimmableContainer","config":{}}', "a container without models");
{
    const d = clone();
    d.config.submodels = d.config.submodels.filter((s) => s.model.config.layers[0].channels !== 3);
    refuses(JSON.stringify(d), "a capture with only an A2-Full model");
}
{
    const d = clone();
    d.config.submodels[0].model.weights.pop();
    refuses(JSON.stringify(d), "a model with a weight missing");
}
{
    const d = clone();
    d.config.submodels[0].model.config.layers[0].dilations[3] = 16;
    refuses(JSON.stringify(d), "a model with different dilations");
}
{
    const d = clone();
    d.config.submodels[0].model.config.layers[0].activation[5] = { type: "Tanh" };
    refuses(JSON.stringify(d), "a model with a different activation");
}
{
    const d = clone();
    d.config.submodels[0].model.weights[10] = "x";
    refuses(JSON.stringify(d), "a model with a weight that is not a number");
}

// Limits.
function throws(action, description) {
    try {
        action();
        check(false, description);
    } catch (error) {
        check(true, description + ": " + error.message);
    }
}
throws(() => NamPatch.buildPatch(template, []), "refuses to build with no captures");
throws(
    () => NamPatch.buildPatch(template, new Array(table.maxCaptures + 1).fill(captures[0])),
    "refuses more captures than there are slots"
);
throws(() => NamPatch.findTable(new Uint8Array(1000)), "refuses a file that is not a template");
check(
    NamPatch.buildPatch(template, new Array(table.maxCaptures).fill(captures[0])).length === template.length,
    "fills every slot (" + table.maxCaptures + ")"
);

console.log(failures === 0 ? "PASS" : failures + " check(s) FAILED");
process.exit(failures === 0 ? 0 : 1);
