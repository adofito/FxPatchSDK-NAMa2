// Puts Neural Amp Modeler captures into a prebuilt NAM A2-Lite patch for the Polyend Endless.
//
// The template patch contains a table with empty capture slots (see examples/nam_a2/Captures.h).
// This file finds that table and fills it in. It has no dependencies and runs both in a browser
// (as `NamPatch`) and in Node (as a module), which is how examples/nam_a2/test/web_test.js checks
// it against the build script.

(function (root, factory) {
    if (typeof module === "object" && module.exports) {
        module.exports = factory();
    } else {
        root.NamPatch = factory();
    }
})(typeof self !== "undefined" ? self : this, function () {
    "use strict";

    // "NAM-A2-CAPTURES" and a terminating zero.
    const MAGIC = [78, 65, 77, 45, 65, 50, 45, 67, 65, 80, 84, 85, 82, 69, 83, 0];
    const TABLE_VERSION = 1;
    const WEIGHT_COUNT = 1871;
    const LITE_CHANNELS = 3;
    // Stands for "this capture's file does not state its loudness" (kNoLoudness in Captures.h).
    const NO_LOUDNESS = 1000;

    const KERNELS = [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6];
    const DILATIONS = [
        1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239,
    ];

    function sameNumbers(a, b) {
        return Array.isArray(a) && a.length === b.length && a.every((value, i) => value === b[i]);
    }

    // Returns the A2-Lite WaveNet model inside a parsed .nam document.
    function findLite(document) {
        let candidates = [document];
        if (document.architecture === "SlimmableContainer") {
            candidates = document.config.submodels.map((sub) => sub.model);
        }
        for (const candidate of candidates) {
            if (candidate.architecture !== "WaveNet") {
                continue;
            }
            const layers = candidate.config.layers;
            if (layers.length === 1 && layers[0].channels === LITE_CHANNELS) {
                return candidate;
            }
        }
        throw new Error(
            "it has no A2-Lite model. Download the capture in A2 format; older A1 captures do not work."
        );
    }

    // Refuses anything that is not exactly the A2 shape the engine implements.
    function checkShape(model) {
        const config = model.config;
        const array = config.layers[0];
        const problems = [];
        if (!sameNumbers(array.kernel_sizes, KERNELS)) {
            problems.push("kernel sizes differ from A2");
        }
        if (!sameNumbers(array.dilations, DILATIONS)) {
            problems.push("dilations differ from A2");
        }
        if (array.bottleneck !== undefined && array.bottleneck !== LITE_CHANNELS) {
            problems.push("bottleneck differs from the channel count");
        }
        const head = array.head;
        if (
            !head ||
            Object.keys(head).length !== 3 ||
            head.out_channels !== 1 ||
            head.kernel_size !== 16 ||
            head.bias !== true
        ) {
            problems.push("unexpected head");
        }
        const activations = Array.isArray(array.activation) ? array.activation : [null];
        for (const activation of activations) {
            if (
                !activation ||
                Object.keys(activation).length !== 2 ||
                activation.type !== "LeakyReLU" ||
                activation.negative_slope !== 0.01
            ) {
                problems.push("activation is not LeakyReLU(0.01)");
                break;
            }
        }
        if (config.head !== null && config.head !== undefined) {
            problems.push("top-level head is not supported");
        }
        const weights = model.weights;
        if (!Array.isArray(weights) || weights.length !== WEIGHT_COUNT) {
            const found = Array.isArray(weights) ? weights.length : "none";
            problems.push("expected " + WEIGHT_COUNT + " weights, found " + found);
        } else if (!weights.every((w) => typeof w === "number" && Number.isFinite(w))) {
            problems.push("the weights are not all finite numbers");
        }
        const sampleRate = model.sample_rate === undefined ? 48000 : model.sample_rate;
        if (Math.trunc(sampleRate) !== 48000) {
            problems.push("sample rate is not 48 kHz");
        }
        if (problems.length > 0) {
            throw new Error("it is not a standard A2-Lite model: " + problems.join("; "));
        }
    }

    // Reads the text of a .nam file. Returns the A2-Lite weights and what the file says about
    // itself, or throws an Error whose message completes the sentence "This file cannot be used:".
    function parseCapture(text) {
        let document;
        try {
            document = JSON.parse(text);
        } catch (error) {
            throw new Error("it is not a .nam file (the contents are not valid JSON).");
        }
        let model;
        try {
            model = findLite(document);
            checkShape(model);
        } catch (error) {
            if (error instanceof TypeError) {
                throw new Error("it does not have the structure of a .nam file.");
            }
            throw error;
        }
        const own = model.metadata || {};
        const container = document.metadata || {};
        const stated = own.loudness;
        const usable = typeof stated === "number" && Number.isFinite(stated);
        const text_ = (value) => (typeof value === "string" && value.trim() ? value.trim() : null);
        return {
            weights: Float32Array.from(model.weights),
            loudnessDb: usable ? stated : null,
            name: text_(container.name) || text_(own.name),
            modeledBy: text_(container.modeled_by) || text_(own.modeled_by),
            gear: text_(container.gear_model) || text_(container.gear_make),
            gearType: text_(container.gear_type),
        };
    }

    // Finds the capture table in a template patch. `bytes` is a Uint8Array.
    function findTable(bytes) {
        const offsets = [];
        for (let i = 0; i + MAGIC.length <= bytes.length; ++i) {
            let match = true;
            for (let j = 0; j < MAGIC.length; ++j) {
                if (bytes[i + j] !== MAGIC[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                offsets.push(i);
            }
        }
        if (offsets.length !== 1) {
            throw new Error("This is not a NAM A2-Lite template patch.");
        }
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const header = offsets[0] + MAGIC.length;
        if (header + 16 > bytes.length) {
            throw new Error("The template patch is cut short.");
        }
        const table = {
            version: view.getUint32(header, true),
            maxCaptures: view.getUint32(header + 4, true),
            weightCount: view.getUint32(header + 8, true),
            countOffset: header + 12,
        };
        if (table.version !== TABLE_VERSION || table.weightCount !== WEIGHT_COUNT) {
            throw new Error("The template patch is a version this page does not understand.");
        }
        if (table.maxCaptures < 1 || table.maxCaptures > 64) {
            throw new Error("The template patch is damaged.");
        }
        table.loudnessOffset = table.countOffset + 4;
        table.weightsOffset = table.loudnessOffset + 4 * table.maxCaptures;
        const end = table.weightsOffset + 4 * table.maxCaptures * WEIGHT_COUNT;
        if (end > bytes.length) {
            throw new Error("The template patch is cut short.");
        }
        return table;
    }

    // Returns a copy of the template with the captures (from parseCapture) in its slots, in order.
    function buildPatch(templateBytes, captures) {
        const table = findTable(templateBytes);
        if (captures.length < 1) {
            throw new Error("Add at least one capture.");
        }
        if (captures.length > table.maxCaptures) {
            throw new Error("A patch holds at most " + table.maxCaptures + " captures.");
        }
        const patch = new Uint8Array(templateBytes);
        const view = new DataView(patch.buffer);
        view.setUint32(table.countOffset, captures.length, true);
        for (let slot = 0; slot < table.maxCaptures; ++slot) {
            const capture = captures[slot];
            let loudness = 0;
            if (capture) {
                loudness = capture.loudnessDb === null ? NO_LOUDNESS : capture.loudnessDb;
            }
            view.setFloat32(table.loudnessOffset + 4 * slot, loudness, true);
            const base = table.weightsOffset + 4 * WEIGHT_COUNT * slot;
            for (let i = 0; i < WEIGHT_COUNT; ++i) {
                view.setFloat32(base + 4 * i, capture ? capture.weights[i] : 0, true);
            }
        }
        return patch;
    }

    return { parseCapture, findTable, buildPatch, WEIGHT_COUNT };
});
