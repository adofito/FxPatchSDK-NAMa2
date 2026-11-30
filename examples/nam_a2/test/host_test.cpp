// Desktop check of the A2-Lite engine against an independent NumPy reference, and a measurement
// of the error added by half-float history.
//
// Run from the repository root:
//   python3 examples/nam_a2/tools/nam_to_captures.py /tmp/captures.cpp capture.nam
//   python3 examples/nam_a2/test/make_reference.py capture.nam /tmp/in.f32 /tmp/ref.f32
//   g++ -std=c++20 -O2 -Iexamples/nam_a2 -o /tmp/host_test
//       examples/nam_a2/test/host_test.cpp /tmp/captures.cpp    (one command, on one line)
//   /tmp/host_test /tmp/in.f32 /tmp/ref.f32

#include "../A2Lite.h"
#include "../Captures.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace
{
std::vector<float> readFloats(const char* path)
{
    std::vector<float> values;
    if (std::FILE* file = std::fopen(path, "rb"))
    {
        float chunk[4096];
        size_t count;
        while ((count = std::fread(chunk, sizeof(float), 4096, file)) > 0)
        {
            values.insert(values.end(), chunk, chunk + count);
        }
        std::fclose(file);
    }
    return values;
}

std::vector<float> runEngine(const std::vector<float>& in, int halfFromDilation, int block,
                             bool newestFromInput)
{
    static a2lite::Engine engine;
    std::vector<uint32_t> state(a2lite::stateBytes(halfFromDilation) / 4 + 1);
    engine.loadWeights(kCaptureTable.weights[0]);
    engine.setState(state.data(), halfFromDilation);
    engine.setNewestTapFromInput(newestFromInput);
    engine.prewarm();
    std::vector<float> out(in.size());
    for (size_t start = 0; start < in.size(); start += block)
    {
        const int n = static_cast<int>(std::min<size_t>(block, in.size() - start));
        engine.process(in.data() + start, out.data() + start, n);
    }
    return out;
}

// Error-to-signal ratio in dB.
double esrDb(const std::vector<float>& reference, const std::vector<float>& test)
{
    double error = 0.0;
    double power = 0.0;
    for (size_t i = 0; i < reference.size(); ++i)
    {
        const double d = static_cast<double>(test[i]) - reference[i];
        error += d * d;
        power += static_cast<double>(reference[i]) * reference[i];
    }
    return 10.0 * std::log10(error / power);
}

// Largest error, in dB relative to full scale of the reference output.
double peakErrorDb(const std::vector<float>& reference, const std::vector<float>& test)
{
    double peak = 0.0;
    double worst = 0.0;
    for (size_t i = 0; i < reference.size(); ++i)
    {
        peak = std::max(peak, std::fabs(static_cast<double>(reference[i])));
        worst = std::max(worst, std::fabs(static_cast<double>(test[i]) - reference[i]));
    }
    return 20.0 * std::log10(worst / peak);
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::printf("usage: host_test input.f32 reference.f32\n");
        return 1;
    }
    const std::vector<float> in = readFloats(argv[1]);
    const std::vector<float> reference = readFloats(argv[2]);
    if (in.empty() || in.size() != reference.size())
    {
        std::printf("could not read matching input and reference files\n");
        return 1;
    }

    double peak = 0.0;
    for (float value : reference)
    {
        peak = std::max(peak, std::fabs(static_cast<double>(value)));
    }
    std::printf("weights: %d, reference output peak: %.4f\n", a2lite::kWeightCount, peak);

    struct Case
    {
        const char* name;
        int halfFromDilation;
        int block;
        bool newestFromInput = false;
    };
    const Case cases[] = {
        { "float history, block 64", a2lite::kNoHalf, 64 },
        { "float history, block 96", a2lite::kNoHalf, 96 },
        { "float history, block 7", a2lite::kNoHalf, 7 },
        { "half for dilation >= 239", 239, 64 },
        { "half for dilation >= 101", 101, 64 },
        { "half for dilation >= 41", 41, 64 },
        { "half for dilation >= 17", 17, 64 },
        { "half for every layer", 1, 64 },
        { "float, newest tap direct", a2lite::kNoHalf, 64, true },
        { "float, direct, block 7", a2lite::kNoHalf, 7, true },
        { "half >= 41, newest direct", 41, 64, true },
        { "half everywhere, direct", 1, 64, true },
        { "half everywhere, direct, 7", 1, 7, true },
    };
    std::printf("%-28s %10s %12s %12s\n", "case", "state KB", "ESR dB", "peak err dB");
    bool ok = true;
    for (const Case& c : cases)
    {
        const std::vector<float> out =
          runEngine(in, c.halfFromDilation, c.block, c.newestFromInput);
        const double esr = esrDb(reference, out);
        std::printf("%-28s %10.1f %12.1f %12.1f\n", c.name,
                    static_cast<double>(a2lite::stateBytes(c.halfFromDilation)) / 1024.0, esr,
                    peakErrorDb(reference, out));
        if (c.halfFromDilation == a2lite::kNoHalf && esr > -100.0)
        {
            ok = false;
        }
    }
    std::printf(ok ? "PASS: float history matches the reference\n"
                   : "FAIL: float history does not match the reference\n");
    return ok ? 0 : 1;
}
