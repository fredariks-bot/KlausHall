#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <atomic>

namespace
{
constexpr float kPi = juce::MathConstants<float>::pi;
constexpr float kTwoPi = juce::MathConstants<float>::twoPi;

class EnvelopeFollower
{
public:
    void prepare(double sampleRate, float attackMs = 8.0f, float releaseMs = 220.0f) noexcept
    {
        const double sr = std::max(1.0, sampleRate);
        attackCoeff = std::exp(-1.0f / (std::max(0.5f, attackMs) * 0.001f * static_cast<float>(sr)));
        releaseCoeff = std::exp(-1.0f / (std::max(1.0f, releaseMs) * 0.001f * static_cast<float>(sr)));
        env = 0.0f;
    }

    void reset() noexcept
    {
        env = 0.0f;
    }

    float process(float x) noexcept
    {
        const float rect = std::abs(x);
        const float coeff = (rect > env) ? attackCoeff : releaseCoeff;
        env = coeff * env + (1.0f - coeff) * rect;
        return env;
    }

private:
    float attackCoeff = 0.99f;
    float releaseCoeff = 0.9995f;
    float env = 0.0f;
};

class ModulatedDelayLine
{
public:
    void prepare(double sampleRate, float maxDelaySeconds)
    {
        sr = std::max(1.0, sampleRate);
        const int maxSamples = std::max(16, static_cast<int>(std::ceil(maxDelaySeconds * sr)) + 8);
        buffer.assign(static_cast<size_t>(maxSamples), 0.0f);
        writeIndex = 0;
        clear();
    }

    void clear()
    {
        std::fill(buffer.begin(), buffer.end(), 0.0f);
    }

    void pushSample(float sample) noexcept
    {
        buffer[writeIndex] = sample;
        writeIndex = (writeIndex + 1) % buffer.size();
    }

    float readAtWrapped(float wrappedPos) const noexcept
    {
        const size_t n = buffer.size();
        const float floored = std::floor(wrappedPos);
        const size_t idx0 = static_cast<size_t>(floored) % n;
        const size_t idxm1 = (idx0 + n - 1) % n;
        const size_t idx1 = (idx0 + 1) % n;
        const size_t idx2 = (idx0 + 2) % n;

        const float t = std::clamp(wrappedPos - floored, 0.0f, 1.0f);

        const float ym1 = buffer[idxm1];
        const float y0  = buffer[idx0];
        const float y1  = buffer[idx1];
        const float y2  = buffer[idx2];

        const float c0 = y0;
        const float c1 = 0.5f * (y1 - ym1);
        const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
        const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);

        return ((c3 * t + c2) * t + c1) * t + c0;
    }

    float readDelaySamples(float delaySamples) const noexcept
    {
        const float maxD = static_cast<float>(buffer.size() - 4);
        const float clamped = std::clamp(delaySamples, 2.0f, std::max(2.0f, maxD));

        const float sizeF = static_cast<float>(buffer.size());
        float wrapped = std::fmod(static_cast<float>(writeIndex) - clamped, sizeF);
        if (wrapped < 0.0f)
            wrapped += sizeF;
        if (wrapped >= sizeF)
            wrapped = 0.0f;

        return readAtWrapped(wrapped);
    }

private:
    double sr = 44100.0;
    std::vector<float> buffer;
    size_t writeIndex = 0;
};

class ShimmerOctaveUp
{
public:
    void prepare(double sampleRate)
    {
        sr = std::max(1.0, sampleRate);
        const int maxSamples = std::max(64, static_cast<int>(std::ceil(0.16 * sr)) + 16);
        ring.assign(static_cast<size_t>(maxSamples), 0.0f);
        writePos = 0;

        grainLenSamples = std::max(128.0f, 0.048f * static_cast<float>(sr));
        phaseA = 0.0f;
        phaseB = 0.5f;
        reset();
    }

    void reset() noexcept
    {
        std::fill(ring.begin(), ring.end(), 0.0f);
        writePos = 0;
        phaseA = 0.0f;
        phaseB = 0.5f;
    }

    float process(float x) noexcept
    {
        const size_t n = ring.size();
        ring[writePos] = x;

        const float inc = 1.0f / grainLenSamples;
        phaseA += inc;
        if (phaseA >= 1.0f)
            phaseA -= 1.0f;

        phaseB = phaseA + 0.5f;
        if (phaseB >= 1.0f)
            phaseB -= 1.0f;

        const float sA = readGrain(phaseA);
        const float sB = readGrain(phaseB);

        const float wA = 0.5f * (1.0f - std::cos(kTwoPi * phaseA));
        const float wB = 0.5f * (1.0f - std::cos(kTwoPi * phaseB));

        writePos = (writePos + 1) % n;
        return sA * wA + sB * wB;
    }

private:
    float readGrain(float phase) const noexcept
    {
        const size_t n = ring.size();
        const float delay = 4.0f + (1.0f - phase) * grainLenSamples;
        const float sizeF = static_cast<float>(n);

        float wrapped = std::fmod(static_cast<float>(writePos) - delay, sizeF);
        if (wrapped < 0.0f)
            wrapped += sizeF;
        if (wrapped >= sizeF)
            wrapped = 0.0f;

        const float floored = std::floor(wrapped);
        const size_t idx0 = static_cast<size_t>(floored) % n;
        const size_t idx1 = (idx0 + 1) % n;
        const float frac = std::clamp(wrapped - floored, 0.0f, 1.0f);

        return ring[idx0] + frac * (ring[idx1] - ring[idx0]);
    }

    double sr = 44100.0;
    std::vector<float> ring;
    size_t writePos = 0;
    float grainLenSamples = 2116.0f;
    float phaseA = 0.0f;
    float phaseB = 0.5f;
};

class OnePoleLowCut
{
public:
    void setCutoff(double sampleRate, float cutoffHz) noexcept
    {
        const double safeSr = std::max(1.0, sampleRate);
        const float fc = std::clamp(cutoffHz, 10.0f, static_cast<float>(safeSr) * 0.45f);
        pole = std::clamp(std::exp(-kTwoPi * fc / static_cast<float>(safeSr)), 0.0f, 0.9999f);
    }

    void reset() noexcept
    {
        xPrev = 0.0f;
        yPrev = 0.0f;
    }

    float process(float x) noexcept
    {
        const float y = pole * (yPrev + x - xPrev);
        xPrev = x;
        yPrev = y;
        return y;
    }

private:
    float pole = 0.98f;
    float xPrev = 0.0f;
    float yPrev = 0.0f;
};

class AllpassStage
{
public:
    void prepare(double sampleRate, float delayMs, float gain = 0.55f)
    {
        sr = std::max(1.0, sampleRate);
        coeff = std::clamp(gain, -0.85f, 0.85f);
        const int samples = std::max(2, static_cast<int>(std::round(delayMs * 0.001 * sr)));
        line.assign(static_cast<size_t>(samples), 0.0f);
        idx = 0;
        clear();
    }

    void clear()
    {
        std::fill(line.begin(), line.end(), 0.0f);
    }

    float process(float x) noexcept
    {
        const float delayed = line[idx];
        const float v = x + coeff * delayed;
        line[idx] = v;
        idx = (idx + 1) % line.size();
        return delayed - coeff * v;
    }

private:
    double sr = 44100.0;
    float coeff = 0.55f;
    std::vector<float> line;
    size_t idx = 0;
};

class LongHallEngine
{
public:
    using SmoothedFloat = juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear>;

    void prepare(double sampleRate, int /*samplesPerBlock*/)
    {
        sr = std::max(1.0, sampleRate);
        constexpr double rampSec = 0.025;

        duckEnv.prepare(sr, 8.0f, 220.0f);
        duckAmountSmoothed.reset(sr, rampSec);
        duckAmountSmoothed.setCurrentAndTargetValue(0.0f);

        preDelay.prepare(sr, 0.300f);
        preDelaySamplesSmoothed.reset(sr, rampSec);
        preDelaySamplesSmoothed.setCurrentAndTargetValue(0.020f * static_cast<float>(sr));

        lpFeedbackAlphaSmoothed.reset(sr, rampSec);
        lpFeedbackAlphaSmoothed.setCurrentAndTargetValue(0.65f);

        lowCutHzSmoothed.reset(sr, rampSec);
        lowCutHzSmoothed.setCurrentAndTargetValue(90.0f);
        lastLowCutHz = -1.0f;

        shimmerMixSmoothed.reset(sr, rampSec);
        shimmerMixSmoothed.setCurrentAndTargetValue(0.0f);

        modAmountSamplesSmoothed.reset(sr, rampSec);
        modAmountSamplesSmoothed.setCurrentAndTargetValue(0.30f * 0.0022f * static_cast<float>(sr));

        inputScaleSmoothed.reset(sr, 0.015);
        inputScaleSmoothed.setCurrentAndTargetValue(1.0f);

        stereoWidthSmoothed.reset(sr, rampSec);
        stereoWidthSmoothed.setCurrentAndTargetValue(1.15f);

        dryWetSmoothed.reset(sr, rampSec);
        dryWetSmoothed.setCurrentAndTargetValue(0.45f);

        outputGainSmoothed.reset(sr, rampSec);
        outputGainSmoothed.setCurrentAndTargetValue(1.0f);

        constexpr std::array<float, 4> fdnBaseMs { 67.3f, 89.7f, 113.1f, 139.9f };
        constexpr std::array<float, 4> lfoRatesHz { 0.11f, 0.17f, 0.23f, 0.29f };

        for (size_t i = 0; i < 4; ++i)
        {
            fdnLines[i].prepare(sr, 0.350f);
            shimmerShifters[i].prepare(sr);
            baseDelaySamples[i] = fdnBaseMs[i] * 0.001f * static_cast<float>(sr);
            lfoPhase[i] = static_cast<float>(i) * 0.5f * kPi;
            lfoInc[i] = kTwoPi * lfoRatesHz[i] / static_cast<float>(sr);
            lpState[i] = 0.0f;
            lowCutFilters[i].reset();

            channelGainSmoothed[i].reset(sr, rampSec);
            channelGainSmoothed[i].setCurrentAndTargetValue(0.92f);
        }

        apL1.prepare(sr, 13.7f, 0.62f);
        apL2.prepare(sr, 29.3f, 0.58f);
        apR1.prepare(sr, 17.9f, 0.62f);
        apR2.prepare(sr, 33.1f, 0.58f);

        reset();
    }

    void reset()
    {
        duckEnv.reset();
        preDelay.clear();
        for (size_t i = 0; i < 4; ++i)
        {
            fdnLines[i].clear();
            shimmerShifters[i].reset();
            lpState[i] = 0.0f;
            lowCutFilters[i].reset();
        }
        apL1.clear();
        apL2.clear();
        apR1.clear();
        apR2.clear();
        lastLowCutHz = -1.0f;
        meterDuckGain.store(1.0f, std::memory_order_relaxed);
        meterWetLevel.store(0.0f, std::memory_order_relaxed);
    }

    void setParameters(float decaySeconds, float preDelayMs, float damping, float lowCutHz,
                       float shimmerAmount, float modDepth, bool freezeActive, float width,
                       float duckAmount, float mix, float outputDb) noexcept
    {
        const float clampedDecay = std::clamp(decaySeconds, 0.5f, 30.0f);
        const float targetPreDelay = std::clamp(preDelayMs * 0.001f * static_cast<float>(sr),
                                                2.0f, static_cast<float>(sr) * 0.25f);
        const float clampedDamp = std::clamp(damping, 0.0f, 1.0f);
        const float clampedLowCut = std::clamp(lowCutHz, 20.0f, 500.0f);
        const float shimmerScale = freezeActive ? 0.20f : 0.55f;
        const float targetShimmer = std::clamp(shimmerAmount, 0.0f, 1.0f) * shimmerScale;
        const float targetMod = std::clamp(modDepth, 0.0f, 1.0f) * (0.0022f * static_cast<float>(sr));
        const float targetWidth = std::clamp(width, 0.0f, 2.0f);
        const float targetDuck = std::clamp(duckAmount, 0.0f, 1.0f);
        const float targetMix = std::clamp(mix, 0.0f, 1.0f);
        const float clampedOutputDb = std::clamp(outputDb, -24.0f, 12.0f);
        const float targetOutputGain = juce::Decibels::decibelsToGain(clampedOutputDb);

        preDelaySamplesSmoothed.setTargetValue(targetPreDelay);
        lowCutHzSmoothed.setTargetValue(clampedLowCut);
        shimmerMixSmoothed.setTargetValue(targetShimmer);
        modAmountSamplesSmoothed.setTargetValue(targetMod);
        inputScaleSmoothed.setTargetValue(freezeActive ? 0.0f : 1.0f);
        stereoWidthSmoothed.setTargetValue(targetWidth);
        duckAmountSmoothed.setTargetValue(targetDuck);
        dryWetSmoothed.setTargetValue(targetMix);
        outputGainSmoothed.setTargetValue(targetOutputGain);

        const float targetAlpha = freezeActive
            ? 0.25f
            : std::clamp(0.92f - 0.72f * clampedDamp, 0.15f, 0.96f);
        lpFeedbackAlphaSmoothed.setTargetValue(targetAlpha);

        const float rt60 = clampedDecay * 1.35f;
        for (size_t i = 0; i < 4; ++i)
        {
            if (freezeActive)
            {
                channelGainSmoothed[i].setTargetValue(1.0f);
            }
            else
            {
                const float tDelaySec = baseDelaySamples[i] / static_cast<float>(sr);
                const float rawGain = std::pow(10.0f, (-3.0f * tDelaySec) / std::max(0.2f, rt60));
                channelGainSmoothed[i].setTargetValue(std::clamp(rawGain, 0.55f, 0.9982f));
            }
        }
    }

    void process(juce::AudioBuffer<float>& buffer) noexcept
    {
        const int numCh = buffer.getNumChannels();
        const int numSamples = buffer.getNumSamples();
        if (numCh <= 0 || numSamples <= 0)
            return;

        float* leftPtr = buffer.getWritePointer(0);
        float* rightPtr = (numCh > 1) ? buffer.getWritePointer(1) : nullptr;

        constexpr float wetMakeupGain = 2.4f;
        float minDuckGain = 1.0f;
        float peakWet = 0.0f;

        for (int n = 0; n < numSamples; ++n)
        {
            const float currentPreDelay = preDelaySamplesSmoothed.getNextValue();
            const float currentAlpha    = lpFeedbackAlphaSmoothed.getNextValue();
            const float currentLowCutHz = lowCutHzSmoothed.getNextValue();
            const float currentShimmer  = shimmerMixSmoothed.getNextValue();
            const float currentMod      = modAmountSamplesSmoothed.getNextValue();
            const float currentInScale  = inputScaleSmoothed.getNextValue();
            const float currentWidth    = stereoWidthSmoothed.getNextValue();
            const float currentDuck     = duckAmountSmoothed.getNextValue();
            const float currentMix      = dryWetSmoothed.getNextValue();
            const float currentOutGain  = outputGainSmoothed.getNextValue();

            if (std::abs(currentLowCutHz - lastLowCutHz) > 0.05f)
            {
                for (size_t i = 0; i < 4; ++i)
                    lowCutFilters[i].setCutoff(sr, currentLowCutHz);
                lastLowCutHz = currentLowCutHz;
            }

            const float dryL = leftPtr[n];
            const float dryR = (rightPtr != nullptr) ? rightPtr[n] : dryL;
            const float monoIn = 0.5f * (dryL + dryR);

            const float envLevel = duckEnv.process(monoIn);
            const float duckNorm = std::clamp((envLevel - 0.015f) / 0.25f, 0.0f, 1.0f);
            const float duckGain = std::clamp(1.0f - currentDuck * duckNorm * 0.85f, 0.10f, 1.0f);
            minDuckGain = std::min(minDuckGain, duckGain);

            preDelay.pushSample(monoIn);
            const float delayedIn = preDelay.readDelaySamples(currentPreDelay) * currentInScale;

            std::array<float, 4> readVals {};
            for (size_t i = 0; i < 4; ++i)
            {
                const float modOffset = std::sin(lfoPhase[i]) * currentMod;
                lfoPhase[i] += lfoInc[i];
                if (lfoPhase[i] >= kTwoPi)
                    lfoPhase[i] -= kTwoPi;

                readVals[i] = fdnLines[i].readDelaySamples(baseDelaySamples[i] + modOffset);
            }

            const float h0 = 0.5f * (readVals[0] + readVals[1] + readVals[2] + readVals[3]);
            const float h1 = 0.5f * (readVals[0] - readVals[1] + readVals[2] - readVals[3]);
            const float h2 = 0.5f * (readVals[0] + readVals[1] - readVals[2] - readVals[3]);
            const float h3 = 0.5f * (readVals[0] - readVals[1] - readVals[2] + readVals[3]);

            const std::array<float, 4> mixed { h0, h1, h2, h3 };

            for (size_t i = 0; i < 4; ++i)
            {
                const float currentGain = channelGainSmoothed[i].getNextValue();
                const float cut = lowCutFilters[i].process(mixed[i]);

                float fbSignal = cut;
                if (currentShimmer > 0.0001f)
                {
                    const float pitched = shimmerShifters[i].process(cut);
                    fbSignal = cut + currentShimmer * pitched;
                }

                lpState[i] = currentAlpha * fbSignal + (1.0f - currentAlpha) * lpState[i];

                const float fb = delayedIn + lpState[i] * currentGain;
                fdnLines[i].pushSample(std::tanh(fb));
            }

            float wetL = apL2.process(apL1.process(0.5f * (readVals[0] + readVals[2]))) * wetMakeupGain * duckGain;
            float wetR = apR2.process(apR1.process(0.5f * (readVals[1] + readVals[3]))) * wetMakeupGain * duckGain;

            peakWet = std::max(peakWet, std::max(std::abs(wetL), std::abs(wetR)));

            const float mid = 0.5f * (wetL + wetR);
            const float side = 0.5f * (wetL - wetR) * currentWidth;
            wetL = mid + side;
            wetR = mid - side;

            leftPtr[n] = ((1.0f - currentMix) * dryL + currentMix * wetL) * currentOutGain;
            if (rightPtr != nullptr)
                rightPtr[n] = ((1.0f - currentMix) * dryR + currentMix * wetR) * currentOutGain;
        }

        meterDuckGain.store(minDuckGain, std::memory_order_relaxed);
        meterWetLevel.store(std::clamp(peakWet, 0.0f, 1.5f), std::memory_order_relaxed);
    }

    float getDuckGainMeter() const noexcept { return meterDuckGain.load(std::memory_order_relaxed); }
    float getWetLevelMeter() const noexcept { return meterWetLevel.load(std::memory_order_relaxed); }

private:
    double sr = 44100.0;
    float lastLowCutHz = -1.0f;

    std::atomic<float> meterDuckGain { 1.0f };
    std::atomic<float> meterWetLevel { 0.0f };

    EnvelopeFollower duckEnv;
    SmoothedFloat duckAmountSmoothed;
    SmoothedFloat preDelaySamplesSmoothed;
    SmoothedFloat lpFeedbackAlphaSmoothed;
    SmoothedFloat lowCutHzSmoothed;
    SmoothedFloat shimmerMixSmoothed;
    SmoothedFloat modAmountSamplesSmoothed;
    SmoothedFloat inputScaleSmoothed;
    SmoothedFloat stereoWidthSmoothed;
    SmoothedFloat dryWetSmoothed;
    SmoothedFloat outputGainSmoothed;

    std::array<float, 4> baseDelaySamples {};
    std::array<SmoothedFloat, 4> channelGainSmoothed;
    std::array<float, 4> lfoPhase {};
    std::array<float, 4> lfoInc {};
    std::array<float, 4> lpState {};
    std::array<OnePoleLowCut, 4> lowCutFilters;
    std::array<ShimmerOctaveUp, 4> shimmerShifters;

    ModulatedDelayLine preDelay;
    std::array<ModulatedDelayLine, 4> fdnLines;
    AllpassStage apL1, apL2, apR1, apR2;
};

juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "decay", 1 }, "Decay (s)",
        juce::NormalisableRange<float>(0.5f, 30.0f, 0.05f, 0.55f), 8.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "predelay", 1 }, "Pre-Delay (ms)",
        juce::NormalisableRange<float>(0.0f, 250.0f, 0.5f, 0.7f), 20.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "damping", 1 }, "Damping",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.35f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "lowcut", 1 }, "Low-Cut (Hz)",
        juce::NormalisableRange<float>(20.0f, 500.0f, 1.0f, 0.45f), 90.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "shimmer", 1 }, "Shimmer",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "mod", 1 }, "Modulation",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.30f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "width", 1 }, "Width",
        juce::NormalisableRange<float>(0.0f, 2.0f, 0.01f), 1.15f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "duck", 1 }, "Duck",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "mix", 1 }, "Mix",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.45f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "output", 1 }, "Output (dB)",
        juce::NormalisableRange<float>(-24.0f, 12.0f, 0.1f), 0.0f));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID { "freeze", 1 }, "Freeze", false));

    return { params.begin(), params.end() };
}

class PhotorealisticHardwareLookAndFeel : public juce::LookAndFeel_V4
{
public:
    PhotorealisticHardwareLookAndFeel()
    {
        setColour(juce::Label::textColourId, juce::Colour(0xffd7dce4));
        setColour(juce::Slider::textBoxTextColourId, juce::Colour(0xff67e8f9));
        setColour(juce::Slider::textBoxBackgroundColourId, juce::Colour(0xff0b0e12));
        setColour(juce::Slider::textBoxOutlineColourId, juce::Colour(0xff2c333f));
    }

    void drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPosProportional, float rotaryStartAngle,
                          float rotaryEndAngle, juce::Slider&) override
    {
        const auto bounds = juce::Rectangle<float>(static_cast<float>(x), static_cast<float>(y),
                                                   static_cast<float>(width), static_cast<float>(height)).reduced(4.0f);
        const float radius = std::min(bounds.getWidth(), bounds.getHeight()) * 0.44f;
        if (radius <= 6.0f)
            return;

        const auto centre = bounds.getCentre();
        const float angle = rotaryStartAngle + sliderPosProportional * (rotaryEndAngle - rotaryStartAngle);

        const float arcRadius = radius + 6.5f;
        const int numTicks = 15;
        for (int i = 0; i < numTicks; ++i)
        {
            const float norm = static_cast<float>(i) / static_cast<float>(numTicks - 1);
            const float tickAngle = rotaryStartAngle + norm * (rotaryEndAngle - rotaryStartAngle);
            const float sinA = std::sin(tickAngle);
            const float cosA = -std::cos(tickAngle);

            const bool isMajor = (i == 0 || i == numTicks / 2 || i == numTicks - 1);
            const float rIn = arcRadius - (isMajor ? 2.2f : 1.0f);
            const float rOut = arcRadius + (isMajor ? 2.2f : 1.0f);

            g.setColour(norm <= sliderPosProportional
                            ? juce::Colour(0xff38bdf8).withAlpha(0.95f)
                            : juce::Colour(0xff525a66).withAlpha(0.65f));
            g.drawLine(centre.x + sinA * rIn, centre.y + cosA * rIn,
                       centre.x + sinA * rOut, centre.y + cosA * rOut, isMajor ? 1.8f : 1.1f);
        }

        for (int s = 4; s >= 1; --s)
        {
            const float offset = static_cast<float>(s) * 1.6f;
            const float alpha = 0.14f * (5.0f - static_cast<float>(s));
            g.setColour(juce::Colours::black.withAlpha(alpha));
            g.fillEllipse(centre.x - radius + offset * 0.45f,
                          centre.y - radius + offset,
                          radius * 2.0f, radius * 2.0f);
        }

        g.setColour(juce::Colour(0xff0d0f13));
        g.fillEllipse(centre.x - radius, centre.y - radius, radius * 2.0f, radius * 2.0f);

        const int knurlCount = 36;
        for (int k = 0; k < knurlCount; ++k)
        {
            const float ka = (kTwoPi * static_cast<float>(k)) / static_cast<float>(knurlCount) + angle * 0.25f;
            const float light = 0.5f + 0.5f * std::cos(ka + 0.85f);
            g.setColour(juce::Colour::fromFloatRGBA(0.28f + 0.35f * light,
                                                    0.31f + 0.37f * light,
                                                    0.36f + 0.40f * light, 0.9f));
            const float x1 = centre.x + std::cos(ka) * (radius * 0.87f);
            const float y1 = centre.y + std::sin(ka) * (radius * 0.87f);
            const float x2 = centre.x + std::cos(ka) * (radius * 0.99f);
            const float y2 = centre.y + std::sin(ka) * (radius * 0.99f);
            g.drawLine(x1, y1, x2, y2, 1.35f);
        }

        const float capR = radius * 0.82f;
        juce::ColourGradient metalGrad(juce::Colour(0xff6b7280), centre.x - capR * 0.65f, centre.y - capR * 0.75f,
                                       juce::Colour(0xff181b20), centre.x + capR * 0.75f, centre.y + capR * 0.85f, false);
        metalGrad.addColour(0.45, juce::Colour(0xff373d47));
        g.setGradientFill(metalGrad);
        g.fillEllipse(centre.x - capR, centre.y - capR, capR * 2.0f, capR * 2.0f);

        g.setColour(juce::Colours::white.withAlpha(0.05f));
        g.drawEllipse(centre.x - capR * 0.62f, centre.y - capR * 0.62f, capR * 1.24f, capR * 1.24f, 0.8f);
        g.drawEllipse(centre.x - capR * 0.36f, centre.y - capR * 0.36f, capR * 0.72f, capR * 0.72f,
