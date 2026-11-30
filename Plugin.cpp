#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>

namespace
{
constexpr float kPi = juce::MathConstants<float>::pi;
constexpr float kTwoPi = juce::MathConstants<float>::twoPi;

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

        // 4-Punkt-, 3.-Ordnung-Hermite-Interpolation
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

// Doppel-Grain Oktav-Pitch-Shifter (+1 Oktave = Faktor 2.0) fuer weichen Shimmer im Feedback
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

        // Hann-Fenster mit phaseB = phaseA + 0.5 ergibt konstante Ueberblend-Summe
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
    }

    void setParameters(float decaySeconds, float preDelayMs, float damping, float lowCutHz,
                       float shimmerAmount, float modDepth, bool freezeActive, float width,
                       float mix, float outputDb) noexcept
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
        const float targetMix = std::clamp(mix, 0.0f, 1.0f);
        const float clampedOutputDb = std::clamp(outputDb, -24.0f, 12.0f);
        const float targetOutputGain = juce::Decibels::decibelsToGain(clampedOutputDb);

        preDelaySamplesSmoothed.setTargetValue(targetPreDelay);
        lowCutHzSmoothed.setTargetValue(clampedLowCut);
        shimmerMixSmoothed.setTargetValue(targetShimmer);
        modAmountSamplesSmoothed.setTargetValue(targetMod);
        inputScaleSmoothed.setTargetValue(freezeActive ? 0.0f : 1.0f);
        stereoWidthSmoothed.setTargetValue(targetWidth);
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

        for (int n = 0; n < numSamples; ++n)
        {
            const float currentPreDelay = preDelaySamplesSmoothed.getNextValue();
            const float currentAlpha    = lpFeedbackAlphaSmoothed.getNextValue();
            const float currentLowCutHz = lowCutHzSmoothed.getNextValue();
            const float currentShimmer  = shimmerMixSmoothed.getNextValue();
            const float currentMod      = modAmountSamplesSmoothed.getNextValue();
            const float currentInScale  = inputScaleSmoothed.getNextValue();
            const float currentWidth    = stereoWidthSmoothed.getNextValue();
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

            // 4x4 Hadamard-Mischung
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

            float wetL = apL2.process(apL1.process(0.5f * (readVals[0] + readVals[2]))) * wetMakeupGain;
            float wetR = apR2.process(apR1.process(0.5f * (readVals[1] + readVals[3]))) * wetMakeupGain;

            const float mid = 0.5f * (wetL + wetR);
            const float side = 0.5f * (wetL - wetR) * currentWidth;
            wetL = mid + side;
            wetR = mid - side;

            leftPtr[n] = ((1.0f - currentMix) * dryL + currentMix * wetL) * currentOutGain;
            if (rightPtr != nullptr)
                rightPtr[n] = ((1.0f - currentMix) * dryR + currentMix * wetR) * currentOutGain;
        }
    }

private:
    double sr = 44100.0;
    float lastLowCutHz = -1.0f;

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
        juce::ParameterID { "mix", 1 }, "Mix",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.45f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { "output", 1 }, "Output (dB)",
        juce::NormalisableRange<float>(-24.0f, 12.0f, 0.1f), 0.0f));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID { "freeze", 1 }, "Freeze", false));

    return { params.begin(), params.end() };
}
} // namespace

class LongHallReverbEditor : public juce::AudioProcessorEditor
{
public:
    LongHallReverbEditor(juce::AudioProcessor& p, juce::AudioProcessorValueTreeState& state)
        : AudioProcessorEditor(&p), apvts(state)
    {
        freezeButton.setButtonText("FREEZE");
        freezeButton.setClickingTogglesState(true);
        freezeButton.setColour(juce::TextButton::buttonOnColourId, juce::Colour(0xff2563eb));
        addAndMakeVisible(freezeButton);
        freezeAttachment = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, "freeze", freezeButton);

        setupSlider(decaySlider, decayLabel, "Decay (s)", "decay");
        setupSlider(preDelaySlider, preDelayLabel, "Pre-Delay", "predelay");
        setupSlider(dampingSlider, dampingLabel, "Damping", "damping");
        setupSlider(lowCutSlider, lowCutLabel, "Low-Cut", "lowcut");
        setupSlider(shimmerSlider, shimmerLabel, "Shimmer", "shimmer");
        setupSlider(modSlider, modLabel, "Modulation", "mod");
        setupSlider(widthSlider, widthLabel, "Width", "width");
        setupSlider(mixSlider, mixLabel, "Mix", "mix");
        setupSlider(outputSlider, outputLabel, "Output (dB)", "output");

        setResizable(true, true);
        setResizeLimits(720, 250, 1560, 520);
        setSize(940, 300);
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff14161a));

        g.setColour(juce::Colour(0xff1e2229));
        g.fillRect(0, 0, getWidth(), 44);

        g.setColour(juce::Colours::white);
        g.setFont(juce::FontOptions(18.0f, juce::Font::bold));
        g.drawText("LONG HALL REVERB  -  FDN 30s", 18, 0, getWidth() - 160, 44, juce::Justification::centredLeft);
    }

    void resized() override
    {
        auto topBar = getLocalBounds().removeFromTop(44);
        freezeButton.setBounds(topBar.removeFromRight(104).reduced(10, 8));

        auto area = getLocalBounds().reduced(16);
        area.removeFromTop(38);

        const int cols = 9;
        const int colW = area.getWidth() / cols;

        struct Entry { juce::Slider* s; juce::Label* l; };
        std::array<Entry, 9> entries {{
            { &decaySlider,    &decayLabel },
            { &preDelaySlider, &preDelayLabel },
            { &dampingSlider,  &dampingLabel },
            { &lowCutSlider,   &lowCutLabel },
            { &shimmerSlider,  &shimmerLabel },
            { &modSlider,      &modLabel },
            { &widthSlider,    &widthLabel },
            { &mixSlider,      &mixLabel },
            { &outputSlider,   &outputLabel }
        }};

        for (int i = 0; i < cols; ++i)
        {
            auto col = area.removeFromLeft(colW).reduced(4);
            entries[static_cast<size_t>(i)].l->setBounds(col.removeFromTop(24));
            entries[static_cast<size_t>(i)].s->setBounds(col);
        }
    }

private:
    void setupSlider(juce::Slider& slider, juce::Label& label, const juce::String& title, const juce::String& paramId)
    {
        slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        slider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 68, 22);
        addAndMakeVisible(slider);

        label.setText(title, juce::dontSendNotification);
        label.setJustificationType(juce::Justification::centred);
        label.setColour(juce::Label::textColourId, juce::Colour(0xffcfd6e0));
        addAndMakeVisible(label);

        attachments.push_back(std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, paramId, slider));
    }

    juce::AudioProcessorValueTreeState& apvts;
    juce::TextButton freezeButton;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> freezeAttachment;

    juce::Slider decaySlider, preDelaySlider, dampingSlider, lowCutSlider, shimmerSlider, modSlider, widthSlider, mixSlider, outputSlider;
    juce::Label decayLabel, preDelayLabel, dampingLabel, lowCutLabel, shimmerLabel, modLabel, widthLabel, mixLabel, outputLabel;
    std::vector<std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment>> attachments;
};

class LongHallReverbProcessor : public juce::AudioProcessor
{
public:
    LongHallReverbProcessor()
        : AudioProcessor(BusesProperties()
            .withInput("Input", juce::AudioChannelSet::stereo(), true)
            .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
          apvts(*this, nullptr, "Parameters", createParameterLayout())
    {
    }

    const juce::String getName() const override { return "LongHallReverb"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 30.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void prepareToPlay(double sampleRate, int samplesPerBlock) override
    {
        engine.prepare(sampleRate, samplesPerBlock);
    }

    void releaseResources() override
    {
        engine.reset();
    }

    bool isBusesLayoutSupported(const BusesLayout& layouts) const override
    {
        const auto& in = layouts.getMainInputChannelSet();
        const auto& out = layouts.getMainOutputChannelSet();
        if (out != juce::AudioChannelSet::mono() && out != juce::AudioChannelSet::stereo())
            return false;
        return in == out;
    }

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;

        const float decay    = apvts.getRawParameterValue("decay")->load();
        const float predelay = apvts.getRawParameterValue("predelay")->load();
        const float damping  = apvts.getRawParameterValue("damping")->load();
        const float lowcut   = apvts.getRawParameterValue("lowcut")->load();
        const float shimmer  = apvts.getRawParameterValue("shimmer")->load();
        const float mod      = apvts.getRawParameterValue("mod")->load();
        const float width    = apvts.getRawParameterValue("width")->load();
        const float mix      = apvts.getRawParameterValue("mix")->load();
        const float outputDb = apvts.getRawParameterValue("output")->load();
        const bool freeze    = apvts.getRawParameterValue("freeze")->load() > 0.5f;

        engine.setParameters(decay, predelay, damping, lowcut, shimmer, mod, freeze, width, mix, outputDb);
        engine.process(buffer);
    }

    juce::AudioProcessorEditor* createEditor() override
    {
        return new LongHallReverbEditor(*this, apvts);
    }

    bool hasEditor() const override { return true; }

    void getStateInformation(juce::MemoryBlock& destData) override
    {
        auto state = apvts.copyState();
        std::unique_ptr<juce::XmlElement> xml(state.createXml());
        copyXmlToBinary(*xml, destData);
    }

    void setStateInformation(const void* data, int sizeInBytes) override
    {
        std::unique_ptr<juce::XmlElement> xmlState(getXmlFromBinary(data, sizeInBytes));
        if (xmlState != nullptr && xmlState->hasTagName(apvts.state.getType()))
            apvts.replaceState(juce::ValueTree::fromXml(*xmlState));
    }

private:
    juce::AudioProcessorValueTreeState apvts;
    LongHallEngine engine;
};

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new LongHallReverbProcessor();
}
