#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "BinaryData.h"
using namespace juce;

struct Preset { const char* name; float in, punch, shape, out; bool split; };
static const Preset presets[] = {
 {"Vocal Warm",0,35,3,-0.5f,false},{"Vocal Bright",0,30,7,-1,true},{"Vocal Presence",0,40,6,-1,true},{"Vocal Punch",1,55,6,-1.5f,false},
 {"Rap Vocal",1.5f,60,6.5f,-2,false},{"Trap Vocal",2,65,7,-2.5f,true},{"Reggaeton Vocal",1.5f,55,5.5f,-2,true},{"R&B Vocal",0,35,4,-0.5f,true},
 {"Pop Vocal",0.5f,45,5.5f,-1,true},{"Hip Hop Vocal",1,50,5,-1.5f,false},{"Coros",-1,30,4,0,true},{"Bus Vocal",0,25,5,-0.5f,true},
 {"Kick",0,45,4,-1.5f,false},{"Snare",0,50,6,-2,false},{"Bus Bateria",0,40,5,-1.5f,true},{"808",0,40,2.5f,-2,false},
 {"Bajo",0,35,3,-1,false},{"Percusion",0,30,7,-1,false},{"Guitarra",0,30,4.5f,-0.5f,false},{"Piano",-1,20,5,0,true},
 {"Sintetizador",0,35,5.5f,-1,true},{"Pads",-1,20,3.5f,0,true},{"Master Suave",-1,15,5,0,true},{"Master Fuerte",0,35,5,-1,true},
 {"Master Club",0,45,4.5f,-1.5f,true},{"Mezcla DJ",0,25,5,-1,true},{"Podcast",1,35,4,-1,false},{"Radio",2,60,6,-3,true},
 {"Lo-Fi",3,75,2,-4,false},{"Saturacion Extrema",4,100,8,-6,false}};
static constexpr int numPresets = (int) std::size(presets);
static const char* ids[] = { "in", "punch", "shape", "out", "split", "ceil", "on" };

struct Processor : AudioProcessor {
    static AudioProcessorValueTreeState::ParameterLayout layout() {
        AudioProcessorValueTreeState::ParameterLayout l;
        auto f = [&](const char* id, const char* n, float lo, float hi, float d) {
            l.add(std::make_unique<AudioParameterFloat>(ParameterID { id, 1 }, n, NormalisableRange<float>(lo, hi, 0.1f), d)); };
        f("in", "Entrada dB", -12, 12, 0); f("punch", "Impacto %", 0, 100, 40); f("shape", "Color", 0, 10, 5); f("out", "Salida dB", -12, 6, 0);
        l.add(std::make_unique<AudioParameterBool>(ParameterID { "split", 1 }, "3 bandas", false));
        l.add(std::make_unique<AudioParameterBool>(ParameterID { "ceil", 1 }, "Techo 0 dB", true));
        l.add(std::make_unique<AudioParameterBool>(ParameterID { "on", 1 }, "Activo", true));
        return l;
    }
    AudioProcessorValueTreeState state { *this, nullptr, "S", layout() };
    SmoothedValue<float> sIn, sPunch, sShape, sOut;
    dsp::LinkwitzRileyFilter<float> x1, x2, ap;
    std::atomic<float> peak[2] {}, rms[2] {};
    int program = 0;

    Processor() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo()).withOutput("Out", AudioChannelSet::stereo())) {}
    float val(const char* id) const { return state.getRawParameterValue(id)->load(); }
    void set(const char* id, float v) { auto* p = state.getParameter(id); p->setValueNotifyingHost(p->convertTo0to1(v)); }

    void prepareToPlay(double sr, int n) override {
        dsp::ProcessSpec spec { sr, (uint32) n, 2 };
        for (auto* f : { &x1, &x2, &ap }) { f->prepare(spec); f->reset(); }
        x1.setCutoffFrequency(250); x2.setCutoffFrequency(2500); ap.setCutoffFrequency(2500);
        ap.setType(dsp::LinkwitzRileyFilterType::allpass);
        for (auto* s : { &sIn, &sPunch, &sShape, &sOut }) s->reset(sr, 0.02);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        auto o = b.getMainOutputChannelSet();
        return o == b.getMainInputChannelSet() && (o == AudioChannelSet::mono() || o == AudioChannelSet::stereo());
    }
    // Curva propia: mezcla entre saturacion suave (tanh) y una cubica mas brillante
    static float curve(float x, float amount, float shape) {
        float c = jlimit(-1.0f, 1.0f, x);
        float soft = std::tanh(2.0f * x) / std::tanh(2.0f);
        float hard = 1.5f * c - 0.5f * c * c * c;
        float wet = soft + shape * (hard - soft);
        return x + amount * (wet - x);
    }
    void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override {
        ScopedNoDenormals nd;
        bool on = val("on") > 0.5f, split = val("split") > 0.5f, ceil = val("ceil") > 0.5f;
        sIn.setTargetValue(Decibels::decibelsToGain(val("in"))); sOut.setTargetValue(Decibels::decibelsToGain(val("out")));
        sPunch.setTargetValue(val("punch") / 100.0f); sShape.setTargetValue(val("shape") / 10.0f);
        int chans = jmin(2, buf.getNumChannels()), n = buf.getNumSamples();
        float pk[2] {}, sq[2] {};
        for (int i = 0; i < n; ++i) {
            float g = sIn.getNextValue(), a = sPunch.getNextValue(), s = sShape.getNextValue(), o = sOut.getNextValue();
            for (int ch = 0; ch < chans; ++ch) {
                float dry = buf.getSample(ch, i), x = dry * g, y;
                float low, rest, mid, high;
                x1.processSample(ch, x, low, rest); x2.processSample(ch, rest, mid, high); low = ap.processSample(ch, low);
                y = split ? curve(low, a, s) + curve(mid, a, s) + curve(high, a, s) : curve(x, a, s);
                y *= o;
                if (ceil) y = jlimit(-1.0f, 1.0f, y);
                if (! on) y = dry;
                buf.setSample(ch, i, y);
                pk[ch] = jmax(pk[ch], std::abs(y)); sq[ch] += y * y;
            }
        }
        for (int ch = 0; ch < 2; ++ch) { int c = jmin(ch, chans - 1); peak[ch] = pk[c]; rms[ch] = std::sqrt(sq[c] / (float) jmax(1, n)); }
    }
    int getNumPrograms() override { return numPresets; }
    int getCurrentProgram() override { return program; }
    void setCurrentProgram(int i) override {
        program = jlimit(0, numPresets - 1, i); auto& p = presets[program];
        set("in", p.in); set("punch", p.punch); set("shape", p.shape); set("out", p.out); set("split", p.split);
    }
    const String getProgramName(int i) override { return presets[jlimit(0, numPresets - 1, i)].name; }
    void changeProgramName(int, const String&) override {}
    const String getName() const override { return "ANDRES Impacto"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    bool hasEditor() const override { return true; }
    AudioProcessorEditor* createEditor() override;
    void getStateInformation(MemoryBlock& d) override { if (auto x = state.copyState().createXml()) copyXmlToBinary(*x, d); }
    void setStateInformation(const void* d, int n) override { if (auto x = getXmlFromBinary(d, n)) state.replaceState(ValueTree::fromXml(*x)); }
};

struct Editor : AudioProcessorEditor, Timer {
    Processor& p;
    Slider knob[4]; ToggleButton toggle[3]; ComboBox box; TextButton ab { "Comparar: A" };
    std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> sa[4];
    std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> ba[3];
    float other[7]; bool isB = false;

    Editor(Processor& pr) : AudioProcessorEditor(pr), p(pr) {
        const char* suffix[] = { " dB", " %", "", " dB" };
        for (int i = 0; i < 4; ++i) {
            addAndMakeVisible(knob[i]); knob[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            knob[i].setTextBoxStyle(Slider::TextBoxBelow, false, 80, 20);
            knob[i].setColour(Slider::rotarySliderFillColourId, Colour(0xffff2030));
            sa[i] = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(p.state, ids[i], knob[i]);
            knob[i].setTextValueSuffix(suffix[i]);
        }
        const char* names[] = { "3 bandas", "Techo 0 dB", "Activo" };
        for (int i = 0; i < 3; ++i) { addAndMakeVisible(toggle[i]); toggle[i].setButtonText(names[i]);
            ba[i] = std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(p.state, ids[4 + i], toggle[i]); }
        addAndMakeVisible(box);
        for (int i = 0; i < numPresets; ++i) box.addItem(presets[i].name, i + 1);
        box.setSelectedId(p.program + 1, dontSendNotification);
        box.onChange = [this] { p.setCurrentProgram(box.getSelectedId() - 1); };
        for (int i = 0; i < 7; ++i) other[i] = p.val(ids[i]);
        addAndMakeVisible(ab);
        ab.onClick = [this] {
            for (int i = 0; i < 7; ++i) { float now = p.val(ids[i]); p.set(ids[i], other[i]); other[i] = now; }
            isB = ! isB; ab.setButtonText(isB ? "Comparar: B" : "Comparar: A");
        };
        setSize(680, 360); startTimerHz(30);
    }
    void timerCallback() override { repaint(); }
    void paint(Graphics& g) override {
        g.fillAll(Colour(0xff08080a));
        g.setColour(Colour(0xffff2030)); g.drawRoundedRectangle(getLocalBounds().toFloat().reduced(3), 10, 2);
        g.drawImage(ImageCache::getFromMemory(BinaryData::logo_png, BinaryData::logo_pngSize), Rectangle<float>(20, 14, 160, 56), RectanglePlacement::centred);
        g.setColour(Colours::white); g.setFont(30.0f); g.drawText("IMPACTO", 200, 20, 180, 40, Justification::centredLeft);
        g.setFont(14.0f);
        const char* t[] = { "Entrada", "Impacto", "Color", "Salida" };
        for (int i = 0; i < 4; ++i) g.drawText(t[i], knob[i].getX(), 95, knob[i].getWidth(), 20, Justification::centred);
        for (int ch = 0; ch < 2; ++ch) {   // barra = RMS, linea = pico
            Rectangle<float> r(30, 280.0f + ch * 30, 620, 16);
            auto pos = [&](float v) { return jlimit(0.0f, 1.0f, (Decibels::gainToDecibels(v, -48.0f) + 48.0f) / 48.0f) * r.getWidth(); };
            g.setColour(Colour(0xff222228)); g.fillRect(r);
            g.setGradientFill(ColourGradient(Colours::limegreen, r.getX(), 0, Colours::red, r.getRight(), 0, false));
            g.fillRect(r.withWidth(pos(p.rms[ch])));
            g.setColour(Colours::white); g.fillRect(r.getX() + pos(p.peak[ch]) - 2, r.getY(), 2.0f, r.getHeight());
        }
    }
    void resized() override {
        box.setBounds(400, 26, 150, 28); ab.setBounds(560, 26, 100, 28);
        for (int i = 0; i < 4; ++i) knob[i].setBounds(30 + i * 158, 115, 145, 110);
        for (int i = 0; i < 3; ++i) toggle[i].setBounds(140 + i * 150, 238, 130, 28);
    }
};
AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
