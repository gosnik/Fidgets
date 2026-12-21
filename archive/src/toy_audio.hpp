#pragma once
#include "sokol_audio.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace fidgets {
// Quiet synthesized detents, serviced through Sokol's push queue on every
// platform. No sound asset, network request or audio-thread physics access.
class ToyAudio {
  public:
    bool enabled = true;
    void setup() {
        saudio_desc desc{};
        desc.sample_rate = 48000;
        saudio_setup(&desc);
    }
    void reset() {
        envelope_ = 0;
        last_tooth_ = 0;
    }
    void frame(bool gear_scene, float angle, bool paused) {
        int tooth = int(std::floor(angle * 12 / 6.2831853f));
        if (gear_scene && !paused && enabled && tooth != last_tooth_)
            envelope_ = .055f;
        last_tooth_ = tooth;
        if (!enabled || paused || !gear_scene)
            envelope_ = 0;
        if (!saudio_isvalid())
            return;
        std::array<float, 8192> samples{};
        int count = std::min(saudio_expect(), int(samples.size()));
        float rate = float(saudio_sample_rate());
        for (int i = 0; i < count; ++i) {
            phase_ += 6.2831853f * 1550 / rate;
            if (phase_ > 6.2831853f)
                phase_ -= 6.2831853f;
            samples[i] = std::sin(phase_) * envelope_;
            envelope_ *= std::exp(-700 / rate);
        }
        if (count > 0)
            saudio_push(samples.data(), count);
    }
    void shutdown() { saudio_shutdown(); }

  private:
    float phase_ = 0, envelope_ = 0;
    int last_tooth_ = 0;
};
} // namespace fidgets
