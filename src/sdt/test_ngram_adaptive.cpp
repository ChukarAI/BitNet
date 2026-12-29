// Simulation test for the adaptive n-gram gate
// (3rdparty/llama.cpp/common/ngram-adaptive.h).
//
// Acceptance inputs are measured numbers, not invented ones:
// - phone 2026-12-29: draft 5 of 16 accepted, m=4, decode 7.6 vs
//   8.0 tok/s without n-gram (4 rounds, accepted 1,1,1,2 assumed
//   spread; only the 5/16 total is measured)
// - offline chat 512-token episodes, mapk n=3 m=4, accepted per
//   draft round: fa 1.24, en 1.59, code 1.69 (the replay sequences
//   below average fa 1.24, en 1.55, code 1.667, slightly under the
//   measured en/code means, so they do not flatter the gate)
//   (workspace/projects/sdt/engine/ngram-acceptance-fa.md)
// - copy/edit ceiling: ~6 accepted per round at m=7
//
// The simulation replays draft rounds through the gate and compares
// modelled round cost (same cost model as the gate) for always-on
// drafting vs the gate. It proves the policy switches off where
// acceptance does not pay and stays on where it does; it is not a
// phone speed measurement.

#include "../../3rdparty/llama.cpp/common/ngram-adaptive.h"
#include "../../3rdparty/llama.cpp/common/ngram-policy.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int failures = 0;

static void check(bool ok, const char * name) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) {
        failures++;
    }
}

struct sim_result {
    double cost_always = 0; // decode-token units, drafting every round
    double cost_gate   = 0; // same, with the gate
    double tokens      = 0; // tokens produced (same either way per round count)
    int    draft_rounds_gate = 0;
    bool   gate_on_at_end = false;
};

// Replay `rounds` decode rounds. Each round, if drafting happens,
// drafts m tokens and accepts accepted[i % size]. A gated-off round
// produces 1 token at cost 1. Token counts differ between policies,
// so compare cost per token.
static sim_result simulate(const std::vector<int> & accepted, int m, int rounds) {
    sim_result r;
    common_ngram_adaptive gate;
    double tokens_always = 0, tokens_gate = 0;
    for (int i = 0; i < rounds; i++) {
        const int a = accepted[i % (int) accepted.size()];
        r.cost_always += 1.0 + common_ngram_adaptive::k_cost_per_draft * m;
        tokens_always += 1.0 + a;
        if (gate.allow()) {
            r.cost_gate += 1.0 + common_ngram_adaptive::k_cost_per_draft * m;
            tokens_gate += 1.0 + a;
            r.draft_rounds_gate++;
            gate.record(m, a);
        } else {
            r.cost_gate += 1.0;
            tokens_gate += 1.0;
        }
    }
    r.cost_always /= tokens_always;
    r.cost_gate   /= tokens_gate;
    r.tokens       = tokens_gate;
    r.gate_on_at_end = gate.enabled();
    return r;
}

int main() {
    // Normal chat policy: off unless code/edit or explicit opt-in.
    {
        common_ngram_mode mode = common_ngram_mode::on;
        check(common_ngram_mode_from_name("off", mode) &&
              mode == common_ngram_mode::off &&
              !common_ngram_mode_enabled(mode),
              "policy: off parses and disables n-gram");
        check(common_ngram_mode_from_name("code-edit", mode) &&
              mode == common_ngram_mode::code_edit &&
              common_ngram_mode_enabled(mode),
              "policy: code-edit parses and enables n-gram");
        check(common_ngram_mode_from_name("on", mode) &&
              mode == common_ngram_mode::on &&
              common_ngram_mode_enabled(mode),
              "policy: on parses and enables n-gram");
        check(!common_ngram_mode_from_name("chat", mode),
              "policy: unknown mode is rejected");
    }

    const int rounds = 2000;

    // Phone run: 5 accepted of 16 drafted at m=4 (1.25/round).
    {
        const auto r = simulate({1, 1, 1, 2}, 4, rounds);
        std::printf("phone  cost/token always=%.4f gate=%.4f draft_rounds=%d/%d\n",
                    r.cost_always, r.cost_gate, r.draft_rounds_gate, rounds);
        check(r.cost_always > 1.0, "phone: always-on drafting loses vs plain decode");
        check(r.cost_gate < r.cost_always, "phone: gate beats always-on");
        check(r.cost_gate < 1.01, "phone: gate cost within 1% of plain decode");
        check(!r.gate_on_at_end || r.draft_rounds_gate < rounds / 10,
              "phone: gate mostly off");
    }

    // Offline fa chat: 1.24 accepted/round at m=4.
    {
        const auto r = simulate({1, 1, 1, 1, 2, 1, 0, 2, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1}, 4, rounds);
        std::printf("fa     cost/token always=%.4f gate=%.4f draft_rounds=%d/%d\n",
                    r.cost_always, r.cost_gate, r.draft_rounds_gate, rounds);
        check(r.cost_gate < 1.01, "fa: gate cost within 1% of plain decode");
    }

    // Offline en chat: 1.59 accepted/round at m=4.
    {
        const auto r = simulate({2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 2, 1, 2, 1}, 4, rounds);
        std::printf("en     cost/token always=%.4f gate=%.4f draft_rounds=%d/%d\n",
                    r.cost_always, r.cost_gate, r.draft_rounds_gate, rounds);
        check(r.gate_on_at_end, "en: gate stays on");
        check(r.cost_gate < 0.95, "en: gate keeps the drafting win");
    }

    // Offline code: 1.69 accepted/round at m=4.
    {
        const auto r = simulate({2, 2, 1, 2, 2, 1, 2, 2, 1, 2, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2}, 4, rounds);
        std::printf("code   cost/token always=%.4f gate=%.4f draft_rounds=%d/%d\n",
                    r.cost_always, r.cost_gate, r.draft_rounds_gate, rounds);
        check(r.gate_on_at_end, "code: gate stays on");
        check(r.cost_gate < 0.92, "code: gate keeps the drafting win");
    }

    // Copy/edit ceiling: ~6 accepted/round at m=7.
    {
        const auto r = simulate({6, 7, 5, 6, 7, 6, 5, 7, 6, 6}, 7, rounds);
        std::printf("edit   cost/token always=%.4f gate=%.4f draft_rounds=%d/%d\n",
                    r.cost_always, r.cost_gate, r.draft_rounds_gate, rounds);
        check(r.gate_on_at_end, "edit: gate stays on");
        check(r.cost_gate < 0.55, "edit: gate keeps the large win");
    }

    // Zero acceptance must switch off and stay near plain decode.
    {
        const auto r = simulate({0}, 4, rounds);
        std::printf("zero   cost/token always=%.4f gate=%.4f draft_rounds=%d/%d\n",
                    r.cost_always, r.cost_gate, r.draft_rounds_gate, rounds);
        check(r.cost_gate < 1.02, "zero: gate cost within 2% of plain decode");
    }

    // Regime change: high acceptance, then low. Gate must turn off.
    {
        common_ngram_adaptive gate;
        for (int i = 0; i < 40; i++) {
            if (gate.allow()) gate.record(4, 3);
        }
        check(gate.enabled(), "regime: on during high acceptance");
        int drafted = 0;
        for (int i = 0; i < 200; i++) {
            if (gate.allow()) { drafted++; gate.record(4, 0); }
        }
        std::printf("regime draft_rounds_after_drop=%d/200\n", drafted);
        check(drafted < 20, "regime: drafting stops after acceptance drop");
    }

    // Regime change the other way: low first, then copy/edit. The
    // periodic probe must find it and switch on.
    {
        common_ngram_adaptive gate;
        for (int i = 0; i < 50; i++) {
            if (gate.allow()) gate.record(4, 1);
        }
        bool on = false;
        for (int i = 0; i < 400 && !on; i++) {
            if (gate.allow()) gate.record(7, 6);
            on = gate.state == common_ngram_adaptive::mode::on;
        }
        check(on, "regime: probe finds later high acceptance");
    }

    // Medium regime change: zero acceptance, then a clear but not
    // huge win (2 of 4). Stale probe rounds in the on-state window
    // must not switch the gate straight back off.
    {
        common_ngram_adaptive gate;
        for (int i = 0; i < 300; i++) {
            if (gate.allow()) gate.record(4, 0);
        }
        int drafted = 0;
        for (int i = 0; i < 700; i++) {
            if (gate.allow()) { drafted++; gate.record(4, 2); }
        }
        std::printf("medium draft_rounds_after_recovery=%d/700\n", drafted);
        check(drafted > 400, "medium: gate recovers and stays on at 2 of 4");
    }

    // Phase sensitivity: every rotation of the en sequence must
    // end up drafting most rounds, not just the phase above.
    {
        const std::vector<int> en = {2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 2, 1, 2, 1};
        int worst = rounds;
        for (size_t shift = 0; shift < en.size(); shift++) {
            std::vector<int> rot(en.size());
            for (size_t i = 0; i < en.size(); i++) {
                rot[i] = en[(i + shift) % en.size()];
            }
            const auto r = simulate(rot, 4, rounds);
            if (r.draft_rounds_gate < worst) {
                worst = r.draft_rounds_gate;
            }
        }
        std::printf("en rotations worst draft_rounds=%d/%d\n", worst, rounds);
        check(worst > rounds * 3 / 4, "en: all phases draft most rounds");
    }

    std::printf(failures ? "FAILURES: %d\n" : "ALL NGRAM-ADAPTIVE TESTS PASS\n", failures);
    return failures ? 1 : 0;
}
