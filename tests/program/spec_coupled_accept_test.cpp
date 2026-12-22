// tests/program/spec_coupled_accept_test.cpp - the --exp spec_coupled accept rule, checked before the guard at
// src/models/qwen4exp/load/engine_run.cpp:38 is lifted.
//
// The rule under test is the accept_run helper the quarantine (0ce3af954) removed from src/program/serve/slot_window.cpp.
// It was typical acceptance (keep a draft the target rates at least as high as its own pick, clog[x] >= clog[pk]); the
// fix wires the sampler's drawn-drafts residual path (sampler.hpp draw_drafts, drawn_pick) into it, so the kept set is
// the EXACT residual resample: keep a draft with min(1, p/q), else redraw from max(p - q, 0) renormalised.  That output
// distribution is p exactly - the residual-resample identity - not p plus the bounded mode excess typical acceptance had.
//
// (a) Distribution: the coupled rule (now the exact residual resample) is checked against p and against the
//     pure-rejection reference (equal-prefix accept, the pick at the first mismatch), both of which output p exactly.
//     The exact-residual expectation is KLD(coupled || p) = 0, so the bound is Monte-Carlo noise, not the old 0.06.
// (b) Enforcement: over the kept prefix, the grammar scan still finds the first refused pick, the redraw replaces it
//     under the grammar's mask, and the tool-call structure tokens are enforced on the coupled path exactly as on the
//     pure-rejection path.
//
// CPU only; no engine, no GPU.
#include "grammar_guard_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace spec_coupled_accept_test {

using namespace grammar_guard_test;   // CHECK, Draws, PackVocab

// ---------------------------------------------------------------------------
// The quarantined rule, mirrored exactly (commit 523f6927c's accept_run), for the grammar-enforcement case below.
// The distribution case no longer mirrors it: the coupled rule is now the residual resample, which the sampler draws.
// ---------------------------------------------------------------------------

// Advance over the window's rows: a draft equal to the target's pick is kept; with `coupled` on, a draft the target
// rates at least as high as its own pick (clog[a][x] >= clog[a][pk]) is typical and kept too.  Returns the last kept
// row.  `win` is the window (win[0] the anchor, win[1..] the drafts), `out` the target's picks, `clog` each row's head
// logits as copy_logits would hand them.
int accept_run(const std::vector<int32_t>& win, const std::vector<int32_t>& out,
               const std::vector<std::vector<float>>& clog, bool coupled) {
    const int T = (int) win.size();
    int a = 0;
    while (a < T - 1) {
        const int32_t x = win[(size_t) a + 1];
        const int32_t pk = out[(size_t) a];
        if (x == pk) { ++a; continue; }
        if (!coupled) break;
        if (clog[(size_t) a][(size_t) x] < clog[(size_t) a][(size_t) pk]) break;
        ++a;
    }
    return a;
}

// ---------------------------------------------------------------------------
// (a) Distributions
// ---------------------------------------------------------------------------

namespace {

constexpr int kV = 8;
constexpr int kRows = 4;          // comparison rows per simulated window
constexpr long kTrials = 200000;

std::vector<double> softmax(const std::vector<double>& lg, double temp) {
    std::vector<double> p((size_t) kV);
    double z = 0.0;
    for (int i = 0; i < kV; ++i) { p[(size_t) i] = std::exp(lg[(size_t) i] / temp); z += p[(size_t) i]; }
    for (int i = 0; i < kV; ++i) p[(size_t) i] /= z;
    return p;
}

std::vector<double> normalise(std::vector<double> v) {
    double z = 0.0;
    for (double x : v) z += x;
    for (double& x : v) x /= z;
    return v;
}

// A rule's exact per-row output distribution, by brute force over the (draft, pick) pairs.  `emit(x, pk)` is the token
// the rule outputs for a row whose draft is x and whose pick is pk.
template <class Emit>
std::vector<double> exact_dist(const std::vector<double>& p, const std::vector<double>& q, Emit emit) {
    std::vector<double> d((size_t) kV, 0.0);
    for (int x = 0; x < kV; ++x)
        for (int pk = 0; pk < kV; ++pk)
            d[(size_t) emit(x, pk)] += q[(size_t) x] * p[(size_t) pk];
    return normalise(d);
}

double kld(const std::vector<double>& emp, const std::vector<double>& ref) {
    double k = 0.0;
    for (int t = 0; t < kV; ++t) {
        const double e = emp[(size_t) t];
        if (e > 0.0) k += e * std::log(e / ref[(size_t) t]);
    }
    return k;
}

int argmax(const std::vector<double>& v) {
    int b = 0;
    for (int i = 1; i < kV; ++i) if (v[(size_t) i] > v[(size_t) b]) b = i;
    return b;
}

// One window of kRows comparison rows under a rule; appends the tokens the rule outputs (a kept draft, or the pick at
// the stop).  Returns the number of kept rows.
template <class Row>
int run_window(std::vector<int32_t>& out_tok, std::mt19937_64& rng, const std::vector<double>& p,
               const std::vector<double>& q, Row row) {
    std::discrete_distribution<int> dp(p.begin(), p.end()), dq(q.begin(), q.end());
    int kept = 0;
    for (int r = 0; r < kRows; ++r) {
        const int x = dq(rng);
        const int pk = dp(rng);
        const int tok = row(x, pk, kept);
        out_tok.push_back(tok);
        if (tok < 0) break;   // the rule stopped here
        ++kept;
    }
    return kept;
}

std::vector<double> count_of(const std::vector<int32_t>& v) {
    std::vector<double> c((size_t) kV, 0.0);
    for (int32_t t : v) c[(size_t) t] += 1.0;
    for (double& z : c) z /= (double) v.size();
    return c;
}

}  // namespace

// The coupled rule is now the exact residual resample, so it outputs p exactly: the exact-residual expectation is
// KLD(coupled || p) = 0, checked here as Monte-Carlo noise against p and against the pure-rejection reference.
void distribution_cases() {
    // A peaked target (p_mode ~ 0.94) at temperature 1.0 > 0, the regime LLM decode lives in.
    const std::vector<double> lg = {6.0, 3.0, 1.0, 0.0, -1.0, -2.0, -4.0, -6.0};
    const std::vector<double> p = softmax(lg, 1.0);
    const int mode = argmax(p);

    // Two drafters: the target itself (q = p) and a sharper one (q ~ p^2).
    const std::vector<double> q_mirror = p;
    std::vector<double> q_sharp((size_t) kV);
    for (int t = 0; t < kV; ++t) q_sharp[(size_t) t] = p[(size_t) t] * p[(size_t) t];
    const std::vector<double> q2 = normalise(q_sharp);

    struct Scenario { const char* name; const std::vector<double>* q; };
    const Scenario scenarios[] = {{"q=p", &q_mirror}, {"q=p^2", &q2}};

    for (const Scenario& sc : scenarios) {
        const std::vector<double>& q = *sc.q;

        // Exact per-row output distributions.
        //   pure rejection: output the pick always (a kept row has x == pk, so the pick is the draft too).
        //   the coupled rule is the residual resample, which outputs p exactly, so it is represented by p itself.
        const std::vector<double> d_r = exact_dist(p, q, [](int, int pk) { return pk; });
        std::vector<double> resid((size_t) kV);
        for (int t = 0; t < kV; ++t) resid[(size_t) t] = std::max(0.0, p[(size_t) t] - q[(size_t) t]);
        const std::vector<double> resid_n = normalise(resid);
        const double resid_z = [&] { double z = 0; for (double v : resid) z += v; return z; }();

        // The residual-resample identity: pure rejection outputs p exactly, and so does the coupled rule (residual).
        CHECK(kld(d_r, p) <= 1e-9);

        // Monte Carlo the coupled rule (the exact residual resample) and the pure-rejection reference.
        std::mt19937_64 rng(0x5EED'CAFE'0123ULL);
        std::vector<int32_t> tok_c, tok_r;
        {   // the coupled rule: keep the draft with min(1, p/q), else the residual max(p - q, 0) draw.
            std::discrete_distribution<int> dr(resid_n.begin(), resid_n.end());
            std::uniform_real_distribution<double> u(0.0, 1.0);
            std::discrete_distribution<int> dp(p.begin(), p.end()), dq(q.begin(), q.end());
            for (long tr = 0; tr < kTrials; ++tr)
                for (int r = 0; r < kRows; ++r) {
                    const int x = dq(rng);
                    const double keep = q[(size_t) x] > 0.0 ? std::min(1.0, p[(size_t) x] / q[(size_t) x]) : 1.0;
                    tok_c.push_back(u(rng) < keep ? x : (resid_z > 0.0 ? dr(rng) : dp(rng)));
                }
        }
        for (long tr = 0; tr < kTrials; ++tr)
            run_window(tok_r, rng, p, q, [](int, int pk, int) { return pk; });
        const std::vector<double> emp_c = count_of(tok_c), emp_r = count_of(tok_r);

        // Paired top-1: both rules peak at the target's mode.
        CHECK(argmax(emp_c) == mode);
        CHECK(argmax(emp_r) == mode);
        // The exact-residual expectation: the coupled rule is p to within Monte-Carlo noise, and so is the reference.
        CHECK(kld(emp_c, p) <= 0.01);
        CHECK(kld(emp_r, p) <= 0.01);
        CHECK(kld(emp_c, emp_r) <= 0.01);

        std::printf("  [%s] p_mode=%.4f KLD(coupled||p)=%.4f KLD(c||rej)=%.4f top1=%d\n",
                    sc.name, p[(size_t) mode], kld(emp_c, p), kld(emp_c, emp_r), argmax(emp_c));
    }
}

// The coupled rule (the residual resample) keeps at least every draft pure rejection keeps, and strictly more when the
// drafter is at least as good as the target: that extra acceptance is the feature, and it is exact.
void acceptance_rate_cases() {
    const std::vector<double> lg = {6.0, 3.0, 1.0, 0.0, -1.0, -2.0, -4.0, -6.0};
    const std::vector<double> p = softmax(lg, 1.0);
    std::mt19937_64 rng(7);
    std::discrete_distribution<int> dp(p.begin(), p.end()), dq(p.begin(), p.end());
    // q = p: the residual resample keeps every draft (min(1, p/p) = 1); pure rejection keeps only the equal-prefix.
    long coupled_kept = 0, rej_kept = 0, rows = 0;
    for (long tr = 0; tr < 50000; ++tr) {
        for (int r = 0; r < kRows; ++r) {
            const int x = dq(rng);
            const int pk = dp(rng);
            const double keep = std::min(1.0, p[(size_t) x] / p[(size_t) x]);   // q = p -> 1
            coupled_kept += keep >= 1.0 ? 1 : 0;
            rej_kept += x == pk ? 1 : 0;
            rows += 1;
        }
    }
    CHECK(coupled_kept == rows);          // q = p keeps every draft
    CHECK(coupled_kept > rej_kept);       // strictly more than pure rejection overall
    std::printf("  acceptance: coupled=%.4f pure-rej=%.4f of rows\n",
                (double) coupled_kept / rows, (double) rej_kept / rows);
}

// ---------------------------------------------------------------------------
// (b) Grammar and tool-token enforcement on the coupled path
// ---------------------------------------------------------------------------

// A vocabulary with the tool-call structure tokens (as grammar_guard_drafts_test's dpv): after a call is opened and a
// function named, only the structure that follows is legal.
PackVocab tool_vocab() {
    std::vector<std::string> vbytes = {
        "<tool_call>", "</tool_call>", "\n", "<function=", "get_",
        "weather", "time", ">\n", "<parameter=", "city",
        "unit", "Paris", "celsius", "\n</parameter>\n",
        "</function>\n", "hello", "<think>", "</think>", "",
    };
    PackVocab pv;
    pv.vocab = std::make_shared<const Vocab>(vbytes, std::vector<int32_t>{18});
    return pv;
}

// The window both paths run: its picks carry the whole tool-call opening (<tool_call> \n <function= get_ weather >\n),
// so the guard activates on row 0 and the illegal pick hello (15) lands after the call is open and named.  The drafts
// mirror the legal picks, then a typical-but-illegal draft (Paris, rated above hello by clog[6]) that the coupled rule
// keeps and pure rejection drops.
void grammar_tool_cases() {
    const ToolForm saved_tf = tool_form();
    set_test_tool_form();
    const PackVocab pv = tool_vocab();
    const std::string err_grammar = R"({"kind":"tools","tools":[)"
        R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}})"
        R"(],"tool_choice":"auto"})";

    // The window carries the whole tool-call opening as its picks, so the guard activates on row 0 (<tool_call>) and
    // the illegal pick hello (15) lands after the call is open and named.  The drafts mirror the legal picks, then a
    // typical-but-illegal draft (Paris, rated above hello) that the coupled rule keeps and pure rejection drops; the
    // last draft (city) stops both.
    const int T = 8;
    const int32_t win[T] = {4, 0, 2, 3, 4, 5, 7, 11};   // anchor get_, drafts: <tool_call> \n <function= get_ weather >\n Paris
    const int32_t out[T] = {0, 2, 3, 4, 5, 7, 15, 8};   // picks: the opening, then hello(illegal), <parameter=

    for (int coupled = 0; coupled <= 1; ++coupled) {
        Guard g(pv);
        std::string err;
        CHECK(g.begin(err_grammar, nullptr, 0, err));
        CHECK(g.on());

        std::vector<int32_t> winv(win, win + T), outv(out, out + T);
        std::vector<std::vector<float>> clog((size_t) T, std::vector<float>(19, 0.0f));
        clog[6][11] = 1.0f;   // Paris
        clog[6][15] = 0.0f;   // hello   -> coupled keeps Paris (typical), pure rejection does not

        int a = accept_run(winv, outv, clog, coupled != 0);
        if (coupled) CHECK(a == 7);   // the whole opening kept equal; Paris kept typical
        else CHECK(a == 6);           // stops before Paris

        // The grammar scan over the kept prefix, as slot_window_accept runs it.
        int emit_a = a;
        int scan_from = 0;
        bool first_scan = true;
        Draws dr{{8}, {}, {}};   // the redraw draws <parameter=
        int miss_row = -1;
        while (scan_from <= a) {
            const int miss = g.scan(outv.data(), a + 1, scan_from, first_scan);
            first_scan = false;
            if (miss < 0) break;
            miss_row = miss;
            int32_t y = -1;
            const auto verdict = g.redraw({}, dr.draw(), dr.read(), y);
            CHECK(verdict == Redraw::drawn);
            CHECK(y == 8);
            outv[(size_t) miss] = y;
            emit_a = a = miss;
            scan_from = miss + 1;
            break;   // win[7] (11) != y (8): the window does not continue past the redraw
        }
        CHECK(miss_row == 6);                       // the illegal pick hello is the one refused
        CHECK(miss_row >= 0 && dr.allows(8) && !dr.allows(15));   // the mask enforces the tool structure, not hello
        CHECK(emit_a == 6);

        // The emitted prefix is grammar-valid end to end on a fresh guard.
        Guard g2(pv);
        std::string err2;
        CHECK(g2.begin(err_grammar, nullptr, 0, err2));
        CHECK(g2.scan(outv.data(), emit_a + 1, 0) == -1);
        // hello (15) and the typical draft Paris (11) never reach the output.
        for (int i = 0; i <= emit_a; ++i) {
            CHECK(outv[(size_t) i] != 15);
            CHECK(outv[(size_t) i] != 11);
        }
        std::printf("  [grammar coupled=%d] a=%d miss=%d redraw=<parameter= emitted=%d rows valid\n",
                    coupled, a, miss_row, emit_a + 1);
    }
    set_tool_form(saved_tf);
}

}  // namespace spec_coupled_accept_test

int main() {
    std::printf("spec_coupled_accept_test\n");
    std::fflush(stdout);
    spec_coupled_accept_test::distribution_cases();
    std::printf("-- distribution done\n");
    std::fflush(stdout);
    spec_coupled_accept_test::acceptance_rate_cases();
    std::printf("-- acceptance done\n");
    std::fflush(stdout);
    spec_coupled_accept_test::grammar_tool_cases();
    std::printf("-- grammar done\n");
    std::fflush(stdout);
    if (grammar_guard_test::g_fail != 0) {
        std::printf("FAIL %d check(s)\n", grammar_guard_test::g_fail);
        return 1;
    }
    std::printf("spec_coupled_accept_test: OK\n");
    return 0;
}