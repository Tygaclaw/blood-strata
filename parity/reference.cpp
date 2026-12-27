// The original Strata code, driven over the same pseudo-random cases as parity/parity.blood.
//   reference cases SEED COUNT     one line per result, compared byte for byte
//   reference bench                nanoseconds per operation
#include "strata/core/expert_cache.hpp"
#include "strata/ling32/ling32_tier_planner.hpp"
#include "strata/plan/plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata;
using Pair = std::pair<int32_t, int32_t>;
using u64 = uint64_t;
constexpr u64 MiB = 1ull << 20, GiB = 1ull << 30;

struct Rng {
    u64 s;
    u64 next() {
        s += 0x9E3779B97F4A7C15ull;
        u64 z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    u64 below(u64 n) { return next() % n; }
};

static u64 fnv(const uint8_t* p, size_t n, u64 h = 0xcbf29ce484222325ull) {
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

static std::vector<artifact::StrataExpertEntry> directory(u64 layers, u64 experts, const u64* slab, u64 classes, u64 every) {
    std::vector<artifact::StrataExpertEntry> d(layers * experts);
    u64 off = 0, i = 0;
    for (u64 r = 0; r < experts; ++r)
        for (u64 l = 0; l < layers; ++l, ++i) {
            auto& e = d[l * experts + (experts - 1 - r)];
            e = {};
            e.aux_offsets[0] = (uint32_t) r;
            e.body_bytes = (uint32_t) slab[i % every == 0 ? 0 : 1 % classes];
            e.body_offset = off;
            off += e.body_bytes;
        }
    return d;
}

static void plan_case(Rng& r) {
    const u64 ctx = r.below(400000);
    plan::Costs c;
    c.expert_blob = 1 + r.below(8 * MiB);
    c.dense_bytes = r.below(4 * GiB);
    c.embd_bytes = r.below(GiB);
    c.mtp_bytes = r.below(GiB);
    c.workspace_bytes = r.below(GiB);
    c.state_bytes = plan::state_bytes(plan::Geometry{});
    const u64 pool = r.below(24 * GiB);
    try {
        const plan::Plan p = plan::make_plan(ctx, plan::Geometry{}, c, pool);
        std::printf("plan %" PRIu64 " %" PRIu64 "\n%s", p.vram_used, p.cache_slots, plan::to_string(p).c_str());
    } catch (const plan::DoesNotClose& e) {
        std::printf("plan %s\n", e.what());
    }
}

static void tier_case(Rng& r) {
    const u64 layers = 1 + r.below(40), experts = 1 + r.below(128), classes = 1 + r.below(2), every = 1 + r.below(60);
    const u64 slab[2] = {(1 + r.below(512)) * 16384, (1 + r.below(512)) * 16384};
    auto d = directory(layers, experts, slab, classes, every);
    if (r.below(10) == 0) {   // two statements: C++ would draw the right-hand side first
        const u64 at = r.below(d.size());
        d[at].body_offset += 1 + r.below(16384);
    }
    ling32::RankTable t;
    std::string err;
    if (!ling32::build_rank_table(d.data(), d.size(), (int) experts, t, err)) { std::printf("tier %s\n", err.c_str()); return; }
    std::printf("table %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", t.total, t.max_slab, t.min_slab, t.small_slab, t.n_big);
    ling32::TierHardware hw;
    hw.vram_bytes = r.below(64 * GiB);
    hw.ram_bytes = r.below(128 * GiB);
    hw.num_gpus = (int) r.below(3);
    ling32::TierRequestOpts o;
    o.tier = (ling32::TierRequest) r.below(4);
    if (r.below(2)) o.vram_budget = 1 + r.below(64 * GiB);
    if (r.below(2)) o.ram_budget = 1 + r.below(128 * GiB);
    o.turbo_ssd = r.below(2);
    o.prefetch = r.below(2);
    if (r.below(2)) o.prefetch_width = (int) r.below(32);
    o.io_qd = (int) r.below(100);
    if (r.below(2)) o.mtp_bytes = r.below(2 * GiB);
    if (r.below(2)) o.mtp_expert_bytes = r.below(2 * GiB);
    o.mtp_in_pool = r.below(2);
    o.pool = (int) r.below(3) - 1;
    setenv("STRATA_L32_BIGSLOTS", r.below(4) == 0 ? "0" : "1", 1);
    ling32::TierSizes z;
    z.trunk_bytes = r.below(6 * GiB);
    z.lookahead_bytes = r.below(64 * MiB);
    z.latent_bytes = r.below(512 * MiB);
    z.chunk = (int) (1 + r.below(1024));
    z.logits_rows = (int) r.below(64);
    const ling32::TierPlan p = ling32::plan_tier(hw, o, t, z);
    std::printf("tier %s\n", p.describe().c_str());
    std::printf("  %d %d %d %d %d %d %d %" PRIu64 " %d %" PRIu64 " %" PRIu64 "\n", (int) p.ok, (int) p.mode, p.prefetch_width, p.io_qd,
                p.dyn_slots, p.dyn_big, (int) p.pool_mode, p.slot_small, p.ring_slots, p.ring_bytes, p.dyn_bytes);
    std::printf("  %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                p.vram_prefix_bytes, p.ram_prefix_bytes, p.ssd_bytes, p.vram_fixed, p.vram_total_planned, p.host_fixed,
                p.ram_total_planned, p.vram_budget, p.ram_budget);
    for (const auto& n : p.notes) std::printf("  note: %s\n", n.c_str());
    if (!p.error.empty()) std::printf("  error: %s\n", p.error.c_str());
}

static void mtp_case(Rng& r) {
    const auto mode = (ling32::TierMode) r.below(3);
    const bool unified = r.below(8) == 0;
    const double link = (double) r.below(500) / 8.0;
    const int held = r.below(3) == 0 ? -1 : (int) r.below(9000);
    std::string why;
    const bool pays = ling32::mtp_auto_pays(mode, unified, link, &why, held);
    std::printf("mtp %d %s\n", (int) pays, why.c_str());
}

static void profile_case(Rng& r) {
    const u64 layers = 1 + r.below(12), experts = 1 + r.below(48), n = layers * experts;
    std::vector<uint8_t> resident(r.below(4) == 0 ? 0 : n);
    for (auto& x : resident) x = r.below(3) == 0;
    std::vector<double> heat(r.below(4) == 0 ? 0 : n);
    for (auto& x : heat) x = (double) r.below(12) / 4.0;
    std::vector<Pair> prior(r.below(n + 1));
    for (auto& p : prior) { p.first = (int32_t) r.below(layers + 1); p.second = (int32_t) r.below(experts + 1); }
    auto ranked = core::rank_learned_profile((int64_t) layers, (int64_t) experts, resident, heat, prior);
    const char* path = "parity-profile.bin";
    std::string err;
    if (!core::write_expert_profile(path, (int64_t) layers, (int64_t) experts, ranked, err)) { std::printf("profile %s\n", err.c_str()); return; }
    std::vector<uint8_t> raw(1 << 16);
    std::FILE* f = std::fopen(path, "rb");
    raw.resize(std::fread(raw.data(), 1, raw.size(), f));
    std::fclose(f);
    std::printf("profile %zu %016" PRIx64 "\n", raw.size(), fnv(raw.data(), raw.size()));
    const u64 damage = r.below(4), at = r.below(24 + 4 * n), byte = r.below(256);   // half the files are damaged
    if (damage == 0) raw[at] = (uint8_t) byte;
    if (damage == 1) raw.resize(at);
    f = std::fopen(path, "wb");
    std::fwrite(raw.data(), 1, raw.size(), f);
    std::fclose(f);
    std::vector<Pair> back;
    int64_t slots = 0;
    if (!core::read_expert_profile(path, (int64_t) layers, (int64_t) experts, back, slots, err)) { std::printf("  %s\n", err.c_str()); return; }
    u64 h = 0;
    for (auto& p : back) h = h * 1000003 + (u64) p.first * 65536 + (u64) p.second;
    std::printf("  %" PRId64 " %zu %016" PRIx64 "\n", slots, back.size(), h);
}

static void cache_case(Rng& r) {
    const u64 layers = 1 + r.below(8), experts = 1 + r.below(16), slots = 1 + r.below(40), blob = 1 + r.below(3000);
    const bool sized = r.below(2), per_layer = r.below(2);
    const u64 guard = r.below(2) * 64;
    std::vector<int64_t> sizes(slots);
    for (auto& s : sizes) s = (int64_t) (1 + r.below(blob));
    g_stub_total = 256 * 1024;
    g_stub_free = r.below(g_stub_total);
    core::ExpertCache c;
    c.set_slot_guard((int64_t) guard);
    c.set_per_layer_admission(per_layer);
    std::string err;
    const bool ok = sized ? c.open_sized(sizes, (int64_t) layers, (int64_t) experts, err)
                          : c.open((int64_t) slots, (int64_t) layers, (int64_t) experts, (int64_t) blob, err);
    if (!ok) { std::printf("cache %s\n", err.c_str()); return; }
    std::printf("cache %" PRId64 " %" PRId64 "\n", c.slots(), c.bytes());
    std::vector<uint8_t> src(blob);
    for (int i = 0; i < 60; ++i) {
        const u64 l = r.below(layers + 1), e = r.below(experts + 1), op = r.below(8);
        const int32_t had = c.slot_of((int64_t) l, (int64_t) e);
        const int32_t got = c.admit((int64_t) l, (int64_t) e);
        std::printf(" %d/%d", had, got);
        if (got < 0) continue;
        u64 n = sized ? (u64) sizes[(size_t) got] : blob;
        if (sized) n = 1 + r.below(n);
        for (u64 k = 0; k < n; ++k) src[k] = (uint8_t) r.next();
        if (!c.fill_slot_blocking(got, src.data(), err, (int64_t) n)) std::printf(" %s", err.c_str());
        if (op == 0) src[r.below(n)] ^= 1;
        if (!c.verify_slot(got, src.data(), err, (int64_t) n)) std::printf(" %s", err.c_str());
        if (op == 1) {   // the slot changes hands
            const u64 e2 = r.below(experts);
            if (c.slot_of((int64_t) l, (int64_t) e2) < 0) {
                c.replace((int64_t) l, (int32_t) e, (int32_t) e2);
                std::printf(" >%d,%d", c.slot_of((int64_t) l, (int64_t) e), c.slot_of((int64_t) l, (int64_t) e2));
            }
        }
    }
    std::printf("\n  %" PRId64 " %" PRId64 " %" PRId64, c.resident(), c.fills(), c.slots_within((int64_t) r.below((u64) c.bytes() + 1000)));
    u64 h = 0xcbf29ce484222325ull;
    for (int32_t s = 0; s < c.slots(); ++s) h = fnv(c.device_slot(s), c.slot_capacity(s), h);
    std::printf(" %016" PRIx64 "\n", h);
}

template <class F> static void bench(const char* name, u64 ops, F f) {
    double best = 1e300;
    for (int round = 0; round < 9; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        const u64 sink = f();
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        asm volatile("" : : "r"(sink) : "memory");
        best = std::min(best, ns / (double) ops);
    }
    std::printf("%s\t%.3f\n", name, best);
}

static void benches() {
    unsetenv("STRATA_L32_BIGSLOTS");
    Rng r{42};
    std::vector<u64> ctx(4096);
    for (auto& x : ctx) x = r.below(200000);
    plan::Costs c;
    c.state_bytes = plan::state_bytes(plan::Geometry{});
    bench("memory plan", 4096 * 100, [&] {
        u64 s = 0;
        for (int k = 0; k < 100; ++k) for (u64 x : ctx) s += plan::make_plan(x, plan::Geometry{}, c, 12000000000ull).cache_slots;
        return s;
    });
    const u64 slab[2] = {6045696, 3096576};
    auto d = directory(40, 512, slab, 2, 100);
    ling32::RankTable t;
    std::string err;
    bench("rank table (20,480 experts)", 200, [&] {
        u64 s = 0;
        for (int k = 0; k < 200; ++k) { ling32::build_rank_table(d.data(), d.size(), 512, t, err); s += t.total; }
        return s;
    });
    ling32::TierSizes z;
    z.trunk_bytes = 3900 * MiB;
    bench("three-tier plan", 4096 * 20, [&] {
        u64 s = 0;
        for (int k = 0; k < 20; ++k) for (u64 x : ctx) {
            ling32::TierHardware hw;
            hw.vram_bytes = 8 * GiB + x * 262144;
            hw.ram_bytes = 128 * GiB - x * 524288;
            ling32::TierRequestOpts o;
            o.pool = 0;
            s += ling32::plan_tier(hw, o, t, z).vram_total_planned;
        }
        return s;
    });
    const int64_t L = 48, E = 512;
    std::vector<uint8_t> resident(L * E);
    std::vector<double> heat(L * E);
    for (auto& x : resident) x = r.below(6) == 0;
    for (auto& x : heat) x = (double) r.below(5000);
    const std::vector<Pair> none;
    bench("rank learned profile (24,576 experts)", 10, [&] {
        u64 s = 0;
        for (int k = 0; k < 10; ++k) s += (u64) core::rank_learned_profile(L, E, resident, heat, none)[100].second;
        return s;
    });
    g_stub_free = g_stub_total = 64 * GiB;
    core::ExpertCache cache;
    cache.open(4096, L, E, 64, err);
    for (int i = 0; i < 20000; ++i) cache.admit((int64_t) r.below(L), (int64_t) r.below(E));
    std::vector<uint32_t> asks(1 << 16);
    for (auto& x : asks) x = (uint32_t) r.below(L * E);
    bench("expert lookup", 65536 * 20, [&] {
        u64 s = 0;
        for (int k = 0; k < 20; ++k) for (uint32_t x : asks) s += (u64) (cache.slot_of(x / E, x % E) + 1);
        return s;
    });
    const int64_t blob = 1382400;
    std::vector<uint8_t> host((size_t) blob * 64);
    for (size_t i = 0; i < host.size(); ++i) host[i] = (uint8_t) (i * 31);
    core::ExpertCache big;
    big.open(256, L, E, blob, err);
    bench("expert copy into its slot (1.38 MB)", 256, [&] {
        for (int s = 0; s < 256; ++s) big.fill_slot_blocking(s, host.data() + (size_t) (s % 64) * blob, err, blob);
        return (u64) big.device_slot(255)[7];
    });
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "bench") { benches(); return 0; }
    if (argc != 4) return 2;
    Rng r{std::strtoull(argv[2], nullptr, 10)};
    const u64 n = std::strtoull(argv[3], nullptr, 10);
    for (u64 i = 0; i < n; ++i) { plan_case(r); tier_case(r); mtp_case(r); profile_case(r); cache_case(r); }
    return 0;
}
