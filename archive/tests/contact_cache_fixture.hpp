#pragma once
#include "physics_engine/compute/contact_cache.hpp"
#include "rigid_primal_fixture.hpp"
#include <limits>
#include <map>
namespace fidgets::tests {
constexpr unsigned cache_case_count = 40;
struct CacheCase {
    physics::compute::ContactCacheConfig config;
    unsigned bodies = 0, proxies = 0, first_count = 0, count = 0, error = 0;
    std::vector<Record> contacts, owners, poses, materials, next_contacts, next_owners, next_materials;
    Record settings, next_settings;
    bool first_empty = false, next_empty = false;
};
inline CacheCase cache_case(unsigned c, unsigned op) {
    CacheCase f;
    // Distinct full proxy pairs deliberately share one hash bucket.  Keep the
    // same fixture at 2049 capacity to exercise the sorted fallback and its
    // late rollback path.
    if (c == 38 || c == 39) {
        const unsigned cap = c == 38 ? 4u : 2049u;
        f.config = {4, 52, cap};
        f.bodies = 4; f.proxies = 52; f.first_count = f.count = 4;
        f.contacts.resize(4 * cap); f.owners.resize(52);
        f.poses.resize(8); f.materials.resize(52, pack({.5f, .005f, 0, 0}));
        f.owners[1] = {0, 1, 1, 1}; f.owners[13] = {1, 1, 1, 1};
        f.owners[51] = {2, 1, 1, 1}; f.owners[2] = {3, 1, 1, 1};
        for (unsigned i = 0; i < 4; ++i) {
            f.poses[i] = pack({float(i) * .98f, 0, 0, 0});
            f.poses[4 + i] = pack({0, 0, 0, 1});
        }
        // (1,13) and (2,51) both map to bucket 2 at capacity 4.
        // Duplicate witnesses tie exactly within each distinct pair.
        const unsigned a[4] = {1, 2, 1, 2}, b[4] = {13, 51, 13, 51};
        for (unsigned i = 0; i < 4; ++i) {
            f.contacts[4*i] = {a[i], b[i], 900u + i, 0};
            f.contacts[4*i+1] = pack({.5f, 0, 0, 0});
            f.contacts[4*i+2] = pack({.48f, 0, 0, 0});
            f.contacts[4*i+3] = pack({1, 0, 0, -.02f});
        }
        f.settings = pack({.08f, .5f, 0, 0});
        f.next_contacts = f.contacts; f.next_owners = f.owners;
        f.next_materials = f.materials; f.next_settings = f.settings;
        if (op == 2) {
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned k = 0; k < 4; ++k)
                    f.next_contacts[4*i+k] = f.contacts[4*(3-i)+k];
            if (c == 39) {
                f.next_contacts[3].x = 0x7fc00000u;
                f.error = 8192;
            }
        }
        return f;
    }
    // Exercise both key-sort implementations at their exact proxy-ID boundary.
    // Interleave a high-ID pair with a low pair. Packing ID 65536 into the
    // low half would corrupt the decoded pair. Repeated points per pair and a
    // reversed second frame verify the resulting warm-start matches.
    if (c == 36 || c == 37) {
        const unsigned proxy_capacity = c == 36 ? 65536u : 65537u;
        const unsigned high = proxy_capacity - 1u;
        f.config = {2, proxy_capacity, 2049};
        f.bodies = 2;
        f.proxies = proxy_capacity;
        f.first_count = f.count = 4;
        f.contacts.resize(4 * f.config.contact_capacity);
        f.owners.resize(proxy_capacity);
        f.poses.resize(2 * f.config.body_capacity);
        f.materials.resize(proxy_capacity, pack({.5f, .005f, 0, 0}));
        f.poses[0] = pack({0, 0, 0, 0});
        f.poses[1] = pack({.98f, 0, 0, 0});
        f.poses[2] = pack({0, 0, 0, 1});
        f.poses[3] = pack({0, 0, 0, 1});
        f.owners[0] = {0, 1, 1, 1};
        f.owners[high] = {1, 1, 1, 1};
        f.owners[1] = {0, 1, 1, 1};
        f.owners[2] = {1, 1, 1, 1};
        for (unsigned i = 0; i < f.count; ++i) {
            const float y = .025f * float(i), z = .0125f * float(i);
            const bool high_pair = (i & 1u) == 0u;
            f.contacts[4 * i] = {high_pair ? 0u : 1u, high_pair ? high : 2u, 0xf0000000u + i, 0};
            f.contacts[4 * i + 1] = pack({.5f, y, z, 0});
            f.contacts[4 * i + 2] = pack({.48f, y, z, 0});
            f.contacts[4 * i + 3] = pack({1, 0, 0, -.02f});
        }
        f.settings = pack({.08f, .5f, 0, 0});
        f.next_contacts = f.contacts;
        f.next_owners = f.owners;
        f.next_materials = f.materials;
        f.next_settings = f.settings;
        if (op == 2)
            for (unsigned i = 0; i < f.count; ++i)
                for (unsigned k = 0; k < 4; ++k)
                    f.next_contacts[4 * i + k] = f.contacts[4 * (f.count - 1 - i) + k];
        return f;
    }
    unsigned pairs = c == 18 || c == 19 || c == 31 || c >= 32 ? 129 : c == 20 ? 1025 : 1;
    unsigned first = c == 0 || c == 32 || c == 35 ? 0 : (c == 2 || c == 17 || c == 21) ? 4 : pairs;
    unsigned cap = c >= 32 ? 129 : c == 3 ? 2 : c == 17 ? 9 : c == 29 ? 129 : std::max(1u, first);
    f.config = {2 * pairs, 2 * pairs, cap};
    f.bodies = c == 0 ? 0 : 2 * pairs;
    f.proxies = c == 0 ? 0 : 2 * pairs;
    f.first_count = f.count = first;
    f.contacts.resize(4 * cap);
    f.owners.resize(2 * pairs);
    f.poses.resize(4 * pairs);
    f.materials.resize(2 * pairs, pack({.5f, .005f, 0, 0}));
    for (unsigned i = 0; i < 2 * pairs; ++i) {
        f.owners[i] = {i, 1, 1, c == 1 || c == 31 ? 0u : 1u};
        f.poses[i] = pack({float(i / 2) * 3 + (i % 2 ? .98f : 0), 0, 0, 0});
        f.poses[2 * pairs + i] = pack({0, 0, 0, 1});
    }
    auto contact = [&](unsigned i, unsigned pair) {
        unsigned a = 2 * pair, b = a + 1;
        float y = pairs == 1 ? .05f * float(i % 3) : 0, z = pairs == 1 ? .05f * float(i / 3) : 0;
        f.contacts[4 * i] = {a, b, 77 + i, 0};
        f.contacts[4 * i + 1] = pack({unpack(f.poses[a])[0] + .5f, y, z, 0});
        f.contacts[4 * i + 2] = pack({unpack(f.poses[b])[0] - .5f, y, z, 0});
        f.contacts[4 * i + 3] = pack({1, 0, 0, -.02f});
    };
    for (unsigned i = 0; i < cap; ++i)
        contact(i, pairs == 1 ? 0 : std::min(i, pairs - 1));
    if (c == 29)
        for (unsigned i = 4; i < f.contacts.size(); ++i)
            f.contacts[i] = {0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u};
    f.settings = pack({.08f, .5f, 0, 0});
    f.next_contacts = f.contacts;
    f.next_owners = f.owners;
    f.next_materials = f.materials;
    f.next_settings = f.settings;
    if (op == 2) {
        if (c == 2 || c == 19 || c == 20)
            for (unsigned i = 0; i < first; ++i)
                for (unsigned k = 0; k < 4; ++k)
                    f.next_contacts[4 * i + k] = f.contacts[4 * (first - 1 - i) + k];
        if (c == 2)
            for (unsigned i = 0; i < first; ++i) {
                f.next_contacts[4 * i].z = 900 + i;
                for (unsigned k = 1; k <= 2; ++k) {
                    auto v = unpack(f.next_contacts[4 * i + k]);
                    v[1] += .001f;
                    f.next_contacts[4 * i + k] = pack(v);
                }
            }
        if (c == 3) {
            f.count = 2;
            for (unsigned i = 0; i < 2; ++i)
                for (unsigned k = 1; k <= 2; ++k) {
                    auto v = unpack(f.next_contacts[4 * i + k]);
                    v[1] = (i == 0 ? -.002f : .002f);
                    f.next_contacts[4 * i + k] = pack(v);
                }
        }
        if (c == 4)
            ++f.next_owners[1].z;
        if (c == 5)
            ++f.next_owners[1].y;
        if (c == 6)
            f.count = 0;
        if (c == 7)
            f.next_contacts[3] = pack({std::cos(.2f), std::sin(.2f), 0, -.02f});
        if (c == 8)
            f.next_contacts[3] = pack({-1, 0, 0, .02f});
        if (c == 9)
            for (unsigned k = 1; k <= 2; ++k) {
                auto v = unpack(f.next_contacts[k]);
                v[1] += .2f;
                f.next_contacts[k] = pack(v);
            }
        if (c == 11)
            f.next_materials[1] = pack({1, .005f, 0, 0});
        if (c == 12)
            f.error = 1048576;
        if (c == 13) {
            f.count = cap + 1;
            f.error = 1;
        }
        if (c == 14) {
            f.next_owners[1].x = f.bodies;
            f.error = 4;
        }
        if (c == 15 || c == 18) {
            f.next_contacts[4 * (first - 1) + 3].x = 0x7fc00000u;
            f.error = 8192;
        }
        if (c == 16) {
            f.next_owners[1].w = 2;
            f.error = 1024;
        }
        if (c == 17) {
            f.count = 9;
            f.error = 2048;
        }
        if (c == 21) {
            f.count = 2;
            for (unsigned i = 0; i < 2; ++i)
                for (unsigned k = 0; k < 4; ++k)
                    f.next_contacts[4 * i + k] = f.contacts[4 * (2 * i + 1) + k];
        }
        if (c == 22)
            f.error = 32768;
        if (c == 23) {
            f.next_settings.y = pack({-.5f, 0, 0, 0}).x;
            f.error = 8192;
        }
        if (c == 25) {
            f.next_owners[0].x = 1;
            f.next_owners[1].x = 0;
        }
        if (c == 26) {
            f.next_owners[1].x = 0;
            f.error = 4;
        }
        if (c == 27) {
            f.next_settings.x = 0x7fc00000u;
            f.error = 8192;
        }
        if (c == 28) {
            f.next_contacts[0].y = f.proxies;
            f.error = 4;
        }
        if (c == 30) {
            f.next_contacts[3] = pack({0, 1, 0, 0});
            f.next_settings.y = 0;
        }
    }
    if(c>=32){
        f.first_empty=c==32||c==35;
        f.next_empty=c!=35;
        if(op){
            if(c==33)f.count=0;
            if(c==34)f.error=1; // Incorrect empty assertion must reject, retaining history.
            if(c==35)f.count=129; // Normal sorting resumes after an empty interval.
            if(c==32&&op==2){f.next_settings.x=0x7fc00000u;f.error=8192;}
        }
    }
    if (c == 24 && op > 0)
        f.error = 8192;
    return f;
}
inline avbd::float3 cache_vec(const Record &r) {
    auto v = unpack(r);
    return {v[0], v[1], v[2]};
}
inline Record cache_pack(avbd::float3 v, unsigned w = 0) {
    auto r = pack({v.x, v.y, v.z, 0});
    r.w = w;
    return r;
}
inline std::vector<Record> cache_fresh(const CacheCase &f, bool next) {
    const auto &contacts = next ? f.next_contacts : f.contacts, &owners = next ? f.next_owners : f.owners,
               &materials = next ? f.next_materials : f.materials;
    auto count = next ? f.count : f.first_count;
    std::vector<Record> out(11 * f.config.contact_capacity);
    for (unsigned i = 0; i < count; ++i) {
        unsigned base = 11 * i;
        auto key = contacts[4 * i], a = owners[key.x], b = owners[key.y];
        auto qa = unpack(f.poses[f.config.body_capacity + a.x]),
             qb = unpack(f.poses[f.config.body_capacity + b.x]);
        auto ra = avbd::rotate(avbd::inverse(avbd::quat{qa[0], qa[1], qa[2], qa[3]}),
                               cache_vec(contacts[4 * i + 1]) - cache_vec(f.poses[a.x]));
        auto rb = avbd::rotate(avbd::inverse(avbd::quat{qb[0], qb[1], qb[2], qb[3]}),
                               cache_vec(contacts[4 * i + 2]) - cache_vec(f.poses[b.x]));
        auto n = avbd::normalize(-cache_vec(contacts[4 * i + 3]));
        avbd::float3 axis = std::abs(n.x) < .577350269f   ? avbd::float3{1, 0, 0}
                            : std::abs(n.y) < .577350269f ? avbd::float3{0, 1, 0}
                                                          : avbd::float3{0, 0, 1};
        out[base] = {key.x, key.y, a.z, b.z};
        out[base + 1] = {a.x, b.x, a.y, b.y};
        out[base + 2] = cache_pack(ra, a.w);
        out[base + 3] = cache_pack(rb, b.w);
        out[base + 4] = cache_pack(ra);
        out[base + 5] = cache_pack(rb);
        out[base + 6] = cache_pack(n);
        out[base + 7] = cache_pack(avbd::normalize(avbd::cross(n, axis)));
        auto ma = unpack(materials[key.x]), mb = unpack(materials[key.y]);
        out[base + 10] = pack({std::sqrt(ma[0] * mb[0]), ma[1] + mb[1], 0, 0});
    }
    return out;
}
inline void cache_seed(std::vector<Record> &out, unsigned count, unsigned c) {
    for (unsigned i = 0; i < count; ++i) {
        float v = float(i + 1);
        out[11 * i + 8] = pack({-v, .125f * v, .25f * v, 0});
        if (c == 24)
            out[11 * i + 8].x = 0x7fc00000u;
        out[11 * i + 9] = pack({10.f + i, 20.f + i, 30.f + i, 0});
        out[11 * i + 7].w = c == 10 ? 0 : 1;
        for (unsigned k = 4; k <= 5; ++k) {
            auto v = unpack(out[11 * i + k]);
            v[1] += .005f;
            out[11 * i + k] = pack(v);
        }
    }
}
struct CacheReference {
    std::vector<Record> working, history;
    std::vector<unsigned> matches;
    unsigned history_count = 0;
};
inline CacheReference cache_reference(const CacheCase &f, unsigned c, unsigned op) {
    CacheReference out;
    out.working = cache_fresh(f, false);
    out.matches.assign(f.config.contact_capacity, ~0u);
    if (!op) {
        out.history = out.working;
        out.history_count = f.first_count;
        return out;
    }
    cache_seed(out.working, f.first_count, c);
    out.history = out.working;
    out.history_count = f.first_count;
    if (f.error)
        return out;
    out.working = cache_fresh(f, true);
    std::map<std::pair<unsigned, unsigned>, std::vector<unsigned>> old_pairs, new_pairs;
    for (unsigned i = 0; i < f.first_count; ++i)
        old_pairs[{out.history[11 * i].x, out.history[11 * i].y}].push_back(i);
    for (unsigned i = 0; i < f.count; ++i)
        new_pairs[{out.working[11 * i].x, out.working[11 * i].y}].push_back(i);
    auto score = [&](unsigned i, unsigned j) {
        auto a = 11 * i, b = 11 * j;
        if (std::memcmp(&out.working[a], &out.history[b], 2 * sizeof(Record)) ||
            out.working[a + 2].w != out.history[b + 2].w || out.working[a + 3].w != out.history[b + 3].w ||
            std::memcmp(&out.working[a + 10], &out.history[b + 10], sizeof(Record)))
            return -1.f;
        if (avbd::dot(cache_vec(out.working[a + 6]), cache_vec(out.history[b + 6])) <
            unpack(f.next_settings)[1])
            return -1.f;
        auto da = cache_vec(out.working[a + 2]) - cache_vec(out.history[b + 2]),
             db = cache_vec(out.working[a + 3]) - cache_vec(out.history[b + 3]);
        float a2 = avbd::dot(da, da), b2 = avbd::dot(db, db), limit = unpack(f.next_settings)[0];
        return std::max(a2, b2) <= limit * limit ? a2 + b2 : -1.f;
    };
    for (const auto &[pair, current] : new_pairs)
        for (auto i : current) {
            unsigned chosen = ~0u;
            float best = 0;
            for (auto j : old_pairs[pair]) {
                float d = score(i, j);
                if (d >= 0 && (chosen == ~0u || d < best || (d == best && j < chosen))) {
                    chosen = j;
                    best = d;
                }
            }
            if (chosen != ~0u)
                for (auto other : current) {
                    float d = score(other, chosen);
                    if (d >= 0 && (d < best || (d == best && other < i))) {
                        chosen = ~0u;
                        break;
                    }
                }
            out.matches[i] = chosen;
        }
    for (unsigned i = 0; i < f.count; ++i) {
        auto j = out.matches[i];
        if (j == ~0u)
            continue;
        unsigned a = 11 * i, b = 11 * j;
        auto n = cache_vec(out.working[a + 6]), on = cache_vec(out.history[b + 6]),
             ot = cache_vec(out.history[b + 7]), v = avbd::cross(on, n);
        auto t = ot + avbd::cross(v, ot) + avbd::cross(v, avbd::cross(v, ot)) / (1 + avbd::dot(on, n));
        t = avbd::normalize(t - n * avbd::dot(n, t));
        out.working[a + 7] = cache_pack(t, out.history[b + 7].w);
        out.working[a + 8] = out.history[b + 8];
        out.working[a + 9] = out.history[b + 9];
        if (out.history[b + 7].w && out.working[a + 2].w == 1 && out.working[a + 3].w == 1) {
            out.working[a + 4] = out.history[b + 4];
            out.working[a + 5] = out.history[b + 5];
        }
    }
    for (unsigned i = 0; i < f.count * 11; ++i)
        out.history[i] = out.working[i];
    out.history_count = f.count;
    return out;
}
} // namespace fidgets::tests
