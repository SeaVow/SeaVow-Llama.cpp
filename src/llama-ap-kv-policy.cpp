#include "llama-ap-kv-policy.h"

#include "ggml.h"
#include "llama-hparams.h"
#include "../vendor/nlohmann/json.hpp"
#include <algorithm>
#include <fstream>
#include <filesystem>

// Static preset tables (three-dimensional budget: layer depth x head role x K/V asymmetry).
// bpw numbers are the mean bpw of each cell (K and V at that cell's group types).
//
// Layer segments: head(first 10%) | middle(80%) | tail(last 10%).
// Head roles per segment: golden | middle | redundant.

static constexpr int32_t T_F16  = GGML_TYPE_F16;
static constexpr int32_t T_BLL  = GGML_TYPE_HRS_BLL;
static constexpr int32_t T_KIA  = GGML_TYPE_HRS_KIA;
static constexpr int32_t T_ORI  = GGML_TYPE_HRS_ORI;
static constexpr int32_t T_VER  = GGML_TYPE_HRS_VER;
static constexpr int32_t T_RAT  = GGML_TYPE_HRS_RAT;
static constexpr int32_t T_INA  = GGML_TYPE_HRS_INA;
static constexpr int32_t T_VEM  = GGML_TYPE_HRS_VEM;
static constexpr int32_t T_FIN  = GGML_TYPE_HRS_FIN;

// helper: append a (n_heads, type_k, type_v) group
static void ap_add_group(llama_ap_layer_spec & l, int n, int32_t tk, int32_t tv) {
    llama_ap_group_spec g;
    g.n_heads = n;
    g.type_k  = tk;
    g.type_v  = tv;
    l.groups[l.n_groups++] = g;
}

llama_ap_kv_policy llama_ap_build_preset(llama_ap_preset preset, int n_layer, int n_head_kv) {
    llama_ap_kv_policy p;
    p.preset = preset;
    p.layers.resize(n_layer);

    const int head_seg = (n_layer * 10 + 99) / 100; // ~10% rounding up
    const int first_end = head_seg;                 // [0, head_seg)
    const int last_beg  = n_layer - head_seg;       // [n_layer - head_seg, n_layer)

    for (int il = 0; il < n_layer; ++il) {
        llama_ap_layer_spec & l = p.layers[il];
        const bool first = il < first_end;
        const bool last  = il >= last_beg;
        const bool mid   = !(first || last);

        // For small H (4 heads) the "role" split degenerates into practical shapes.
        if (n_head_kv <= 4) {
            const int g = n_head_kv >= 1 ? 1 : 0;   // 1 golden head
            const int r = n_head_kv - g;
            if (preset == LLAMA_AP_PRESET_ORI_PRO) {
                if (first || last) {
                    ap_add_group(l, g, T_BLL, T_KIA);
                    ap_add_group(l, r, T_KIA, T_ORI);
                } else {
                    ap_add_group(l, g, T_BLL, T_ORI);
                    ap_add_group(l, r, T_ORI, T_VER);
                }
            } else if (preset == LLAMA_AP_PRESET_RAT_PRO) {
                if (first || last) {
                    ap_add_group(l, g, T_KIA, T_ORI);
                    ap_add_group(l, r, T_ORI, T_VER);
                } else {
                    ap_add_group(l, g, T_ORI, T_VER);
                    ap_add_group(l, r, T_RAT, T_INA);
                }
            } else { // VEM_PRO
                if (first || last) {
                    ap_add_group(l, g, T_RAT, T_INA);
                    ap_add_group(l, r, T_INA, T_VEM);
                } else {
                    ap_add_group(l, g, T_INA, T_VEM);
                    ap_add_group(l, r, T_VEM, T_FIN);
                }
            }
        } else {
            // H > 4: golden(25%) + middle(50%) + redundant(rest)
            const int g = n_head_kv / 4;              // ~25%
            const int m = n_head_kv / 2;              // +50%
            const int r = n_head_kv - g - m;
            if (preset == LLAMA_AP_PRESET_ORI_PRO) {
                if (first || last) {
                    ap_add_group(l, g, T_BLL, T_KIA);
                    ap_add_group(l, m, T_KIA, T_ORI);
                    ap_add_group(l, r, T_KIA, T_ORI);
                } else {
                    ap_add_group(l, g, T_BLL, T_ORI);
                    ap_add_group(l, m, T_ORI, T_VER);
                    ap_add_group(l, r, T_VER, T_RAT);
                }
            } else if (preset == LLAMA_AP_PRESET_RAT_PRO) {
                if (first || last) {
                    ap_add_group(l, g, T_KIA, T_ORI);
                    ap_add_group(l, m, T_ORI, T_VER);
                    ap_add_group(l, r, T_ORI, T_VER);
                } else {
                    ap_add_group(l, g, T_ORI, T_VER);
                    ap_add_group(l, m, T_RAT, T_INA);
                    ap_add_group(l, r, T_INA, T_VEM);
                }
            } else { // VEM_PRO
                if (first || last) {
                    ap_add_group(l, g, T_VER, T_RAT);
                    ap_add_group(l, m, T_INA, T_VEM);
                    ap_add_group(l, r, T_INA, T_VEM);
                } else {
                    ap_add_group(l, g, T_RAT, T_INA);
                    ap_add_group(l, m, T_INA, T_FIN);
                    ap_add_group(l, r, T_VEM, T_FIN);
                }
            }
        }
        l.n_groups = l.n_groups ? l.n_groups : 1;
    }
    return p;
}

// Both ISWA caches are constructed synchronously inside this scope.
static thread_local const llama_ap_kv_policy * active = nullptr;

static llama_ap_kv_policy read_profile(const char * path, const llama_hparams & hp) {
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) throw std::runtime_error("cannot open AP profile");
    const auto doc = nlohmann::json::parse(in);
    const auto require = [](bool ok, const char * msg) {
        if (!ok) throw std::runtime_error(std::string("AP profile: ") + msg);
    };
    require(doc.at("schema") == "hrs_profile_v2", "expected hrs_profile_v2");
    const std::string arch = doc.value("architecture", "spark2_5");
    const bool mini = arch == "minicpm5_moe";
    require(mini ? hp.n_layer() == 28 && hp.n_expert == 160 && hp.n_expert_used_max() == 16 && hp.n_embd == 2048 :
                   arch == "spark2_5" && hp.n_layer() == 36 && hp.is_swa_any(), "incompatible profile architecture");
    const int heads = mini ? 2 : 4;
    const int dim = mini ? 128 : 256;
    const int full_layers = mini ? 28 : 9;
    const int bytes_per_bit = full_layers*heads*dim*2/8;
    const std::string name = doc.at("preset");
    const bool ori = name == "ap_ori_pro", rat = name == "ap_rat_pro";
    require(ori || rat || name == "ap_vem_pro", "unknown preset");
    const int low = ori ? 3 : rat ? 1 : 0;
    const int high = ori ? 5 : rat ? 4 : 2;
    const int anchor = ori ? 4 : rat ? 2 : 1;
    const int types[] = { T_VEM, T_INA, T_RAT, T_VER, T_ORI, T_KIA };
    const char * names[] = { "vem", "ina", "rat", "ver", "ori", "kia" };
    const auto tier = [&](const std::string & s) {
        for (int i = 0; i <= 5; ++i) if (s == names[i]) return i;
        throw std::runtime_error("AP profile: forbidden codec " + s);
    };
    const bool probe = doc.value("calibration", false);
    const auto & ls = doc.at("layers");
    require(ls.is_object() && ls.size() == size_t(full_layers), "wrong full-attention layer count");
    llama_ap_kv_policy p;
    p.enabled = true;
    p.profile = path;
    const std::string encoder = doc.value("encoder", "default");
    require(encoder == "default" || encoder == "cuda_ls_v1" || encoder == "cuda_cd_v2", "unknown encoder");
    p.refine_scales = encoder != "default";
    p.refine_codes = encoder == "cuda_cd_v2";
    if (doc.contains("search_steps")) {
        const auto & steps = doc.at("search_steps");
        require(p.refine_scales && steps.is_number_integer() && steps >= 4 && steps <= 16,
                "search_steps requires a CUDA encoder and an integer in [4,16]");
        p.search_steps = steps.get<int>();
    }
    p.v_rotation = doc.value("v_rotation", 64);
    require(p.v_rotation == 64 || p.v_rotation == dim, "invalid V rotation");
    if (doc.contains("attention_error")) {
        const auto & weights = doc.at("attention_error");
        require(mini && p.refine_scales && weights.is_object(), "attention_error requires a MiniCPM5 CUDA encoder");
        const auto percent = [&](const char * key) {
            const auto & value = weights.at(key);
            require(value.is_number_integer() && value >= 0 && value <= 100, "expected an integer percentage in [0,100]");
            return value.get<int>();
        };
        p.query_pct = percent("query_pct");
        p.gate_pct  = percent("gate_pct");
        if (weights.contains("v_norm_pct")) {
            p.v_norm_pct = percent("v_norm_pct");
            require(!p.v_norm_pct || !p.gate_pct, "V norm compensation requires gate_pct=0");
        }
        if (weights.contains("layer_query_pct")) {
            const auto & table = weights.at("layer_query_pct");
            require(table.is_array() && table.size() == hp.n_layer(), "expected one query weight per layer");
            for (const auto & value : table) {
                require(value.is_number_integer() && value >= 0 && value <= 100, "invalid layer query weight");
                p.layer_query_pct.push_back(value.get<int>());
            }
        }
        if (weights.contains("key_mse_slack_pct")) {
            p.key_mse_slack_pct = percent("key_mse_slack_pct");
        }
        if (weights.contains("query_peak_pct")) {
            p.query_peak_pct = percent("query_peak_pct");
            require(!p.query_peak_pct || p.query_pct > 0, "query_peak_pct requires positive query_pct");
            require(!p.query_peak_pct || p.layer_query_pct.empty(), "peak reweighting requires a uniform query weight");
        }
    }
    p.layers.resize(hp.n_layer());
    int bytes = 0;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        require(hp.is_swa(il) == (!mini && il % 4 != 3) && int(hp.n_head_kv(il)) == heads &&
                hp.n_head(il) == (mini ? 32u : 16u) && int(hp.n_embd_head_k(il)) == dim &&
                int(hp.n_embd_head_v(il)) == dim, "incompatible layer topology");
        auto & l = p.layers[il];
        if (hp.is_swa(il)) {
            ap_add_group(l, heads, types[anchor], types[anchor]);
            continue;
        }
        const auto & layer = ls.at(std::to_string(il));
        const int v = tier(layer.at("v_type"));
        require(v >= low && v <= high, "V outside pool");
        if (!probe && v == 0) require(layer.value("v_reviewed", false), "VEM needs single-point review");
        int h = 0, min_k = 5, max_k = 0;
        const auto & groups = layer.at("k_groups");
        require(groups.is_array() && groups.size() <= LLAMA_AP_MAX_GROUPS, "too many groups");
        // MiniCPM5 uses ordinary KV attention, not the Spark ISWA head-slicing path.
        require(!mini || groups.size() == 1, "MiniCPM5 requires one K group per layer");
        for (const auto & group : groups) {
            const int k = tier(group.at("type"));
            require(k >= (ori ? 4 : 1) && k <= high && (probe || k >= v), "K outside pool or K < V");
            const auto & ids = group.at("heads");
            require(ids.is_array() && !ids.empty(), "empty group");
            for (const auto & id : ids) {
                require(id.is_number_integer() && id == h && h < heads, "heads must partition the layer in order");
                ++h;
            }
            min_k = std::min(min_k, k);
            max_k = std::max(max_k, k);
            ap_add_group(l, (int) ids.size(), types[k], types[v]);
            bytes += int(ids.size())*(ggml_row_size(ggml_type(types[k]), dim) + ggml_row_size(ggml_type(types[v]), dim));
        }
        require(h == heads && (probe || max_k-min_k <= 2), "incomplete layer or K span > 2");
    }
    if (!probe) {
        p.expected_bytes = doc.at("audit").at("b_per_token_predicted").get<int>();
        const int hard_max = ori ? 13*bytes_per_bit/2 : rat ? 9*bytes_per_bit/2 : 61*bytes_per_bit/18;
        p.max_bytes = hard_max;
        if (doc.contains("budget")) {
            const auto & budget = doc.at("budget");
            const double bpw = budget.value("b_eff_max", hard_max/double(bytes_per_bit));
            require(bpw > 0 && bpw <= 16, "invalid bpw budget");
            p.max_bytes = std::min({hard_max, int(bpw*bytes_per_bit + 1e-9), budget.value("b_per_token_max",hard_max)});
        }
        require(p.expected_bytes == bytes && bytes <= p.max_bytes, "incorrect payload or over budget");
    }
    return p;
}

llama_ap_scope::llama_ap_scope(int preset, const char * path, const llama_hparams & hp) : previous(active) {
    if (path) {
        policy = read_profile(path, hp);
    } else if (preset > 0 && preset <= LLAMA_AP_PRESET_VEM_PRO) {
        int heads = 0;
        for (uint32_t il = 0; il < hp.n_layer(); ++il) heads = std::max(heads, (int) hp.n_head_kv(il));
        if (heads) {
            policy = llama_ap_build_preset((llama_ap_preset) preset, hp.n_layer(), heads);
            policy.enabled = true;
        }
    }
    active = &policy;
}

llama_ap_scope::~llama_ap_scope() { active = previous; }

const llama_ap_kv_policy & llama_ap_scope::current() {
    static const llama_ap_kv_policy off;
    return active ? *active : off;
}
