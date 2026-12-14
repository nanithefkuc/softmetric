#include <cstddef>
#include <cstdint>
#include <vector>

#include "Tools/Code/LDPC/Update_rule/NMS/Update_rule_NMS.hpp"
#include "Tools/Code/LDPC/Update_rule/OMS/Update_rule_OMS.hpp"
#include "Tools/Code/LDPC/Update_rule/SPA/Update_rule_SPA.hpp"

struct Aff3ctSpaState {
    aff3ct::tools::Update_rule_SPA<float> rule;
    explicit Aff3ctSpaState(unsigned max_deg)
      : rule(max_deg)
    {
        rule.begin_decoding(1);
        rule.begin_ite(0);
    }
};

extern "C" {

void softmetric_aff3ct_oms_i8(int8_t* msgs, size_t deg, int8_t offset)
{
    aff3ct::tools::Update_rule_OMS<int8_t> rule(offset);
    rule.begin_decoding(1);
    rule.begin_ite(0);
    rule.begin_chk_node_in(0, static_cast<int>(deg));
    for (size_t i = 0; i < deg; ++i) {
        rule.compute_chk_node_in(static_cast<int>(i), msgs[i]);
    }
    rule.end_chk_node_in();
    rule.begin_chk_node_out(0, static_cast<int>(deg));
    for (size_t i = 0; i < deg; ++i) {
        msgs[i] = rule.compute_chk_node_out(static_cast<int>(i), msgs[i]);
    }
    rule.end_chk_node_out();
    rule.end_ite();
    rule.end_decoding();
}

void softmetric_aff3ct_nms_f32(float* msgs, size_t deg, float alpha)
{
    aff3ct::tools::Update_rule_NMS<float> rule(alpha);
    rule.begin_decoding(1);
    rule.begin_ite(0);
    rule.begin_chk_node_in(0, static_cast<int>(deg));
    for (size_t i = 0; i < deg; ++i) {
        rule.compute_chk_node_in(static_cast<int>(i), msgs[i]);
    }
    rule.end_chk_node_in();
    rule.begin_chk_node_out(0, static_cast<int>(deg));
    for (size_t i = 0; i < deg; ++i) {
        msgs[i] = rule.compute_chk_node_out(static_cast<int>(i), msgs[i]);
    }
    rule.end_chk_node_out();
    rule.end_ite();
    rule.end_decoding();
}

Aff3ctSpaState* softmetric_aff3ct_spa_new(size_t max_deg)
{
    return new Aff3ctSpaState(static_cast<unsigned>(max_deg));
}

void softmetric_aff3ct_spa_free(Aff3ctSpaState* state)
{
    delete state;
}

void softmetric_aff3ct_spa_f32(Aff3ctSpaState* state, float* msgs, size_t deg)
{
    auto& rule = state->rule;
    rule.begin_chk_node_in(0, static_cast<int>(deg));
    for (size_t i = 0; i < deg; ++i) {
        rule.compute_chk_node_in(static_cast<int>(i), msgs[i]);
    }
    rule.end_chk_node_in();
    rule.begin_chk_node_out(0, static_cast<int>(deg));
    for (size_t i = 0; i < deg; ++i) {
        msgs[i] = rule.compute_chk_node_out(static_cast<int>(i), msgs[i]);
    }
    rule.end_chk_node_out();
}

} // extern "C"
