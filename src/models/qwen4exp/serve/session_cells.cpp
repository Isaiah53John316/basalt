#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/series.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "slot_read.hpp"
#include "split_words.hpp"
#include "../load/window_rows.hpp"
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// ---- the cells and the running state

bool Session::disk_identity_extra(std::string& out) const {
    std::vector<int64_t> first;
    for (const auto& stage : e_.stages) first.push_back(stage->lb);
    out = split_words(first);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
