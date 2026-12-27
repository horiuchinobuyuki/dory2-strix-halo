#include "d2s/model_hip.hpp"
#include "d2s/tokenizer.hpp"
#include "d2s/json.hpp"
#include <algorithm>
#include <iterator>
#include <iostream>
#include <stdexcept>

using namespace d2s;
using Ids = std::vector<int32_t>;

struct Case { std::string a,b,c,question,answer; };
static const Case cases[] = {
    {"Only the Elm ticket has code PINE-7834.", "", "", "Give the Elm ticket code only.", "PINE-7834"},
    {"", "案件「青葉」の管理番号は M-4297。", "", "青葉の管理番号だけを答えてください。","M-4297"},
    {"","","The return parcel uses route OAK-9175.","Give the route of the return parcel, code only.","OAK-9175"},
    {"Request 419 is assigned to employee Kato.","Kato's desk is in room Sequoia.","Room Sequoia has extension 8346.","Which extension should I call for request 419? Digits only.","8346"},
    {"店舗「空」の担当は木村。","木村が使う倉庫は西館。","西館の入館番号は4817。","店舗「空」の担当が使う倉庫の入館番号を数字だけで答えてください。","4817"},
    {"Delta's original limit was 760.","Delta's new limit is 845. This replaces 760.","A draft increase to 931 was rejected.","Give the current Delta limit in digits only.","845"},
    {"京都支店の定員は29名。","大阪支店の定員は43名。","京都支店だけ定員を6名増やすことが決まった。","変更後の京都と大阪の定員の合計を数字だけで答えてください。","78"},
    {"Parcel A weighs 17 kg.","Parcel B weighs 26 kg.","Parcel C weighs 53 kg.","Total mass of parcels A and B in kg? Digits only.","43"},
    {"Release requires both finance approval and a signed test report.","Finance approved release.","The test report remains unsigned.","Is release authorized? Answer only YES or NO.","NO"},
    {"合格には全項目80点以上が必要。","夏目の理科は81点、英語は95点。","夏目の数学は80点。科目はこの3つだけ。","夏目は合格ですか。合格か不合格のどちらか一語で答えてください。","合格"},
    {"const int start = 3;","int step(int x) { return x * 2 + 1; }","int end = step(step(start));","Using the three C++ fragments, give the value of end. Digits only.","15"},
    {"Ticket A is filed on May 8.","Ticket B was filed on May 5.","Ticket C was filed on May 7. All dates are in the same year.","Order the tickets earliest to latest. Output the three uppercase letters with no spaces or punctuation.","BCA"}
};
static Ids prompt(Tokenizer& tok, const Case& c, int n) {
    ChatTemplateOptions opts;
    opts.enable_thinking = false;
    const std::string marker = "XXINSERTXX";
    auto raw = Tokenizer::apply_chat_template({{"user", "Archive notes follow.\n"+marker+"\n"+c.question, "", {}}}, opts);
    auto i = raw.find(marker);
    if (i == std::string::npos) throw std::runtime_error("template marker lost");
    auto ids = tok.encode(raw.substr(0,i), false);
    auto end = tok.encode(raw.substr(i+marker.size()), false);
    auto fill = tok.encode("Routine inventory record. The box was checked and returned to its shelf. No changes were recorded.\n",false);
    auto pad = [&](int target){
        while (static_cast<int>(ids.size()) < target) {
            auto k = std::min(fill.size(),target-ids.size());
            ids.insert(ids.end(),fill.begin(),fill.begin()+k);
        }
    };
    auto add = [&](const std::string& s){
        auto v = tok.encode("\n"+s+"\n",false);
        ids.insert(ids.end(),v.begin(),v.end());
    };
    pad(n/10); add(c.a); pad(n/2); add(c.b); pad(n*8/10); add(c.c);
    pad(n-static_cast<int>(end.size())); ids.insert(ids.end(),end.begin(),end.end());
    if (static_cast<int>(ids.size()) != n) throw std::runtime_error("prompt length mismatch");
    return ids;
}

// Use identical token IDs for both precisions. Report wrong answers as data.
int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("Usage: d2s-short-answers MODEL_DIR");
    constexpr int n = 4096;
    constexpr int loops = 2;
    Tokenizer tok;
    tok.load_from_dir(argv[1]);
    for (bool baseline : {true, false}) {
        Dory2HipOptions opt;
        opt.max_seqs = 1;
        opt.max_seq_len = n + 32;
        opt.max_batch_tokens = n;
        opt.weight_quant = baseline ? WeightQuantMode::BF16 : WeightQuantMode::Q5H;
        opt.kv_quant = baseline ? KvQuantMode::BF16 : KvQuantMode::Q8;
        opt.enable_int8_prefill = !baseline;
        opt.prefix_cache_mb = 0;
        Dory2ModelHip model;
        model.load(argv[1], opt);
        const auto& eos = model.config().eos_token_ids;
        const std::string mode = baseline ? "bf16" : "default";
        int correct = 0;
        for (const auto& c : cases) {
            const auto ids = prompt(tok, c, n);
            auto result = model.prefill_prompt(0, ids, loops, {});
            int32_t token = result.output.greedy_tokens.at(0);
            Ids answer;
            while (answer.size() < 24 && token != tok.eos_id() &&
                   std::find(eos.begin(), eos.end(), token) == eos.end()) {
                answer.push_back(token);
                token = model.forward_greedy({{0, n + int(answer.size()) - 1, loops, {token}}}).at(0);
            }
            auto text = tok.decode(answer, true);
            auto begin = text.find_first_not_of(" \r\n\t");
            text = begin == std::string::npos ? "" : text.substr(begin, text.find_last_not_of(" \r\n\t") - begin + 1);
            correct += text == c.answer;
            JsonValue row = JsonValue::Object{{"mode", mode}, {"question", c.question},
                {"expected", c.answer}, {"answer", text}, {"exact", text == c.answer}};
            std::cout << row.dump() << std::endl;
        }
        std::cerr << mode << " exact matches: " << correct << "/" << std::size(cases) << "\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
