// CPU-only tests for the engine's bookkeeping: block manager (paging +
// prefix caching), scheduler (continuous batching, chunked prefill,
// preemption) and the JSON parser.
#include <cstdio>
#include <memory>
#include <numeric>

#include "common/json.h"
#include "engine/block_manager.h"
#include "engine/scheduler.h"

using namespace minivllm;

static int g_failures = 0;
#define EXPECT(cond)                                                       \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::printf("[FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);        \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

static std::shared_ptr<Sequence> make_seq(int64_t id, int n_prompt, int base = 0) {
  auto s = std::make_shared<Sequence>();
  s->id = id;
  s->tokens.resize(n_prompt);
  std::iota(s->tokens.begin(), s->tokens.end(), base);
  s->num_prompt_tokens = n_prompt;
  return s;
}

static void test_block_manager_basic() {
  BlockManager bm(10, 4, false);
  auto s = make_seq(0, 10);
  bm.allocate_prefix(*s);
  EXPECT(s->num_computed_tokens == 0);
  EXPECT(bm.can_append(*s, 10));
  bm.append(*s, 10);
  EXPECT(s->block_table.size() == 3);  // ceil(10/4)
  EXPECT(bm.num_free_blocks() == 7);
  s->num_computed_tokens = 10;
  bm.append(*s, 2);  // 12 tokens -> still 3 blocks
  EXPECT(s->block_table.size() == 3);
  bm.append(*s, 3);  // 13 tokens -> 4 blocks
  EXPECT(s->block_table.size() == 4);
  bm.free(*s);
  EXPECT(bm.num_free_blocks() == 10);
  auto big = make_seq(1, 41);
  EXPECT(!bm.can_append(*big, 41));  // needs 11 blocks
  std::printf("[ OK ] block manager basic\n");
}

static void test_prefix_caching() {
  BlockManager bm(16, 4, true);
  auto a = make_seq(0, 10);  // tokens 0..9: blocks [0-3][4-7][8,9]
  bm.allocate_prefix(*a);
  bm.append(*a, 10);
  a->num_computed_tokens = 10;
  bm.commit_full_blocks(*a);
  EXPECT(a->num_hashed_blocks == 2);

  // Same 9-token prefix + different tail: the 2 full blocks are shared.
  auto b = make_seq(1, 12);
  b->tokens[9] = 999;
  bm.allocate_prefix(*b);
  EXPECT(b->num_computed_tokens == 8);
  EXPECT(b->block_table.size() == 2);
  EXPECT(b->block_table[0] == a->block_table[0] && b->block_table[1] == a->block_table[1]);

  // Exactly 8 tokens: the last token must be computed, so only 1 block reused.
  auto c = make_seq(2, 8);
  bm.allocate_prefix(*c);
  EXPECT(c->num_computed_tokens == 4);

  // After freeing everybody the cached blocks survive and can be revived.
  bm.free(*a);
  bm.free(*b);
  bm.free(*c);
  EXPECT(bm.num_free_blocks() == 16);
  auto d = make_seq(3, 10);
  bm.allocate_prefix(*d);
  EXPECT(d->num_computed_tokens == 8);
  bm.free(*d);

  // Different first block -> no reuse at all (hash chains include the parent).
  auto e = make_seq(4, 10, 1);
  bm.allocate_prefix(*e);
  EXPECT(e->num_computed_tokens == 0);
  std::printf("[ OK ] prefix caching\n");
}

static void test_scheduler_chunked_prefill() {
  BlockManager bm(100, 16, false);
  SchedulerConfig sc;
  sc.max_num_seqs = 8;
  sc.max_num_batched_tokens = 64;
  Scheduler s(sc, &bm);
  auto a = make_seq(0, 100);
  auto b = make_seq(1, 30);
  s.add(a);
  s.add(b);
  auto out = s.schedule();  // a gets the whole budget
  EXPECT(out.scheduled.size() == 1 && out.scheduled[0].num_new_tokens == 64);
  s.update_after_step(out);
  out = s.schedule();  // a: remaining 36, b: 28 of its 30
  EXPECT(out.scheduled.size() == 2);
  EXPECT(out.scheduled[0].num_new_tokens == 36 && out.scheduled[1].num_new_tokens == 28);
  s.update_after_step(out);
  a->tokens.push_back(7);  // a sampled its first token
  out = s.schedule();      // a decodes 1, b finishes its prompt (2)
  EXPECT(out.scheduled.size() == 2);
  EXPECT(out.scheduled[0].num_new_tokens == 1 && out.scheduled[1].num_new_tokens == 2);
  std::printf("[ OK ] scheduler chunked prefill + continuous batching\n");
}

static void test_scheduler_preemption() {
  // 6 blocks of 4 tokens = 24 token slots.
  BlockManager bm(6, 4, false);
  SchedulerConfig sc;
  sc.max_num_seqs = 8;
  sc.max_num_batched_tokens = 100;
  Scheduler s(sc, &bm);
  auto a = make_seq(0, 8), b = make_seq(1, 8), c = make_seq(2, 8);
  s.add(a);
  s.add(b);
  s.add(c);
  auto out = s.schedule();  // all three prompts fit exactly (2 blocks each)
  EXPECT(out.scheduled.size() == 3);
  EXPECT(bm.num_free_blocks() == 0);
  s.update_after_step(out);
  a->tokens.push_back(1);
  b->tokens.push_back(1);
  c->tokens.push_back(1);
  out = s.schedule();  // each needs a 3rd block: c is preempted, a takes its blocks
  EXPECT(out.num_preempted >= 1);
  EXPECT(c->status == SeqStatus::Waiting && c->num_computed_tokens == 0);
  EXPECT(s.num_waiting() == 1);
  for (auto& x : out.scheduled) EXPECT(x.seq != c.get());
  s.update_after_step(out);
  // Finish a: its blocks come back and c is readmitted (recomputing 9 tokens).
  s.finish(*a, FinishReason::Stop);
  b->tokens.push_back(2);
  out = s.schedule();
  bool c_back = false;
  for (auto& x : out.scheduled)
    if (x.seq == c.get()) { c_back = true; EXPECT(x.num_new_tokens == 9); }
  EXPECT(c_back);
  std::printf("[ OK ] scheduler preemption + recompute\n");
}

static void test_json() {
  Json j = Json::parse(R"({"a": [1, 2.5, "x\u00e9\n"], "b": {"c": true, "d": null}, "e": -3})");
  EXPECT(j["a"].size() == 3);
  EXPECT(j["a"][0].as_int() == 1);
  EXPECT(j["a"][1].as_double() == 2.5);
  EXPECT(j["a"][2].as_string() == "x\xc3\xa9\n");
  EXPECT(j["b"]["c"].as_bool());
  EXPECT(j["b"]["d"].is_null());
  EXPECT(j["e"].as_int() == -3);
  Json r = Json::parse(j.dump());
  EXPECT(r.dump() == j.dump());
  std::printf("[ OK ] json round trip\n");
}

int main() {
  test_block_manager_basic();
  test_prefix_caching();
  test_scheduler_chunked_prefill();
  test_scheduler_preemption();
  test_json();
  std::printf("\n%s (%d failure%s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures,
              g_failures == 1 ? "" : "s");
  return g_failures ? 1 : 0;
}
