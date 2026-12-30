// KV-cache block manager: the memory allocator behind PagedAttention.
//
// GPU memory for the KV cache is carved into `num_blocks` fixed-size blocks of
// `block_size` tokens. Each sequence owns a *block table* (list of physical
// block ids); token i of a sequence lives in block block_table[i / block_size]
// at offset i % block_size.
//
// Automatic prefix caching (as in vLLM): every *full* block is identified by a
// hash of (hash of previous block, the block's token ids). When a new request
// arrives, its leading full blocks are looked up by hash; matching blocks are
// shared (reference counted) instead of recomputed. When a block's reference
// count drops to zero it is not wiped: it goes to the back of the free list
// with its hash intact, so a later request with the same prefix can revive it.
// Fresh allocations take from the front of the free list (least recently
// freed), evicting the cached contents of that block if it had any.
#pragma once

#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

#include "engine/sequence.h"

namespace minivllm {

class BlockManager {
 public:
  BlockManager(int num_blocks, int block_size, bool enable_prefix_caching);

  int num_free_blocks() const { return (int)free_list_.size(); }
  int num_blocks() const { return (int)blocks_.size(); }
  int block_size() const { return block_size_; }

  // Called once when a waiting sequence is first scheduled (or rescheduled
  // after preemption): reuse cached prefix blocks and set
  // seq.num_computed_tokens to the number of tokens they cover.
  void allocate_prefix(Sequence& seq);

  // Can we make room for `n` more tokens of `seq`'s K/V?
  bool can_append(const Sequence& seq, int n) const;
  // Grow seq.block_table so that the first num_computed_tokens + n tokens fit.
  void append(Sequence& seq, int n);

  // After a step: register newly completed full blocks in the prefix cache.
  void commit_full_blocks(Sequence& seq);

  // Release all of a sequence's blocks (finished, aborted or preempted).
  void free(Sequence& seq);

  // Stats
  int64_t prefix_hits() const { return prefix_hit_tokens_; }
  int64_t prefix_queries() const { return prefix_query_tokens_; }

 private:
  struct Block {
    int ref_count = 0;
    uint64_t hash = 0;
    bool has_hash = false;
    std::vector<int> tokens;  // tokens of a hashed block, to rule out hash collisions
    std::list<int>::iterator free_it;
    bool in_free_list = false;
  };

  int blocks_needed(int num_tokens) const { return (num_tokens + block_size_ - 1) / block_size_; }
  int pop_free_block();
  void take_from_free_list(int id);
  static uint64_t hash_block(uint64_t parent, const int* tokens, int n);

  int block_size_;
  bool prefix_caching_;
  std::vector<Block> blocks_;
  std::list<int> free_list_;  // front = evict first
  std::unordered_map<uint64_t, int> cached_;  // block hash -> block id
  int64_t prefix_hit_tokens_ = 0, prefix_query_tokens_ = 0;
};

}  // namespace minivllm
