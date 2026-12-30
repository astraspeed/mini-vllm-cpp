#include "engine/block_manager.h"

#include <algorithm>
#include <stdexcept>

namespace minivllm {

BlockManager::BlockManager(int num_blocks, int block_size, bool enable_prefix_caching)
    : block_size_(block_size), prefix_caching_(enable_prefix_caching), blocks_(num_blocks) {
  for (int i = 0; i < num_blocks; ++i) {
    blocks_[i].free_it = free_list_.insert(free_list_.end(), i);
    blocks_[i].in_free_list = true;
  }
}

uint64_t BlockManager::hash_block(uint64_t parent, const int* tokens, int n) {
  // FNV-1a over (parent hash, token ids). Good enough for an educational
  // engine; collisions are additionally guarded against by comparing tokens.
  uint64_t h = 1469598103934665603ull ^ parent;
  auto mix = [&](uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h ^= (v >> (8 * i)) & 0xff;
      h *= 1099511628211ull;
    }
  };
  mix(parent);
  for (int i = 0; i < n; ++i) mix((uint64_t)(uint32_t)tokens[i]);
  return h;
}

void BlockManager::take_from_free_list(int id) {
  Block& b = blocks_[id];
  if (b.in_free_list) {
    free_list_.erase(b.free_it);
    b.in_free_list = false;
  }
}

int BlockManager::pop_free_block() {
  if (free_list_.empty()) throw std::runtime_error("out of KV cache blocks");
  int id = free_list_.front();
  take_from_free_list(id);
  Block& b = blocks_[id];
  if (b.has_hash) {  // evict its cached contents
    auto it = cached_.find(b.hash);
    if (it != cached_.end() && it->second == id) cached_.erase(it);
    b.has_hash = false;
    b.tokens.clear();
  }
  b.ref_count = 1;
  return id;
}

void BlockManager::allocate_prefix(Sequence& seq) {
  seq.num_computed_tokens = 0;
  seq.num_hashed_blocks = 0;
  seq.num_cached_tokens = 0;
  if (!prefix_caching_) return;
  // Only blocks that end strictly before the last token can be reused: the
  // last token must always be computed so that we get logits for it.
  const int reusable = (seq.num_tokens() - 1) / block_size_;
  prefix_query_tokens_ += seq.num_tokens();
  uint64_t parent = 0;
  for (int i = 0; i < reusable; ++i) {
    const int* toks = seq.tokens.data() + i * block_size_;
    uint64_t h = hash_block(parent, toks, block_size_);
    auto it = cached_.find(h);
    if (it == cached_.end()) break;
    Block& b = blocks_[it->second];
    if (!std::equal(b.tokens.begin(), b.tokens.end(), toks)) break;  // collision
    take_from_free_list(it->second);
    b.ref_count++;
    seq.block_table.push_back(it->second);
    seq.num_hashed_blocks++;
    parent = h;
  }
  seq.num_computed_tokens = seq.num_hashed_blocks * block_size_;
  seq.num_cached_tokens = seq.num_computed_tokens;
  prefix_hit_tokens_ += seq.num_cached_tokens;
}

bool BlockManager::can_append(const Sequence& seq, int n) const {
  int need = blocks_needed(seq.num_computed_tokens + n) - (int)seq.block_table.size();
  return need <= (int)free_list_.size();
}

void BlockManager::append(Sequence& seq, int n) {
  int need = blocks_needed(seq.num_computed_tokens + n) - (int)seq.block_table.size();
  for (int i = 0; i < need; ++i) seq.block_table.push_back(pop_free_block());
}

void BlockManager::commit_full_blocks(Sequence& seq) {
  if (!prefix_caching_) return;
  const int full = seq.num_computed_tokens / block_size_;
  uint64_t parent = seq.num_hashed_blocks > 0 ? blocks_[seq.block_table[seq.num_hashed_blocks - 1]].hash : 0;
  for (int i = seq.num_hashed_blocks; i < full; ++i) {
    const int* toks = seq.tokens.data() + i * block_size_;
    uint64_t h = hash_block(parent, toks, block_size_);
    Block& b = blocks_[seq.block_table[i]];
    if (!cached_.count(h)) {
      cached_[h] = seq.block_table[i];
      b.has_hash = true;
      b.hash = h;
      b.tokens.assign(toks, toks + block_size_);
    } else if (!b.has_hash) {
      // An identical block is already cached (another sequence computed the
      // same prefix concurrently). Keep ours private but remember the hash so
      // the chain for later blocks stays consistent.
      b.hash = h;
    }
    parent = h;
    seq.num_hashed_blocks = i + 1;
  }
}

void BlockManager::free(Sequence& seq) {
  // Free in reverse so that a sequence's tail blocks are evicted before its
  // (more widely shareable) prefix blocks.
  for (auto it = seq.block_table.rbegin(); it != seq.block_table.rend(); ++it) {
    Block& b = blocks_[*it];
    if (--b.ref_count == 0) {
      if (b.has_hash) b.free_it = free_list_.insert(free_list_.end(), *it);   // keep, may be reused
      else b.free_it = free_list_.insert(free_list_.begin(), *it);           // nothing to keep
      b.in_free_list = true;
    }
  }
  seq.block_table.clear();
  seq.num_hashed_blocks = 0;
}

}  // namespace minivllm
