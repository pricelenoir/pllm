// Where each token of a batch lives in the paged KV cache.
// Built on the host by Qwen3::forward() once per step and copied to the backend; every pointer is backend memory.
//
// Logical position j of a sequence is stored on page pages[page_off + j / page_size], at row j % page_size of
// that page, so its physical row in a layer's K (or V) pool is
//     pages[page_off + j / page_size] * page_size + j % page_size.
// A sequence's pages need not be contiguous or in order, which is what lets many sequences share one pool.
//
// Inside one layer's pool the KV heads are stored one after another: [kv_head][rows][head_dim]
// with rows = num_pages * page_size, so row r of head h starts at element (h * rows + r) * head_dim. Attention reads
// one head at a time, and this way that head's rows are contiguous: one stream the hardware prefetcher can follow.
// On most GPUs the bf16 pools hold the same rows in the same 16-row stretches, but reorder the values inside a stretch
// (mma_place in kernels/cuda/backend.cu).
#pragma once

namespace pllm {

struct KvLayout {
  const int* pos;       // [n] position of token t inside its own sequence
  const int* slot;      // [n] physical row where token t's K and V are written
  const int* page_off;  // [n] start of token t's sequence page table inside `pages`
  const int* pages;     // page tables of all sequences in the batch, concatenated
  int page_size;        // tokens per page (16)
  int max_len;          // max(pos) + 1 over the batch: the longest context any token attends to
  int rows;             // pool rows per KV head in one layer (num_pages * page_size)
  // Run r is tokens run[r] .. run[r + 1] - 1: at most kMaxRun neighbours in the batch that are consecutive tokens of one
  // sequence, so they read the same K and V. Only speed depends on it. Without runs (nullptr), every token stands alone.
  static constexpr int kMaxRun = 8;
  const int* run = nullptr;  // [runs + 1]
  int runs = 0;
};

// Physical row of logical position j for the sequence whose page table starts at pages + off.
inline int kv_row(const int* pages, int off, int j, int page_size) {
  return pages[off + j / page_size] * page_size + j % page_size;
}

}  // namespace pllm
