// Copyright (C) 2021-2026 Chris Richardson and Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "ordering.h"
#include "AdjacencyList.h"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <dolfinx/common/Timer.h>
#include <dolfinx/common/local_range.h>
#include <dolfinx/common/log.h>
#include <exception>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
/// @brief Breadth-first level structure of the graph from `root`.
///
/// Each level lists the unvisited neighbours of the previous level's
/// nodes in the order a serial queue discovers them. If `cm`, each
/// node's newly discovered neighbours are sorted by increasing degree
/// (Cuthill-McKee order).
///
/// @return Nodes in level order, and level offsets.
std::pair<std::vector<int>, std::vector<int>>
level_structure(const graph::AdjacencyList<int>& graph, int root, bool cm)
{
  common::Timer t("Graph: create_level_structure");

  auto cmp_degree = [&graph](int a, int b)
  { return graph.num_links(a) < graph.num_links(b); };

  // Note: int8 is often faster than bool
  std::vector<std::int8_t> labelled(graph.num_nodes(), false);
  labelled[root] = true;
  std::vector<int> nodes = {root};
  nodes.reserve(graph.num_nodes());
  std::vector<int> level_offsets{0};
  while (static_cast<int>(nodes.size()) > level_offsets.back())
  {
    const int l0 = level_offsets.back();
    const int l1 = nodes.size();
    level_offsets.push_back(l1);
    for (int p = l0; p < l1; ++p)
    {
      const std::size_t start = nodes.size();
      for (int w : graph.links(nodes[p]))
      {
        if (!labelled[w])
        {
          nodes.push_back(w);
          labelled[w] = true;
        }
      }
      if (cm)
      {
        std::ranges::sort(
            std::ranges::subrange(std::next(nodes.begin(), start), nodes.end()),
            cmp_degree);
      }
    }
  }

  return {std::move(nodes), std::move(level_offsets)};
}
//-----------------------------------------------------------------------------
/// @brief Threaded ::level_structure, with the same result.
///
/// Levels are built in turn, each split into contiguous thread ranges.
/// Each unvisited node linked from the current level is claimed by the
/// lowest thread whose range links to it, which holds its first parent
/// in level order. Each thread then collects its claimed nodes in its
/// range's order, so joining the threads' nodes in thread order gives
/// the serial order.
std::pair<std::vector<int>, std::vector<int>>
level_structure(const graph::AdjacencyList<int>& graph, int root, bool cm,
                int num_threads)
{
  // Node state: `visited`, `unclaimed`, or the claiming thread
  using state_t = std::int8_t;
  constexpr state_t visited = -1;
  constexpr state_t unclaimed = std::numeric_limits<state_t>::max();
  // The extra pass and atomic claims make the threaded version slower
  // than the serial version below three threads
  num_threads = std::min<int>(num_threads, unclaimed);
  if (num_threads < 3)
    return level_structure(graph, root, cm);

  common::Timer timer("Graph: create_level_structure");

  auto cmp_degree = [&graph](int a, int b)
  { return graph.num_links(a) < graph.num_links(b); };

  // A single byte per node keeps the state in cache, as in the serial
  // version
  std::vector<state_t> state(graph.num_nodes(), unclaimed);
  state[root] = visited;

  std::vector<int> nodes(graph.num_nodes());
  std::vector<int> level_offsets{0};
  level_offsets.reserve(graph.num_nodes() + 1);

  // Nodes of the current level, found by each thread, and their offsets
  // in the level
  std::vector<std::vector<int>> found(num_threads);
  found.front() = {root};
  std::vector<int> found_offsets(num_threads + 1, 1);
  found_offsets.front() = 0;

  int l0 = 0; // Position of the current level in `nodes`
  bool done = false;
  std::atomic<bool> failed = false;
  std::vector<std::exception_ptr> errors(num_threads);

  std::barrier sync0(num_threads,
                     [&level_offsets, &l0, &found_offsets]() noexcept
                     { level_offsets.push_back(l0 + found_offsets.back()); });
  std::barrier sync1(num_threads,
                     [&l0, &found, &found_offsets, &done, &failed]() noexcept
                     {
                       l0 += found_offsets.back();
                       for (std::size_t t = 0; t < found.size(); ++t)
                         found_offsets[t + 1]
                             = found_offsets[t] + found[t].size();
                       done = found_offsets.back() == 0 or failed;
                     });

  auto work = [&graph, &cmp_degree, &state, &nodes, &found, &found_offsets, &l0,
               &done, &failed, &errors, &sync0, &sync1, cm, num_threads](int t)
  {
    const state_t tid = t;

    // Neighbours this thread claimed, per node of its range, and the
    // nodes it collects. Built in thread-local buffers, as neighbouring
    // elements of `found` share cache lines.
    std::vector<int> candidates, candidate_offsets, next;
    while (!done)
    {
      auto [q0, q1] = common::local_range(t, found_offsets.back(), num_threads);

      // Store this thread's range of the current level, and claim its
      // unvisited neighbours unless a lower thread has
      try
      {
        candidates.clear();
        candidate_offsets.assign(1, 0);
        auto it = std::ranges::upper_bound(found_offsets, q0);
        std::size_t b = std::ranges::distance(found_offsets.begin(), it) - 1;
        for (std::int64_t q = q0; q < q1; ++q)
        {
          while (q >= found_offsets[b + 1])
            ++b;
          const int i = found[b][q - found_offsets[b]];
          nodes[l0 + q] = i;
          for (int w : graph.links(i))
          {
            std::atomic_ref<state_t> s(state[w]);
            state_t s_w = s.load(std::memory_order_relaxed);
            while (tid < s_w
                   and !s.compare_exchange_weak(s_w, tid,
                                                std::memory_order_relaxed))
            {
            }
            if (tid <= s_w)
              candidates.push_back(w);
          }
          candidate_offsets.push_back(candidates.size());
        }
      }
      catch (...)
      {
        errors[t] = std::current_exception();
        failed = true;
      }
      sync0.arrive_and_wait();

      // Collect this thread's claimed nodes, each at its first parent
      if (!failed)
      {
        try
        {
          next.clear();
          for (std::size_t j = 0; j + 1 < candidate_offsets.size(); ++j)
          {
            const std::size_t start = next.size();
            for (int w :
                 std::span(candidates.data() + candidate_offsets[j],
                           candidates.data() + candidate_offsets[j + 1]))
            {
              // Only the claiming thread writes state[w]
              std::atomic_ref<state_t> s(state[w]);
              if (s.load(std::memory_order_relaxed) == tid)
              {
                next.push_back(w);
                s.store(visited, std::memory_order_relaxed);
              }
            }
            if (cm)
            {
              std::ranges::sort(std::ranges::subrange(
                                    std::next(next.begin(), start), next.end()),
                                cmp_degree);
            }
          }
          std::swap(found[t], next);
        }
        catch (...)
        {
          errors[t] = std::current_exception();
          failed = true;
        }
      }
      sync1.arrive_and_wait();
    }
  };

  {
    std::vector<std::jthread> threads;
    threads.reserve(num_threads - 1);
    for (int t = 1; t < num_threads; ++t)
    {
      try
      {
        threads.emplace_back(work, t);
      }
      catch (...)
      {
        // Stop the threads already started, and drop those not started
        errors[t] = std::current_exception();
        failed = true;
        for (int k = t; k < num_threads; ++k)
        {
          (void)sync0.arrive_and_drop();
          (void)sync1.arrive_and_drop();
        }
        break;
      }
    }
    work(0);
  } // Join threads

  if (auto it = std::ranges::find_if(errors, [](const std::exception_ptr& e)
                                     { return static_cast<bool>(e); });
      it != errors.end())
  {
    std::rethrow_exception(*it);
  }

  nodes.resize(l0);
  return {std::move(nodes), std::move(level_offsets)};
}
//-----------------------------------------------------------------------------
// Reverse Cuthill-McKee algorithm, finding a reordering for the given
// graph, operating only on nodes which are yet unlabelled (indicated
// with -1 in the vector rlabel).
std::vector<std::int32_t>
rcm_reorder_unlabelled(const graph::AdjacencyList<std::int32_t>& graph,
                       std::span<const std::int32_t> rlabel, int num_threads)
{
  common::Timer timer("Reverse Cuthill-McKee ordering");

  const std::int32_t n = graph.num_nodes();

  // Degree comparison function
  auto cmp_degree = [&graph](auto a, auto b)
  { return graph.num_links(a) < graph.num_links(b); };

  // Pick an arbitrary vertex of minimal degree and call it v
  std::int32_t v = 0;
  std::int32_t dmin = std::numeric_limits<std::int32_t>::max();
  for (std::int32_t i = 0; i < n; ++i)
  {
    if (int d = graph.num_links(i); rlabel[i] == -1 and d < dmin)
    {
      v = i;
      dmin = d;
    }
  }

  // Find a pseudo-peripheral root: repeatedly move to the minimum-degree
  // vertex of the deepest level found so far (the classical George-Liu
  // "double sweep"), stopping once no deeper level structure is found.
  auto [lv, lv_offsets] = level_structure(graph, v, false, num_threads);
  while (true)
  {
    std::span<const int> lv_final(
        std::next(lv.begin(), lv_offsets[lv_offsets.size() - 2]), lv.end());
    int s = *std::ranges::min_element(lv_final, cmp_degree);
    auto [ls, ls_offsets] = level_structure(graph, s, false, num_threads);
    if (ls_offsets.size() > lv_offsets.size())
    {
      v = s;
      lv = std::move(ls);
      lv_offsets = std::move(ls_offsets);
    }
    else
      break;
  }

  // Cuthill-McKee numbering, breadth-first from the root: each time a
  // vertex is processed, its not-yet-discovered neighbours are appended
  // in increasing degree order. Note this sorts each vertex's own
  // newly-discovered neighbours as they are found, not each BFS level
  // as a whole group -- the latter is a common but lower-quality
  // simplification, since it discards the parent/discovery order that
  // the standard algorithm relies on.
  std::vector<int> rv = level_structure(graph, v, true, num_threads).first;

  // Reverse the numbering -- the "reverse" in Reverse Cuthill-McKee --
  // which tends to reduce profile relative to plain Cuthill-McKee.
  std::ranges::reverse(rv);

  return rv;
}

} // namespace

//-----------------------------------------------------------------------------
std::vector<std::int32_t>
graph::reorder_rcm(const graph::AdjacencyList<std::int32_t>& graph)
{
  return graph::reorder_rcm_threaded(graph, 1);
}
//-----------------------------------------------------------------------------
std::vector<std::int32_t>
graph::reorder_rcm_threaded(const graph::AdjacencyList<std::int32_t>& graph,
                            int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  const std::int32_t n = graph.num_nodes();
  std::vector<std::int32_t> r(n, -1);
  std::vector<std::int32_t> rv;

  // Repeat for each disconnected part of the graph
  int count = 0;
  while (count < n)
  {
    rv = rcm_reorder_unlabelled(graph, r, num_threads);
    assert(!rv.empty());

    // Reverse permutation
    for (std::int32_t q : rv)
      r[q] = count++;
  }

  // Check all labelled
  assert(std::find(r.begin(), r.end(), -1) == r.end());
  return r;
}
//-----------------------------------------------------------------------------
