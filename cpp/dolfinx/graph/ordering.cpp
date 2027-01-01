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
#include <dolfinx/common/sort.h>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace dolfinx;

namespace
{
// Node state in a breadth-first search: `visited`, `unclaimed`, or the
// claiming thread. One byte per node keeps the state in cache.
using state_t = std::int8_t;
constexpr state_t visited = -1;
constexpr state_t unclaimed = std::numeric_limits<state_t>::max();

/// @brief Level structure of a breadth-first search, and its work array.
///
/// Reused between searches, so that searching a small component of a
/// large graph costs only the size of the component.
struct LevelStructure
{
  /// @brief Create an empty level structure.
  /// @param[in] n Number of graph nodes.
  explicit LevelStructure(std::int32_t n)
      : nodes(n), offsets(1, 0), state(n, unclaimed)
  {
  }

  /// Nodes found, in level order, in the first `offsets.back()` entries.
  std::vector<int> nodes;

  /// Offset of each level in `nodes`.
  std::vector<int> offsets;

  /// State of each graph node. Only the nodes found can differ from
  /// `unclaimed`.
  std::vector<state_t> state;
};
//-----------------------------------------------------------------------------
/// @brief Sort nodes by increasing degree.
void sort_by_degree(const graph::AdjacencyList<int>& graph, std::span<int> v)
{
  std::ranges::sort(v, [&graph](int a, int b)
                    { return graph.num_links(a) < graph.num_links(b); });
}
//-----------------------------------------------------------------------------
/// @brief Breadth-first level structure of the graph from `root`.
///
/// Each level lists the unvisited neighbours of the previous level's
/// nodes in the order a serial queue discovers them. If `cm`, each
/// node's newly discovered neighbours are sorted by increasing degree
/// (Cuthill-McKee order).
///
/// Levels are built serially until one has 4096 nodes. With
/// three or more threads, each later level is split into contiguous
/// thread ranges. Each unvisited node linked from the current level is
/// claimed by the lowest thread whose range links to it, which holds
/// its first parent in level order. Each thread then collects its
/// claimed nodes in its range's order, so joining the threads' nodes in
/// thread order gives the serial order.
///
/// @param[in] graph Graph to search.
/// @param[in] root Node to start from.
/// @param[in] cm If true, use Cuthill-McKee order.
/// @param[in] num_threads Number of threads.
/// @param[in,out] ls Level structure, sized for `graph`. The result of
/// any previous search is overwritten.
void level_structure(const graph::AdjacencyList<int>& graph, int root, bool cm,
                     int num_threads, LevelStructure& ls)
{
  std::span<int> nodes = ls.nodes;
  std::vector<int>& level_offsets = ls.offsets;
  std::span<state_t> state = ls.state;

  // Reset the state of the nodes found by the previous search. Filling
  // the whole array is faster, unless they are a small part of the graph.
  std::span<const int> previous = nodes.first(level_offsets.back());
  if (previous.size() >= state.size() / 8)
    std::ranges::fill(state, unclaimed);
  else
    for (int i : previous)
      state[i] = unclaimed;

  state[root] = visited;
  nodes[0] = root;
  std::size_t num_nodes = 1; // Number of nodes found
  level_offsets.assign(1, 0);

  // The extra pass and atomic claims make threads slower than the
  // serial search below three threads or for small levels. Starting
  // serially also avoids starting threads for small components.
  num_threads = std::min<int>(num_threads, unclaimed);
  const std::size_t min_level
      = num_threads < 3 ? std::numeric_limits<std::size_t>::max() : 4096;

  while (true)
  {
    const std::size_t l0 = level_offsets.back();
    const std::size_t l1 = num_nodes;
    if (l1 == l0 or l1 - l0 >= min_level)
      break;

    level_offsets.push_back(l1);
    for (std::size_t p = l0; p < l1; ++p)
    {
      const std::size_t start = num_nodes;
      for (int w : graph.links(nodes[p]))
      {
        if (state[w] != visited)
        {
          nodes[num_nodes++] = w;
          state[w] = visited;
        }
      }
      if (cm)
        sort_by_degree(graph, nodes.subspan(start, num_nodes - start));
    }
  }

  if (static_cast<int>(num_nodes) == level_offsets.back())
    return;

  // Build the remaining levels with threads, starting from the current
  // level nodes[l0:]
  int l0 = level_offsets.back(); // Position of the current level in `nodes`

  // Nodes of the current level, found by each thread, and their offsets
  // in the level
  std::vector<std::vector<int>> found(num_threads);
  std::span<const int> level = nodes.subspan(l0, num_nodes - l0);
  found.front().assign(level.begin(), level.end());
  std::vector<int> found_offsets(num_threads + 1, found.front().size());
  found_offsets.front() = 0;

  bool done = false;
  std::atomic<bool> failed = false;
  std::vector<std::exception_ptr> errors(num_threads);

  std::barrier<> sync0(num_threads);
  std::barrier sync1(num_threads,
                     [&l0, &found, &found_offsets, &done, &failed]() noexcept
                     {
                       l0 += found_offsets.back();
                       for (std::size_t t = 0; t < found.size(); ++t)
                         found_offsets[t + 1]
                             = found_offsets[t] + found[t].size();
                       done = found_offsets.back() == 0 or failed;
                     });

  auto work
      = [&graph, state, nodes, &level_offsets, &found, &found_offsets, &l0,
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
          // Not in a noexcept barrier completion, where std::bad_alloc
          // would terminate
          if (t == 0)
            level_offsets.push_back(l0 + found_offsets.back());

          next.clear();
          for (std::size_t j = 0; j + 1 < candidate_offsets.size(); ++j)
          {
            const std::size_t start = next.size();
            for (int w :
                 std::span(candidates)
                     .subspan(candidate_offsets[j],
                              candidate_offsets[j + 1] - candidate_offsets[j]))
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
              sort_by_degree(graph, std::span(next).subspan(start));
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

  // Not common::for_each_range: a failed thread launch must drop the
  // unstarted threads from the barriers, or the started ones deadlock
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

  for (const std::exception_ptr& e : errors)
    if (e)
      std::rethrow_exception(e);
}
//-----------------------------------------------------------------------------
/// @brief Find a pseudo-peripheral node of the graph component that
/// holds `v`.
///
/// Repeatedly moves to the minimum-degree vertex of the deepest level
/// found so far (the classical George-Liu "double sweep"), stopping once
/// no deeper level structure is found.
///
/// @param[in] graph Graph to search.
/// @param[in] v Node to start from.
/// @param[in] num_threads Number of threads.
/// @param[in,out] ls Work space for the searches, sized for `graph`.
/// @return The pseudo-peripheral node.
int pseudo_peripheral_node(const graph::AdjacencyList<int>& graph, int v,
                           int num_threads, LevelStructure& ls)
{
  int s = v;
  std::size_t depth = 0;
  while (true)
  {
    level_structure(graph, s, false, num_threads, ls);
    if (ls.offsets.size() <= depth)
      return v;
    v = s;
    depth = ls.offsets.size();

    std::span<const int> found = std::span(ls.nodes).first(ls.offsets.back());
    s = *std::ranges::min_element(found.subspan(ls.offsets[depth - 2]),
                                  std::ranges::less{}, [&graph](int a)
                                  { return graph.num_links(a); });
  }
}
//-----------------------------------------------------------------------------
/// @brief Graph nodes in order of increasing degree, with nodes of equal
/// degree in increasing order.
std::vector<int> nodes_by_degree(const graph::AdjacencyList<int>& graph)
{
  std::vector<int> nodes(graph.num_nodes());
  std::iota(nodes.begin(), nodes.end(), 0);
  dolfinx::radix_sort(nodes, [&graph](int i) { return graph.num_links(i); });
  return nodes;
}
} // namespace

//-----------------------------------------------------------------------------
std::vector<std::int32_t>
graph::reorder_rcm(const graph::AdjacencyList<std::int32_t>& graph,
                   int num_threads)
{
  if (num_threads < 1)
    throw std::invalid_argument("num_threads must be >= 1.");

  common::Timer timer("Reverse Cuthill-McKee ordering");

  const std::int32_t n = graph.num_nodes();
  std::vector<std::int32_t> r(n, -1);
  if (n == 0)
    return r;

  // Number the nodes of the component that holds v
  LevelStructure ls(n);
  std::int32_t count = 0;
  auto number_component = [&graph, num_threads, &ls, &r, &count](int v)
  {
    // Cuthill-McKee numbering. Sorting each vertex's new neighbours, not
    // each level as a whole, keeps the discovery order the algorithm
    // relies on.
    const int root = pseudo_peripheral_node(graph, v, num_threads, ls);
    level_structure(graph, root, true, num_threads, ls);

    // Reverse the numbering -- the "reverse" in Reverse Cuthill-McKee --
    // which tends to reduce profile relative to plain Cuthill-McKee
    for (std::int32_t i = ls.offsets.back() - 1; i >= 0; --i)
      r[ls.nodes[i]] = count++;
  };

  // Start each component from its first node of minimal degree. Nodes
  // are sorted only if the graph is disconnected.
  std::int32_t v0 = 0;
  for (std::int32_t i = 1; i < n; ++i)
    if (graph.num_links(i) < graph.num_links(v0))
      v0 = i;
  number_component(v0);
  if (count < n)
  {
    for (int v : nodes_by_degree(graph))
      if (r[v] == -1)
        number_component(v);
  }

  // Check all labelled
  assert(std::ranges::find(r, -1) == r.end());
  return r;
}
//-----------------------------------------------------------------------------
