// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <memory>
#include <new>
#include <type_traits>
#include <vector>

namespace dolfinx::common
{
/// @brief Allocator that default-initialises elements constructed
/// without a value, so that sizing a container does not zero-fill
/// trivial types.
/// @tparam V Element type.
template <typename V>
struct default_init_allocator : std::allocator<V>
{
  using std::allocator<V>::allocator;

  /// @brief Default-initialise an element.
  /// @param[in] p Storage for the element.
  template <typename U>
  void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>)
  {
    ::new (static_cast<void*>(p)) U;
  }
};

/// @brief Vector that does not initialise elements of trivial type when
/// it is sized.
///
/// Use for a large array that threads fill. Zero-filling it first would
/// be serial, and would include the cost of the page faults. Elements
/// must be written before they are read.
/// @tparam V Element type.
template <typename V>
using uninit_vector = std::vector<V, default_init_allocator<V>>;
} // namespace dolfinx::common
