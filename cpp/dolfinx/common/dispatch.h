// Copyright (C) 2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <type_traits>

/// @file dispatch.h
/// @brief Dispatch of run-time block sizes to compile-time constants.

namespace dolfinx::common::impl
{
/// @brief Call `f` with a block size of 1, 2 or 3 as a
/// `std::integral_constant<int, N>`, and any other as an `int`.
///
/// A compile-time block size lets inner loops over the block unroll and
/// index offsets fold.
///
/// @param[in] bs Block size.
/// @param[in] f Callable taking the block size.
template <typename F>
void dispatch_bs(int bs, F&& f)
{
  switch (bs)
  {
  case 1:
    return f(std::integral_constant<int, 1>{});
  case 2:
    return f(std::integral_constant<int, 2>{});
  case 3:
    return f(std::integral_constant<int, 3>{});
  default:
    return f(bs);
  }
}

/// @brief Call `f` with equal block sizes of 1, 2 or 3 as
/// `std::integral_constant<int, N>`s, and any others as `int`s.
///
/// Different sizes are not specialised, to limit the number of
/// instantiations of `f`. See dispatch_bs_mixed.
///
/// @param[in] bs0 First (row) block size.
/// @param[in] bs1 Second (column) block size.
/// @param[in] f Callable taking the two block sizes.
template <typename F>
void dispatch_bs(int bs0, int bs1, F&& f)
{
  if (bs0 == bs1)
    dispatch_bs(bs0, [&f](auto bs) { f(bs, bs); });
  else
    f(bs0, bs1);
}

/// @brief As dispatch_bs for two block sizes, and also specialise the
/// pairs (2, 1), (1, 2), (3, 1) and (1, 3).
///
/// Use where scalar and blocked spaces are commonly combined and `f` is
/// cheap to instantiate.
///
/// @param[in] bs0 First (row) block size.
/// @param[in] bs1 Second (column) block size.
/// @param[in] f Callable taking the two block sizes.
template <typename F>
void dispatch_bs_mixed(int bs0, int bs1, F&& f)
{
  using One = std::integral_constant<int, 1>;
  using Two = std::integral_constant<int, 2>;
  using Three = std::integral_constant<int, 3>;
  if (bs0 == 2 and bs1 == 1)
    f(Two{}, One{});
  else if (bs0 == 1 and bs1 == 2)
    f(One{}, Two{});
  else if (bs0 == 3 and bs1 == 1)
    f(Three{}, One{});
  else if (bs0 == 1 and bs1 == 3)
    f(One{}, Three{});
  else
    dispatch_bs(bs0, bs1, f);
}
} // namespace dolfinx::common::impl
