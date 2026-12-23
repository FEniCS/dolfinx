// Copyright (C) 2020-2026 Garth N. Wells
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "utils.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <dolfinx/common/IndexMap.h>
#include <dolfinx/common/MPI.h>
#include <dolfinx/common/Scatterer.h>
#include <dolfinx/common/types.h>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace dolfinx::la
{
/// @brief la::Vector scatter pack/unpack function concept.
template <class F, class Container, class ScatterContainer>
concept VectorPackKernel = requires(F f, ScatterContainer idx, Container x) {
  f(idx.cbegin(), idx.cend(), x.cbegin(), x.begin());
};

/// @brief Access to pointer function concept.
template <class GetPtr, class U, class T>
concept GetPtrConcept = requires(GetPtr f, U x) {
  { f(x) } -> std::same_as<T*>;
} and requires(GetPtr f, const U x) {
  { f(x) } -> std::same_as<const T*>;
};

/// @brief A vector that can be distributed across processes.
///
/// @tparam T Scalar type of the vector.
/// @tparam Container Data container type. This is typically
/// `std::vector<T>` on CPUs, and `thrust::device_vector<T>` on GPUs.
/// @tparam ScatterContainer Storage container type for the scatterer
/// indices. This is typically `std::vector<std::int32_t>` on CPUs, and
/// `thrust::device_vector<std::int32_t>` on GPUs.
template <typename T, typename Container = std::vector<T>,
          typename ScatterContainer = std::vector<std::int32_t>>
class Vector
{
  static_assert(std::is_same_v<typename Container::value_type, T>);

  template <typename, typename, typename>
  friend class Vector;

private:
  /// @brief Call `f` with the block size as a compile-time constant for
  /// the common block sizes, and as a plain `int` otherwise.
  ///
  /// The pack/unpack inner loops run over the block size, so giving it
  /// to the compiler as a constant lets them be unrolled. Without this
  /// the scatter is several times slower. la::MatrixCSR::mult does the
  /// same for spmv.
  template <class F>
  static void dispatch_bs(int bs, F&& f)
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

  /// @brief Return a 'pack' function for packing a send buffer.
  ///
  /// Typically used for forward and reverse scatter operations on a
  /// CPU.
  auto get_pack()
  {
    return [bs = _bs](typename ScatterContainer::const_iterator idx_first,
                      typename ScatterContainer::const_iterator idx_last,
                      const auto in_first, auto out_first)
    {
      // out[i * bs + j] = in[idx[i] * bs + j]
      dispatch_bs(bs,
                  [&](auto B)
                  {
                    auto out = out_first;
                    for (auto idx = idx_first; idx != idx_last; ++idx)
                    {
                      auto in = std::next(in_first, (*idx) * B);
                      for (int j = 0; j < B; ++j, ++in, ++out)
                        *out = *in;
                    }
                  });
    };
  }

  /// @brief Return an 'unpack' function for unpacking a receive buffer.
  /// Assigns received values to entries.
  ///
  /// Typically used to unpack into ghost entries on a CPU.
  auto get_unpack()
  {
    // Assignment is accumulation with an operation that keeps the
    // received value
    return get_unpack_op([](auto, auto received) { return received; });
  }

  /// @brief Return an 'unpack' function for unpacking a receive buffer.
  /// Applies a binary operation and assigns to entries.
  ///
  /// Typically used to unpack into owned entries on a CPU. Commonly
  /// more than one value per entry is received.
  template <typename BinaryOp>
  auto get_unpack_op(BinaryOp op)
  {
    return [op, bs = _bs](typename ScatterContainer::const_iterator idx_first,
                          typename ScatterContainer::const_iterator idx_last,
                          const auto in_first, auto out_first)
    {
      // out[idx[i] * bs + j] = op(out[idx[i] * bs + j], in[i * bs + j])
      dispatch_bs(bs,
                  [&](auto B)
                  {
                    auto in = in_first;
                    for (auto idx = idx_first; idx != idx_last; ++idx)
                    {
                      auto out = std::next(out_first, (*idx) * B);
                      for (int j = 0; j < B; ++j, ++in, ++out)
                        *out = op(*out, *in);
                    }
                  });
    };
  }

public:
  /// Container type
  using container_type = Container;

  /// Scalar type
  using value_type = container_type::value_type;

  static_assert(std::is_same_v<value_type, typename container_type::value_type>,
                "Scalar type and container value type must be the same.");

  /// @brief Create a distributed vector.
  ///
  /// This constructor creates a new Scatterer for the Vector. For
  /// applications that create many Vectors with the same parallel layout,
  /// constructing a distinct Scatterer for each Vector can exhaust the
  /// available MPI communicators. This can be avoided by creating one
  /// Scatterer and sharing it among those Vectors using the constructor that
  /// takes a shared pointer to an existing Scatterer.
  ///
  /// @param map Index map that describes the parallel layout of
  /// the data.
  /// @param bs Number of entries per index map 'index' (block size).
  Vector(std::shared_ptr<const common::IndexMap> map, int bs)
      : Vector(map, bs,
               std::make_shared<common::Scatterer<ScatterContainer>>(*map))
  {
  }

  /// @brief Create a distributed vector using an existing scatterer.
  ///
  /// @param[in] map Index map that describes the parallel layout of
  /// the data.
  /// @param[in] bs Number of entries per index map 'index' (block size).
  /// @param[in] scatterer Scatterer compatible with `map`.
  Vector(std::shared_ptr<const common::IndexMap> map, int bs,
         std::shared_ptr<const common::Scatterer<ScatterContainer>> scatterer)
      : _map(std::move(map)), _bs(bs),
        _x(bs * (_map->size_local() + _map->num_ghosts())),
        _scatterer(std::move(scatterer)),
        _buffer_local(bs * _scatterer->local_indices_block().size()),
        _buffer_remote(bs * _scatterer->remote_indices_block().size())
  {
  }

  /// Copy constructor
  /// @note A scatter in flight is not inherited by the copy, which must
  /// not be given a matching scatter_fwd_end()/scatter_rev_end().
  Vector(const Vector& x) = default;

  /// Move constructor
  /// @note A scatter in flight transfers to the new vector, which must
  /// complete it with scatter_fwd_end()/scatter_rev_end().
  Vector(Vector&& x) = default;

private:
  /// @brief Return a shared pointer to a Scatter, which points (1) to
  /// the input Scatterer or (2) to a copy of input Scatterer.
  ///
  /// If the new and old Vectors share the same Scatterer type, the
  /// Scatterer is shared. If the new Vector uses a different
  /// Scatterer storage type, then a new Scatterer is created.
  ///
  /// @param sc Scatter of the Vector being copied.
  /// @return Scatter for use with the new Vector.
  std::shared_ptr<const common::Scatterer<ScatterContainer>>
  scatter_ptr(auto sc) const
  {
    using SC = typename std::remove_cv<
        typename decltype(sc)::element_type>::type::container_type;
    if constexpr (std::is_same_v<ScatterContainer, SC>)
      return sc; // Scatters use same container
    else         // Scatters use different containers, so copy
      return std::make_shared<common::Scatterer<ScatterContainer>>(*sc);
  }

public:
  /// @brief Create a vector by copying and converting another vector.
  ///
  /// The local vector data, including ghost values, is copied and converted to
  /// `T` and `Container`. The index map is shared with `x`. If the scatter
  /// container types are the same, the scatterer is also shared; otherwise, a
  /// converted copy of the scatterer is created.
  ///
  /// This constructor can be used to convert the scalar type, e.g. from
  /// `double` to `float`, or to transfer a vector between CPU and GPU storage.
  ///
  /// @note Construction is collective when `ScatterContainer` and
  /// `ScatterContainer0` differ because copying the scatterer duplicates its
  /// MPI neighbourhood communicators.
  ///
  /// @tparam T0 Scalar type of the Vector being copied.
  /// @tparam Container0 Data container type of the Vector being copied.
  /// @tparam ScatterContainer0 Scatterer container type of the Vector
  /// being copied.
  /// @param[in] x Vector to copy and convert.
  template <typename T0, typename Container0, typename ScatterContainer0>
  explicit Vector(const Vector<T0, Container0, ScatterContainer0>& x)
      : _map(x.index_map()), _bs(x.bs()), _x(x._x.begin(), x._x.end()),
        _scatterer(scatter_ptr(x._scatterer)),
        _buffer_local(_bs * _scatterer->local_indices_block().size()),
        _buffer_remote(_bs * _scatterer->remote_indices_block().size())
  {
  }

  // Assignment operator (disabled)
  Vector& operator=(const Vector& x) = delete;

  /// Move assignment operator
  /// @note A scatter in flight on `x` transfers to this vector. Any
  /// scatter in flight on this vector is dropped, so a prior
  /// scatter_fwd_begin()/scatter_rev_begin() on it must already have a
  /// matching end call.
  Vector& operator=(Vector&& x) = default;

  /// @deprecated Use `std::ranges::fill(u.array(), v)` instead.
  /// @brief Set all entries (including ghosts).
  ///
  /// @param[in] v Value to set all entries to (on calling rank).
  [[deprecated("Use std::ranges::fill(u.array(), v) instead.")]] void
  set(value_type v)
  {
    std::ranges::fill(_x, v);
  }

  /// @brief Begin scatter (send) of local data that is ghosted on other
  /// processes.
  ///
  /// The user provides the function to pack to the send buffer.
  /// Typical use is a specialised function to pack data that
  /// resides on a GPU.
  ///
  /// @note Collective MPI operation. Every rank in the communicator
  /// must call this function, including ranks without neighbours.
  ///
  /// @tparam U Pack function type.
  /// @tparam GetPtr Function type that accesses a container's data pointer.
  /// @param pack Function that packs owned data into a send buffer.
  /// @param get_ptr Function that for a `Container` type returns the
  /// pointer to the underlying data.
  template <typename U, typename GetPtr>
    requires VectorPackKernel<U, container_type, ScatterContainer>
             and GetPtrConcept<GetPtr, Container, T>
  void scatter_fwd_begin(U pack, GetPtr get_ptr)
  {
    pack(_scatterer->local_indices_block().begin(),
         _scatterer->local_indices_block().end(), _x.begin(),
         _buffer_local.begin());
    _scatterer->scatter_fwd_begin(get_ptr(_buffer_local),
                                  get_ptr(_buffer_remote), _bs,
                                  _request.request());
  }

  /// @brief Begin scatter (send) of local data that is ghosted on other
  /// processes (simplified CPU version).
  ///
  /// Suitable for scatter operations on a CPU with `std::vector`
  /// storage. The send buffer is packed internally by a function that
  /// is suitable for use on a CPU.
  ///
  /// @note Collective MPI operation. Every rank in the communicator
  /// must call this function, including ranks without neighbours.
  void scatter_fwd_begin()
    requires requires(Container c) {
      { c.data() } -> std::same_as<T*>;
    }
  {
    scatter_fwd_begin(get_pack(), [](auto&& x) { return x.data(); });
  }

  /// @brief End scatter (send) of local data values that are ghosted on
  /// other processes.
  ///
  /// The user provides the function to unpack the receive buffer.
  /// Typical use is a specialised function to unpack data
  /// that resides on a GPU.
  ///
  /// @note Local completion of the caller's own request, not itself
  /// collective. Every rank that called ::scatter_fwd_begin must
  /// still call this before reusing the buffers.
  ///
  /// @tparam U Unpack function type.
  /// @param unpack Function to unpack the receive buffer into the ghost
  /// entries.
  template <typename U>
    requires VectorPackKernel<U, container_type, ScatterContainer>
  void scatter_fwd_end(U unpack)
  {
    _scatterer->scatter_fwd_end(_request.request());
    unpack(_scatterer->remote_indices_block().begin(),
           _scatterer->remote_indices_block().end(), _buffer_remote.begin(),
           std::next(_x.begin(), _bs * _map->size_local()));
  }

  /// @brief End scatter (send) of local data values that are ghosted on
  /// other processes (simplified CPU version).
  ///
  /// Suitable for scatter operations on a CPU with `std::vector`
  /// storage. The receive buffer is unpacked internally by a function
  /// that is suitable for use on a CPU.
  ///
  /// @note Local completion of the caller's own request, not itself
  /// collective. Every rank that called ::scatter_fwd_begin must
  /// still call this before reusing the buffers.
  void scatter_fwd_end()
    requires requires(Container c) {
      { c.data() } -> std::same_as<T*>;
    }
  {
    this->scatter_fwd_end(get_unpack());
  }

  /// @brief Scatter (send) of local data values that are ghosted on
  /// other processes and update ghost entry values (simplified CPU
  /// version).
  ///
  /// Suitable for scatter operations on a CPU with `std::vector`
  /// storage. The send buffer is packed and the receive buffer unpacked
  /// by a function that is suitable for use on a CPU.
  ///
  /// @note Collective MPI operation. Every rank in the communicator
  /// must call this function, including ranks without neighbours.
  void scatter_fwd()
    requires requires(Container c) {
      { c.data() } -> std::same_as<T*>;
    }
  {
    this->scatter_fwd_begin(get_pack(), [](auto&& x) { return x.data(); });
    this->scatter_fwd_end(get_unpack());
  }

  /// @brief Start scatter (send) of ghost entry data to the owning
  /// process of an index.
  ///
  /// The user provides the function to pack to the send buffer.
  /// Typical use is a specialised function to pack data that
  /// resides on a GPU.
  ///
  /// @note Collective MPI operation. Every rank in the communicator
  /// must call this function, including ranks without neighbours.
  /// @tparam U Pack function type.
  /// @tparam GetPtr Function type that accesses a container's data pointer.
  /// @param pack Function that packs ghost data into a send buffer.
  /// @param get_ptr Function that for a `Container` type returns the
  /// pointer to the underlying data.
  template <typename U, typename GetPtr>
    requires VectorPackKernel<U, container_type, ScatterContainer>
             and GetPtrConcept<GetPtr, Container, T>
  void scatter_rev_begin(U pack, GetPtr get_ptr)
  {
    std::int32_t local_size = _bs * _map->size_local();
    pack(_scatterer->remote_indices_block().begin(),
         _scatterer->remote_indices_block().end(),
         std::next(_x.begin(), local_size), _buffer_remote.begin());
    _scatterer->scatter_rev_begin(get_ptr(_buffer_remote),
                                  get_ptr(_buffer_local), _bs,
                                  _request.request());
  }

  /// @brief Start scatter (send) of ghost entry data to the owning
  /// process of an index (simplified CPU version).
  ///
  /// Suitable for scatter operations on a CPU with `std::vector`
  /// storage. The send buffer is packed internally by a function that
  /// is suitable for use on a CPU.
  ///
  /// @note Collective MPI operation. Every rank in the communicator
  /// must call this function, including ranks without neighbours.
  void scatter_rev_begin()
    requires requires(Container c) {
      { c.data() } -> std::same_as<T*>;
    }
  {
    scatter_rev_begin(get_pack(), [](auto&& x) { return x.data(); });
  }

  /// @brief End scatter of ghost data to owner and update owned entries
  ///
  /// For an owned entry, data from more than one process may be
  /// received. The received data can be summed or inserted into the
  /// owning entry by the `unpack` function.
  ///
  /// @note Local completion of the caller's own request, not itself
  /// collective. Every rank that called ::scatter_rev_begin must
  /// still call this before reusing the buffers.
  ///
  /// @tparam U Unpack function type.
  template <typename U>
    requires VectorPackKernel<U, container_type, ScatterContainer>
  void scatter_rev_end(U unpack)
  {
    _scatterer->scatter_rev_end(_request.request());
    unpack(_scatterer->local_indices_block().begin(),
           _scatterer->local_indices_block().end(), _buffer_local.begin(),
           _x.begin());
  }

  /// @brief Scatter (send) of ghost data values to the owning process
  /// and assign/accumulate into the owned data entries (simplified CPU
  /// version).
  ///
  /// For an owned entry, data from more than one process may be
  /// received. The received data can be summed or inserted into the
  /// owning entry. This is controlled by the `op` function.
  ///
  /// @note Collective MPI operation. Every rank in the communicator
  /// must call this function, including ranks without neighbours.
  ///
  /// @param op IndexMap operation (add or insert).
  template <class BinaryOperation>
    requires requires(Container c) {
      { c.data() } -> std::same_as<T*>;
    }
  void scatter_rev(BinaryOperation op)
  {
    this->scatter_rev_begin();
    this->scatter_rev_end(get_unpack_op(op));
  }

  /// Get IndexMap
  std::shared_ptr<const common::IndexMap> index_map() const noexcept
  {
    return _map;
  }

  /// @brief Get the scatterer used for halo communication.
  /// @return The scatterer.
  std::shared_ptr<const common::Scatterer<ScatterContainer>>
  scatterer() const noexcept
  {
    return _scatterer;
  }

  /// Get block size
  constexpr int bs() const noexcept { return _bs; }

  /// @brief Get the process-local part of the vector.
  ///
  /// Owned entries appear first, followed by ghosted entries.
  container_type& array() noexcept { return _x; }

  /// @brief Get the process-local part of the vector (const version).
  ///
  /// Owned entries appear first, followed by ghosted entries.
  const container_type& array() const noexcept { return _x; }

  /// @deprecated Use ::array instead.
  /// @brief Get local part of the vector
  [[deprecated("Use array() instead.")]] container_type&
  mutable_array() noexcept
  {
    return _x;
  }

private:
  // Map describing the data layout
  std::shared_ptr<const common::IndexMap> _map;

  // Block size
  int _bs;

  // Vector data
  container_type _x;

  // Scatter for managing MPI communication
  std::shared_ptr<const common::Scatterer<ScatterContainer>> _scatterer;

  // Request for a scatter in flight. Transfers on move, so that the
  // moved-from vector does not name the target's request.
  dolfinx::MPI::Request _request;

  // Buffers for ghost scatters
  container_type _buffer_local, _buffer_remote;
}; // namespace dolfinx::la

/// @brief Compute the inner product of two vectors.
///
/// Computes `a^{H} b` (`a^{T} b` if `a` and `b` are real). The two
/// vectors must have the same parallel layout.
///
/// @note Collective MPI operation
///
/// @param a Vector `a`.
/// @param b Vector `b`.
/// @return Inner product between `a` and `b`.
template <class V>
auto inner_product(const V& a, const V& b)
{
  using T = typename V::value_type;
  const std::int32_t local_size = a.bs() * a.index_map()->size_local();
  if (local_size != b.bs() * b.index_map()->size_local())
    throw std::invalid_argument("Incompatible vector sizes");

  const T local = std::transform_reduce(
      a.array().begin(), std::next(a.array().begin(), local_size),
      b.array().begin(), static_cast<T>(0), std::plus{},
      [](T a, T b) -> T
      {
        if constexpr (std::is_same<T, std::complex<double>>::value
                      or std::is_same<T, std::complex<float>>::value)
        {
          return std::conj(a) * b;
        }
        else
          return a * b;
      });

  T result;
  MPI_Allreduce(&local, &result, 1, dolfinx::MPI::mpi_t<T>, MPI_SUM,
                a.index_map()->comm());
  return result;
}

/// @brief Compute the squared L2 norm of vector.
///
/// @note Collective MPI operation.
template <class V>
auto squared_norm(const V& a)
{
  using T = typename V::value_type;
  T result = inner_product(a, a);
  return std::real(result);
}

/// @brief Compute the norm of the vector.
///
/// @note Collective MPI operation.
///
/// @param x Vector to compute the norm of.
/// @param type Norm type.
template <class V>
auto norm(const V& x, Norm type = Norm::l2)
{
  using T = typename V::value_type;
  switch (type)
  {
  case Norm::l1:
  {
    std::int32_t size_local = x.bs() * x.index_map()->size_local();
    using U = typename dolfinx::scalar_value_t<T>;
    U local_l1 = std::accumulate(
        x.array().begin(), std::next(x.array().begin(), size_local), U(0),
        [](auto norm, auto x) { return norm + std::abs(x); });
    U l1(0);
    MPI_Allreduce(&local_l1, &l1, 1, MPI::mpi_t<U>, MPI_SUM,
                  x.index_map()->comm());
    return l1;
  }
  case Norm::l2:
    return std::sqrt(squared_norm(x));
  case Norm::linf:
  {
    std::int32_t size_local = x.bs() * x.index_map()->size_local();
    auto max_pos = std::max_element(
        x.array().begin(), std::next(x.array().begin(), size_local),
        [](T a, T b) { return std::norm(a) < std::norm(b); });
    auto local_linf = std::abs(*max_pos);
    decltype(local_linf) linf = 0;
    MPI_Allreduce(&local_linf, &linf, 1, MPI::mpi_t<decltype(linf)>, MPI_MAX,
                  x.index_map()->comm());
    return linf;
  }
  default:
    throw std::invalid_argument("Norm type not supported");
  }
}

namespace impl
{
/// Independent partial sums per local reduction, so that the compiler
/// can vectorise it without reassociating floating-point additions.
constexpr std::size_t num_lanes = 8;

/// @private `conj(a) * b`, or `a * b` for real types.
template <dolfinx::scalar T>
T conj_mul(T a, T b)
{
  if constexpr (std::is_same_v<T, std::complex<scalar_value_t<T>>>)
    return std::conj(a) * b;
  else
    return a * b;
}

/// @private Local part of `z^{H} y` over the first `n` entries.
template <dolfinx::scalar T>
T local_dot(std::span<const T> z, std::span<const T> y, std::size_t n)
{
  std::array<T, num_lanes> acc{};
  std::size_t k = 0;
  for (; k + num_lanes <= n; k += num_lanes)
    for (std::size_t l = 0; l < num_lanes; ++l)
      acc[l] += conj_mul(z[k + l], y[k + l]);
  T sum = std::accumulate(acc.begin(), acc.end(), T(0));
  for (; k < n; ++k)
    sum += conj_mul(z[k], y[k]);
  return sum;
}

/// @private Set `y <- y - alpha x` for all entries of `y` and, in the
/// same pass, return the local part of `z^{H} y` (`y^{H} y` if
/// `Norm`) over the first `n` entries, using the updated `y`.
template <bool Norm, dolfinx::scalar T>
T axpy_dot(T alpha, std::span<const T> x, std::span<T> y, std::span<const T> z,
           std::size_t n)
{
  std::array<T, num_lanes> acc{};
  std::size_t k = 0;
  for (; k + num_lanes <= n; k += num_lanes)
  {
    for (std::size_t l = 0; l < num_lanes; ++l)
    {
      const T yk = y[k + l] - alpha * x[k + l];
      y[k + l] = yk;
      acc[l] += conj_mul(Norm ? yk : z[k + l], yk);
    }
  }
  T sum = std::accumulate(acc.begin(), acc.end(), T(0));
  for (; k < n; ++k)
  {
    const T yk = y[k] - alpha * x[k];
    y[k] = yk;
    sum += conj_mul(Norm ? yk : z[k], yk);
  }
  for (; k < y.size(); ++k)
    y[k] -= alpha * x[k];
  return sum;
}
} // namespace impl

/// @brief Orthonormalize a set of vectors.
///
/// Uses modified Gram-Schmidt. Each projection is fused with the
/// inner product needed by the next one (or with the norm, after the
/// last), so that every step makes a single pass over the vector data.
///
/// @note Collective MPI operation.
///
/// @tparam V dolfinx::la::Vector
/// @param[in,out] basis The set of vectors to orthonormalise. The
/// vectors must have identical parallel layouts. The vectors are
/// modified in-place.
template <class V>
void orthonormalize(std::vector<std::reference_wrapper<V>> basis)
{
  using T = typename V::value_type;
  using U = typename dolfinx::scalar_value_t<T>;
  if (basis.empty())
    return;

  const V& b0 = basis.front().get();
  const std::size_t size = b0.array().size();
  const std::size_t n = b0.bs() * b0.index_map()->size_local();
  for (const V& b : basis)
  {
    if (b.array().size() != size
        or static_cast<std::size_t>(b.bs() * b.index_map()->size_local()) != n)
    {
      throw std::invalid_argument(
          "Vectors to orthonormalize have different layouts.");
    }
  }

  MPI_Comm comm = b0.index_map()->comm();
  auto allreduce = [comm](T local) -> T
  {
    T global;
    MPI_Allreduce(&local, &global, 1, dolfinx::MPI::mpi_t<T>, MPI_SUM, comm);
    return global;
  };

  for (std::size_t i = 0; i < basis.size(); ++i)
  {
    // Orthogonalise b_i against the orthonormal b_0, ..., b_{i-1}:
    // b_i <- b_i - (b_j^H b_i) b_j for j = 0, ..., i - 1, in order. r
    // holds the next coefficient, then (after the last step) |b_i|^2.
    std::span<T> bi = basis[i].get().array();
    std::span<const T> z = i == 0 ? std::span<const T>(bi) : b0.array();
    T r = allreduce(impl::local_dot<T>(z, bi, n));
    for (std::size_t j = 0; j < i; ++j)
    {
      std::span<const T> bj = basis[j].get().array();
      if (j + 1 < i)
      {
        std::span<const T> bnext = basis[j + 1].get().array();
        r = allreduce(impl::axpy_dot<false>(r, bj, bi, bnext, n));
      }
      else
        r = allreduce(impl::axpy_dot<true>(r, bj, bi, bj, n));
    }

    // Normalise b_i
    const U norm = std::sqrt(std::real(r));
    if (norm * norm < std::numeric_limits<U>::epsilon())
    {
      throw std::runtime_error(
          "Linear dependency detected. Cannot orthogonalize.");
    }
    const U scale = U(1) / norm;
    std::ranges::transform(bi, bi.begin(),
                           [scale](T x) -> T { return x * scale; });
  }
}

/// @brief Test if basis is orthonormal.
///
/// Returns true if ||x_i - x_j|| - delta_{ij} < eps for all i, j, and
/// otherwise false.
///
/// @param[in] basis Set of vectors to check.
/// @param[in] eps Tolerance.
/// @return True is basis is orthonormal, otherwise false.
template <class V>
bool is_orthonormal(
    std::vector<std::reference_wrapper<const V>> basis,
    dolfinx::scalar_value_t<typename V::value_type> eps = std::numeric_limits<
        dolfinx::scalar_value_t<typename V::value_type>>::epsilon())
{
  using T = typename V::value_type;
  for (std::size_t i = 0; i < basis.size(); i++)
  {
    for (std::size_t j = i; j < basis.size(); ++j)
    {
      T delta_ij = (i == j) ? T(1) : T(0);
      auto dot_ij = inner_product(basis[i].get(), basis[j].get());
      if (std::norm(delta_ij - dot_ij) > eps)
        return false;
    }
  }

  return true;
}

} // namespace dolfinx::la
