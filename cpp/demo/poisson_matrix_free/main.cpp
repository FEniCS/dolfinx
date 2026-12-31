// ```text
// Copyright (C) 2022 Igor A. Baratta
// This file is part of DOLFINx (https://www.fenicsproject.org)
// SPDX-License-Identifier:    LGPL-3.0-or-later
// ```

// # Matrix-free conjugate gradient (CG) solver
//
// This demo illustrates how to:
//
// * Solve a linear partial differential equation using a matrix-free CG
//   solver
// * Create and apply Dirichlet boundary conditions
// * Compute errors
//
// ## Equation and problem definition
//
// We solve the Poisson problem
//
// \begin{align*}
//   - \nabla^{2} u &= f \quad {\rm in} \ \Omega, \\
//   u &= u_D \quad {\rm on} \ \partial\Omega,
// \end{align*}
//
// on $\Omega = [0, 1] \times [0, 1]$, with
//
// \begin{align*}
//   u_D &= 1 + x^2 + 2y^2, \\
//   f &= -6.
// \end{align*}
//
// The exact solution is $u = u_D$, which lies in the quadratic Lagrange
// space used here, so the error is limited by the solver tolerance and
// rounding.
//
// In a matrix-free method the system matrix $A$ is never formed.
// Instead, the CG solver uses a function that computes the product
// $y = Ax$ by assembling the action of the bilinear form,
// $M(v) = a(u_i, v)$, where the coefficient $u_i$ holds the entries of
// $x$.
//
// ```{note}
// This demo illustrates the use of a matrix-free conjugate gradient
// solver. Many practical problems will also require a preconditioner to
// create an efficient solver.
// ```
//
// ## Implementation
//
// Running this demo requires the files:
// {download}`demo_poisson_matrix_free/main.cpp`,
// {download}`demo_poisson_matrix_free/poisson.py` and
// {download}`demo_poisson_matrix_free/CMakeLists.txt`.
//
// ### UFL form file
//
// The UFL forms are defined in
// {download}`demo_poisson_matrix_free/poisson.py`.
// ````{admonition} UFL form implemented in Python
// :class: dropdown
// ![ufl-code]
// ````
//
// ### C++ program

#include "poisson.h"
#include <algorithm>
#include <basix/finite-element.h>
#include <cmath>
#include <complex>
#include <concepts>
#include <dolfinx.h>
#include <dolfinx/common/types.h>
#include <dolfinx/fem/Constant.h>
#include <iostream>
#include <memory>
#include <petscsystypes.h>

using namespace dolfinx;

// We first implement a simple CG solver that needs only the action of
// the operator.

namespace linalg
{
/// @brief Compute vector r = alpha * x + y.
/// @param[out] r
/// @param[in] alpha
/// @param[in] x
/// @param[in] y
void axpy(auto&& r, auto alpha, auto&& x, auto&& y)
{
  std::ranges::transform(x.array(), y.array(), r.array().begin(),
                         [alpha](auto x, auto y) { return alpha * x + y; });
}

/// @brief Solve problem A.x = b using the conjugate gradient (CG)
/// method.
///
/// @param[in,out] x Solution vector, which may be set to an initial
/// guess and is therefore not zeroed.
/// @param[in] b Right-hand side vector.
/// @param[in] action Function that computes the action of the linear
/// operator on a vector.
/// @param[in] kmax Maximum number of iterations
/// @param[in] rtol Relative tolerance for convergence
/// @return Number of CG iterations.
/// @pre The ghost values of `x` and `b` must be updated before this
/// function is called.
int cg(auto& x, auto& b, auto action, int kmax = 50, double rtol = 1e-8)
{
  using T = typename std::decay_t<decltype(x)>::value_type;

  // Create working vectors
  la::Vector r(b), y(b);

  // Compute initial residual r0 = b - Ax0
  action(x, y);
  axpy(r, T(-1), y, b);

  // Create p work vector
  la::Vector p(r);

  // Iterations of CG
  auto rnorm0 = la::squared_norm(r);
  auto rtol2 = rtol * rtol;
  auto rnorm = rnorm0;
  int k = 0;
  while (k < kmax)
  {
    ++k;

    // Compute y = A p
    action(p, y);

    // Compute alpha = r.r/p.y
    T alpha = rnorm / la::inner_product(p, y);

    // Update x (x <- x + alpha*p)
    axpy(x, alpha, p, x);

    // Update r (r <- r - alpha*y)
    axpy(r, -alpha, y, r);

    // Update residual norm
    auto rnorm_new = la::squared_norm(r);
    T beta = rnorm_new / rnorm;
    rnorm = rnorm_new;

    if (rnorm / rnorm0 < rtol2)
      break;

    // Update p (p <- beta * p + r)
    axpy(p, beta, p, r);
  }

  return k;
}
} // namespace linalg

// The `solver` function creates the mesh and function space, applies
// the Dirichlet boundary condition to the right-hand side vector by
// lifting, and defines the operator action. Constrained
// degrees-of-freedom are excluded from the solve by zeroing the
// corresponding entries of the right-hand side and of each computed
// action. The boundary values are inserted into the solution after the
// solve, and the squared $L^2$ error is computed.

template <typename T, std::floating_point U>
void solver(MPI_Comm comm)
{
  // Create mesh and function space
  auto mesh = std::make_shared<mesh::Mesh<U>>(mesh::create_rectangle<U>(
      comm, {{{0.0, 0.0}, {1.0, 1.0}}}, {10, 10}, mesh::CellType::triangle,
      graph::partition_graph));
  auto element = basix::create_element<U>(
      basix::element::family::P, basix::cell::type::triangle, 2,
      basix::element::lagrange_variant::unset,
      basix::element::dpc_variant::unset, false);
  auto V = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(
      mesh, std::make_shared<fem::FiniteElement<U>>(element,
                                                    mesh->geometry().dim())));

  // Constant source term for the linear form
  auto f = std::make_shared<fem::Constant<T>>(-6.0);

  // Define variational forms
  fem::Form<T, U> L
      = fem::create_form<T>(*form_poisson_L, {V}, {}, {{"f", f}}, {}, {});

  // Action of the bilinear form a on the function ui
  auto ui = std::make_shared<fem::Function<T, U>>(V);
  fem::Form<T, U> M
      = fem::create_form<T>(*form_poisson_M, {V}, {{"ui", ui}}, {{}}, {}, {});

  // Define boundary condition
  auto u_D = std::make_shared<fem::Function<T, U>>(V);
  u_D->interpolate(
      [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
      {
        std::vector<T> f(x.extent(1));
        for (std::size_t p = 0; p < x.extent(1); ++p)
          f[p] = 1 + x(0, p) * x(0, p) + 2 * x(1, p) * x(1, p);
        return {std::move(f), std::vector<std::size_t>{f.size()}};
      });

  mesh->topology_mutable()->create_connectivity(1, 2);
  const std::vector<std::int32_t> facets
      = mesh::exterior_facet_indices(*mesh->topology(), 0);
  std::vector<std::int32_t> bdofs = fem::locate_dofs_topological(
      *V->mesh()->topology_mutable(), *V->dofmap(), 1, facets);
  auto bc = std::make_shared<const fem::DirichletBC<T>>(u_D, bdofs);

  // Assemble RHS vector
  la::Vector<T> b(V->dofmap()->index_map, V->dofmap()->index_map_bs());
  fem::assemble_vector(b.array(), L);

  // Apply lifting to account for Dirichlet boundary condition
  // b <- b - A * x_bc
  bc->set(ui->x()->array(), std::nullopt, T(-1));
  fem::assemble_vector(b.array(), M);

  // Communicate ghost values
  b.scatter_rev(std::plus<T>());

  // Set BC dofs to zero (effectively zeroes columns of A)
  bc->set(b.array(), std::nullopt, T(0));

  b.scatter_fwd();

  // Pack coefficients and constants
  auto coeff = fem::allocate_coefficient_storage(M);
  std::vector<T> constants = fem::pack_constants(M);

  // Create function for computing the action of A on x (y = Ax)
  auto action = [&M, &ui, &bc, &coeff, &constants](auto& x, auto& y)
  {
    // Zero y
    std::ranges::fill(y.array(), 0);

    // Update coefficient ui (just copy data from x to ui)
    std::ranges::copy(x.array(), ui->x()->array().begin());

    // Compute action of A on x
    fem::pack_coefficients(M, coeff);
    fem::assemble_vector(y.array(), M, std::span<const T>(constants),
                         fem::make_coefficients_span(coeff));

    // Set BC dofs to zero (effectively zeroes rows of A)
    bc->set(y.array(), std::nullopt, T(0));

    // Accumulate ghost values
    y.scatter_rev(std::plus<T>());

    // Update ghost values
    y.scatter_fwd();
  };

  // Compute solution using the CG method
  auto u = std::make_shared<fem::Function<T>>(V);
  int num_it = linalg::cg(*u->x(), b, action, 200, 1e-6);

  // Set BC values in the solution vectors
  bc->set(u->x()->array(), std::nullopt, T(1));

  // Compute the squared L2 error, (u - u_D, u - u_D)
  fem::Form<T> E = fem::create_form<T, U>(
      *form_poisson_E, {}, {{"uexact", u_D}, {"usol", u}}, {}, {}, {}, mesh);
  T error = fem::assemble_scalar(E);
  if (dolfinx::MPI::rank(comm) == 0)
  {
    std::cout << "Number of CG iterations " << num_it << std::endl;
    std::cout << "Finite element error (L2 norm (squared)) " << std::abs(error)
              << std::endl;
  }
}

/// Main program
int main(int argc, char* argv[])
{
  using T = PetscScalar;
  using U = typename dolfinx::scalar_value_t<T>;
  init_logging(argc, argv);
  MPI_Init(&argc, &argv);
  solver<T, U>(MPI_COMM_WORLD);
  MPI_Finalize();
  return 0;
}
