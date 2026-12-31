#pragma once

/// @brief Support for file IO.
///
/// IO to files for checkpointing and visualisation.
namespace dolfinx::io
{
}

// DOLFINx io interface

#include <dolfinx/io/ADIOS2Writers.h>
#include <dolfinx/io/FileMode.h>
#include <dolfinx/io/VTKFile.h>

#ifdef HAS_HDF5
#include <dolfinx/io/VTKHDF.h>
#endif
