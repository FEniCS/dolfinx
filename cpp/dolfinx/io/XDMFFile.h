// Copyright (C) 2012-2020 Chris N. Richardson, Garth N. Wells and Michal Habera
//
// This file is part of DOLFINx (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#ifdef HAS_HDF5

#include "FileMode.h"
#include "HDF5Interface.h"
#include <concepts>
#include <dolfinx/common/MPI.h>
#include <dolfinx/mesh/cell_types.h>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace pugi
{
class xml_node;
class xml_document;
} // namespace pugi

namespace dolfinx::fem
{
template <std::floating_point T>
class CoordinateElement;
template <dolfinx::scalar T, std::floating_point U>
class Function;
} // namespace dolfinx::fem

namespace dolfinx::mesh
{
template <std::floating_point T>
class Geometry;
enum class GhostMode : std::uint8_t;
template <std::floating_point T>
class Mesh;
template <typename T>
class MeshTags;
} // namespace dolfinx::mesh

namespace dolfinx::io
{

/// @brief Read and write mesh::Mesh, fem::Function and other objects in
/// XDMF.
///
/// This class supports the output of meshes and functions in XDMF
/// (http://www.xdmf.org) format. It creates an XML file that describes
/// the data and points to a HDF5 file that stores the actual problem
/// data. Output of data in parallel is supported.
///
/// XDMF is not suitable for higher-order geometries; it only supports
/// 1st- and 2nd-order geometries.
class XDMFFile
{
public:
  /// File encoding type
  enum class Encoding : std::int8_t
  {
    HDF5,
    ASCII
  };

  /// Constructor
  XDMFFile(MPI_Comm comm, const std::filesystem::path& filename,
           FileMode file_mode, Encoding encoding = Encoding::HDF5);

  /// @brief Construct an XDMF file using a legacy string mode.
  ///
  /// Prefer the type-safe overload taking `FileMode`.
  XDMFFile(MPI_Comm comm, const std::filesystem::path& filename,
           std::string_view file_mode, Encoding encoding = Encoding::HDF5)
      : XDMFFile(comm, filename, file_mode_from_string(file_mode), encoding)
  {
  }

  // Copy constructor (deleted)
  XDMFFile(const XDMFFile& file) = delete;

  /// Move constructor
  /// @note Defined in the source file, where pugi::xml_document is
  /// complete.
  XDMFFile(XDMFFile&& file) noexcept;

  /// Destructor
  /// @note Any failure to close the HDF5 file is logged rather than
  /// thrown, since a throwing destructor would terminate. Call ::close
  /// explicitly where the failure must be reported.
  /// @note Defined in the source file, where pugi::xml_document is
  /// complete.
  ~XDMFFile();

  // Copy assignment (deleted)
  XDMFFile& operator=(const XDMFFile& file) = delete;

  /// Move assignment
  /// @note Defined in the source file, where pugi::xml_document is
  /// complete.
  XDMFFile& operator=(XDMFFile&& file) noexcept;

  /// Close the file
  ///
  /// This closes open underlying HDF5 file. In ASCII mode the XML file
  /// is closed each time it is written to or read from, so close() has
  /// no effect.
  /// @throws std::runtime_error if the HDF5 file cannot be closed.
  void close();

  /// Save Mesh
  /// @param[in] mesh
  /// @param[in] xpath XPath where Mesh Grid will be written
  template <std::floating_point U>
  void write_mesh(const mesh::Mesh<U>& mesh,
                  std::string_view xpath = "/Xdmf/Domain");

  /// Save Geometry
  /// @param[in] geometry
  /// @param[in] name
  /// @param[in] xpath XPath of a node where Geometry will be inserted
  void write_geometry(const mesh::Geometry<double>& geometry,
                      std::string_view name,
                      std::string_view xpath = "/Xdmf/Domain");

  /// Read Mesh
  /// @param[in] element Element that describes the geometry of a cell
  /// @param[in] mode The type of ghosting/halo to use for the mesh when
  /// distributed in parallel
  /// @param[in] name
  /// @param[in] xpath XPath where Mesh Grid is located
  /// @param[in] max_facet_to_cell_links Maximum number of cells that can
  /// be linked to a facet.
  /// @param[in] num_threads Number threads to use in mesh construction.
  /// @return A Mesh distributed on the same communicator as the
  ///   XDMFFile
  mesh::Mesh<double>
  read_mesh(const fem::CoordinateElement<double>& element, mesh::GhostMode mode,
            std::string_view name, std::string_view xpath = "/Xdmf/Domain",
            std::optional<std::int32_t> max_facet_to_cell_links = 2,
            int num_threads = 1) const;

  /// Read Topology data for Mesh
  /// @param[in] name Name of the mesh (Grid)
  /// @param[in] xpath XPath where Mesh Grid data is located
  /// @return (Cell type, degree), and cells topology (global node indexing)
  std::pair<std::vector<std::int64_t>, std::array<std::size_t, 2>>
  read_topology_data(std::string_view name,
                     std::string_view xpath = "/Xdmf/Domain") const;

  /// Read Geometry data for Mesh
  /// @param[in] name Name of the mesh (Grid)
  /// @param[in] xpath XPath where Mesh Grid data is located
  /// @return points on each process
  std::pair<std::variant<std::vector<float>, std::vector<double>>,
            std::array<std::size_t, 2>>
  read_geometry_data(std::string_view name,
                     std::string_view xpath = "/Xdmf/Domain") const;

  /// Read information about cell type
  /// @param[in] grid_name Name of Grid for which cell type is needed
  /// @param[in] xpath XPath where Grid is stored
  std::pair<mesh::CellType, int> read_cell_type(std::string_view grid_name,
                                                std::string_view xpath
                                                = "/Xdmf/Domain") const;

  /// @brief Write a fem::Function to file.
  ///
  /// @pre The fem::Function `u` must be (i) a lowest-order (P0)
  /// discontinuous Lagrange element or (ii) a continuous Lagrange
  /// element where the element 'nodes' are the same as the nodes of its
  /// mesh::Mesh. Otherwise an exception is raised.
  ///
  /// @note User interpolation to a suitable Lagrange space may be
  /// required to satisfy the precondition on `u`. The VTX output
  /// (io::VTXWriter) format is recommended over XDMF for discontinuous
  /// and/or high-order spaces.
  ///
  /// @param[in] u Function to write to file.
  /// @param[in] t Time stamp to associate with `u`.
  /// @param[in] mesh_xpath XPath for a Grid under which `u` will be
  /// inserted.
  template <dolfinx::scalar T, std::floating_point U = scalar_value_t<T>>
  void write_function(const fem::Function<T, U>& u, double t,
                      std::string_view mesh_xpath
                      = "/Xdmf/Domain/Grid[@GridType='Uniform'][1]");

  /// Write MeshTags
  /// @param[in] meshtags
  /// @param[in] x Mesh geometry
  /// @param[in] geometry_xpath XPath where Geometry is already stored
  /// in file
  /// @param[in] xpath XPath where MeshTags Grid will be inserted
  template <std::floating_point T>
  void write_meshtags(const mesh::MeshTags<std::int32_t>& meshtags,
                      const mesh::Geometry<T>& x,
                      std::string_view geometry_xpath,
                      std::string_view xpath = "/Xdmf/Domain");

  /// Read MeshTags
  /// @param[in] mesh Mesh that the input data is defined on
  /// @param[in] name Name of the grid node in the xml-scheme of the
  /// XDMF-file. E.g. "Material" in Grid Name="Material"
  /// GridType="Uniform"
  /// @param[in] attribute_name Name of the attribute to read
  /// @param[in] xpath XPath where MeshTags Grid is stored in file
  mesh::MeshTags<std::int32_t>
  read_meshtags(const mesh::Mesh<double>& mesh, std::string_view name,
                std::optional<std::string_view> attribute_name,
                std::string_view xpath = "/Xdmf/Domain") const;

  /// Write Information
  /// @param[in] name
  /// @param[in] value String to store into Information tag
  /// @param[in] xpath XPath where Information will be inserted
  void write_information(std::string_view name, std::string_view value,
                         std::string_view xpath = "/Xdmf/Domain/");

  /// Read Information
  /// @param[in] name
  /// @param[in] xpath XPath where Information is stored in file
  std::string read_information(std::string_view name,
                               std::string_view xpath = "/Xdmf/Domain/") const;

  /// Flush the output to disk. Output is not guaranteed to be written fully to
  /// disk with a 'write' call.
  void flush();

  /// Get the MPI communicator
  /// @return The MPI communicator for the file object
  MPI_Comm comm() const;

private:
  // MPI communicator
  dolfinx::MPI::Comm _comm;

  // Filename
  std::filesystem::path _filename;

  // File mode
  FileMode _file_mode;

  // HDF5 file handle. Owning, so that the identifier is released if the
  // constructor throws after opening the file, and on destruction.
  hdf5::Handle _h5_id{H5I_INVALID_HID, H5Fclose};

  // The XML document currently representing the XDMF which needs to be
  // kept open for time series etc.
  std::unique_ptr<pugi::xml_document> _xml_doc;

  Encoding _encoding;
};

} // namespace dolfinx::io

#endif
