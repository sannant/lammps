/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Antoine Sanner (ETH Zurich)
                         Lars Pastewka (University of Freiburg)
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(hydrogel,PairHydrogel);
// clang-format on
#else

#ifndef LMP_PAIR_HYDROGEL_H
#define LMP_PAIR_HYDROGEL_H

#include "pair.h"

namespace LAMMPS_NS {

class PairHydrogel : public Pair {
 public:
  PairHydrogel(class LAMMPS *);
  ~PairHydrogel() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;

  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;
  double memory_usage() override;

 protected:
  // Global parameters (set via pair_style command)
  double cut_global;          // Global cutoff for density calculation
  int weight_function_type;   // Type of weight function (0 = Lucy)

  // Per-type pair parameters (set via pair_coeff command)
  double **cut;               // Cutoff for density calculation
  double **chain_monomers;    // Number of monomers N per chain
  double **monomer_volume;    // Volume of a monomer v0
  double **flory_chi;         // Flory-Huggins parameter chi
  double **coordination;      // Coordination number (chains per crosslinker)

  // Precomputed coefficients
  double **w0;                // Weight function at r=0 (for embedding)

  // Per-atom arrays
  int nmax;                   // Allocated size of per-atom arrays
  double *rho;                // Local density at each atom
  double *fp;                 // Derivative of embedding energy dF/drho

  virtual void allocate();

  // Weight function and its derivative
  double weight_function_lucy3d(double r, double rc) const;
  double weight_function_lucy3d_derivative(double r, double rc) const;

  double weight_function_lucy2d(double r, double rc) const;
  double weight_function_lucy2d_derivative(double r, double rc) const;

  // Dispatch methods that select weight function based on type
  inline double weight_function(double r, double rc) const;
  inline double weight_function_derivative(double r, double rc) const;

  // Embedding energy (Flory-Huggins mixing) and its derivative
  double embedding_energy(double rho_val, double w0_val, double v0, double N,
                          double chi, double coord) const;
  double embedding_derivative(double rho_val, double w0_val, double v0, double N,
                              double chi, double coord) const;
};
/* ----------------------------------------------------------------------
   Inline dispatch methods for weight function selection
------------------------------------------------------------------------- */

inline double PairHydrogel::weight_function(double r, double rc) const
{
  switch (weight_function_type) {
    case 0:
      return weight_function_lucy3d(r, rc);
    case 1:
      return weight_function_lucy2d(r, rc);
    default:
      return 0.0;
  }
}

inline double PairHydrogel::weight_function_derivative(double r, double rc) const
{
  switch (weight_function_type) {
    case 0:
      return weight_function_lucy3d_derivative(r, rc);
    case 1:
      return weight_function_lucy2d_derivative(r, rc);
    default:
      return 0.0;
  }
}
}    // namespace LAMMPS_NS

#endif
#endif
