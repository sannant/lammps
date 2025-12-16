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

#ifdef BOND_CLASS
// clang-format off
BondStyle(langevin,BondLangevin);
// clang-format on
#else

#ifndef LMP_BOND_LANGEVIN_H
#define LMP_BOND_LANGEVIN_H

#include "bond.h"

namespace LAMMPS_NS {

class BondLangevin : public Bond {
 public:
  BondLangevin(class LAMMPS *);
  ~BondLangevin() override;
  void compute(int, int) override;
  void coeff(int, char **) override;
  double equilibrium_distance(int) override;
  void write_restart(FILE *) override;
  void read_restart(FILE *) override;
  void write_data(FILE *) override;
  double single(int, double, int, int, double &) override;

 protected:
  double *kuhn_length;      // Kuhn length b
  double *chain_monomers;   // Number of monomers N per chain

  virtual void allocate();

  // Chain conformational energy (Langevin model) and its derivative
  double chain_energy(double r, double b, double N) const;
  double chain_force(double r, double b, double N) const;

  // Inverse Langevin function (Cohen approximation)
  double inverse_langevin(double x) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
