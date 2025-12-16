/* ----------------------------------------------------------------------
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

   Bond style implementing the Langevin chain conformational free energy
   for coarse-grained polymer chain models.

   The free energy of a freely-jointed chain with finite extensibility:

   A(lambda) = (N-1) * kT * [-ln(4*pi / L^{-1}(lambda) * sinh(L^{-1}(lambda)))
                             + lambda * L^{-1}(lambda)]

   where:
   - lambda = r / L0 is the stretch ratio
   - L0 = (N-1) * b is the contour length
   - L^{-1} is the inverse Langevin function (Cohen Pade approximation)

   Reference: Sanner, Maurya, Kammer, Pastewka (2025)
------------------------------------------------------------------------- */

#include "bond_langevin.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neighbor.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

static constexpr double MY_PI = 3.14159265358979323846;

/* ---------------------------------------------------------------------- */

BondLangevin::BondLangevin(LAMMPS *_lmp) : Bond(_lmp)
{
  kuhn_length = nullptr;
  chain_monomers = nullptr;
}

/* ---------------------------------------------------------------------- */

BondLangevin::~BondLangevin()
{
  if (allocated && !copymode) {
    memory->destroy(setflag);
    memory->destroy(kuhn_length);
    memory->destroy(chain_monomers);
  }
}

/* ---------------------------------------------------------------------- */

void BondLangevin::compute(int eflag, int vflag)
{
  int i1, i2, n, type;
  double delx, dely, delz, ebond, fbond;
  double rsq, r;

  ebond = 0.0;
  ev_init(eflag, vflag);

  double **x = atom->x;
  double **f = atom->f;
  int **bondlist = neighbor->bondlist;
  int nbondlist = neighbor->nbondlist;
  int nlocal = atom->nlocal;
  int newton_bond = force->newton_bond;

  for (n = 0; n < nbondlist; n++) {
    i1 = bondlist[n][0];
    i2 = bondlist[n][1];
    type = bondlist[n][2];

    delx = x[i1][0] - x[i2][0];
    dely = x[i1][1] - x[i2][1];
    delz = x[i1][2] - x[i2][2];

    rsq = delx * delx + dely * dely + delz * delz;
    r = sqrt(rsq);

    double b = kuhn_length[type];
    double N = chain_monomers[type];

    // Force magnitude (positive = attractive, pulling)
    double fmag = chain_force(r, b, N);

    // fbond = -dU/dr / r (LAMMPS convention: applied as f += delx * fbond)
    // chain_force returns dA/dr which is positive (pulling)
    // so fbond should be negative to create attractive force
    if (r > 0.0)
      fbond = -fmag / r;
    else
      fbond = 0.0;

    if (eflag) ebond = chain_energy(r, b, N);

    // apply force to each of 2 atoms
    if (newton_bond || i1 < nlocal) {
      f[i1][0] += delx * fbond;
      f[i1][1] += dely * fbond;
      f[i1][2] += delz * fbond;
    }

    if (newton_bond || i2 < nlocal) {
      f[i2][0] -= delx * fbond;
      f[i2][1] -= dely * fbond;
      f[i2][2] -= delz * fbond;
    }

    if (evflag) ev_tally(i1, i2, nlocal, newton_bond, ebond, fbond, delx, dely, delz);
  }
}

/* ----------------------------------------------------------------------
   Chain conformational free energy (Langevin model)

   A_conf(lambda) = (N-1) * kT * [-ln(4pi/L^{-1}(lambda) * sinh(L^{-1}(lambda)))
                                  + lambda * L^{-1}(lambda)]

   where lambda = r / ((N-1) * b) is the stretch ratio
   and L^{-1} is the inverse Langevin function

   Returns energy in units of kT (i.e., energy units if using lj units)
------------------------------------------------------------------------- */

double BondLangevin::chain_energy(double r, double b, double N) const
{
  if (N <= 1.0 || b <= 0.0) return 0.0;

  double Nm1 = N - 1.0;
  double L0 = Nm1 * b;    // Contour length
  double lambda = r / L0;

  // Clamp lambda to valid range (0, 1)
  if (lambda <= 0.0) lambda = 1.0e-10;
  if (lambda >= 1.0) lambda = 1.0 - 1.0e-10;

  double Linv = inverse_langevin(lambda);

  // -ln(4*pi / Linv * sinh(Linv)) + lambda * Linv
  // = -ln(4*pi) + ln(Linv) - ln(sinh(Linv)) + lambda * Linv
  // For numerical stability with large Linv:
  // sinh(x) ~ exp(x)/2 for large x, so ln(sinh(x)) ~ x - ln(2)
  double term1;
  if (Linv < 20.0) {
    term1 = -log(4.0 * MY_PI / Linv * sinh(Linv));
  } else {
    // Asymptotic form for large Linv
    term1 = -log(4.0 * MY_PI) + log(Linv) - Linv + log(2.0);
  }
  double term2 = lambda * Linv;

  return Nm1 * (term1 + term2);
}

/* ----------------------------------------------------------------------
   Force from chain conformational energy
   f = dA/dr = (dA/dlambda) * (dlambda/dr) = (dA/dlambda) / L0

   dA/dlambda = (N-1) * kT * L^{-1}(lambda)
   f = dA/dr = L^{-1}(lambda) / b

   Returns force magnitude (positive = attractive/pulling)
------------------------------------------------------------------------- */

double BondLangevin::chain_force(double r, double b, double N) const
{
  if (N <= 1.0 || b <= 0.0) return 0.0;

  double Nm1 = N - 1.0;
  double L0 = Nm1 * b;
  double lambda = r / L0;

  if (lambda <= 0.0) lambda = 1.0e-10;
  if (lambda >= 1.0) lambda = 1.0 - 1.0e-10;

  double Linv = inverse_langevin(lambda);

  // Force = L^{-1}(lambda) / b
  return Linv / b;
}

/* ----------------------------------------------------------------------
   Cohen's Pade approximation for inverse Langevin function
   L^{-1}(x) ~ x * (3 - x^2) / (1 - x^2)

   Valid for 0 < x < 1, with singularity at x = 1
   Maximum relative error ~5% around x = 0.8
------------------------------------------------------------------------- */

double BondLangevin::inverse_langevin(double x) const
{
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0e10;    // Large value near singularity

  double x2 = x * x;
  return x * (3.0 - x2) / (1.0 - x2);
}

/* ---------------------------------------------------------------------- */

void BondLangevin::allocate()
{
  allocated = 1;
  const int np1 = atom->nbondtypes + 1;

  memory->create(kuhn_length, np1, "bond:kuhn_length");
  memory->create(chain_monomers, np1, "bond:chain_monomers");

  memory->create(setflag, np1, "bond:setflag");
  for (int i = 1; i < np1; i++) setflag[i] = 0;
}

/* ----------------------------------------------------------------------
   set coeffs for one or more bond types
   bond_coeff type kuhn_length chain_monomers
------------------------------------------------------------------------- */

void BondLangevin::coeff(int narg, char **arg)
{
  if (narg != 3) error->all(FLERR, "Incorrect args for bond coefficients");
  if (!allocated) allocate();

  int ilo, ihi;
  utils::bounds(FLERR, arg[0], 1, atom->nbondtypes, ilo, ihi, error);

  double b_one = utils::numeric(FLERR, arg[1], false, lmp);
  double N_one = utils::numeric(FLERR, arg[2], false, lmp);

  if (b_one <= 0.0) error->all(FLERR, "Kuhn length must be positive");
  if (N_one <= 1.0) error->all(FLERR, "Chain monomers must be greater than 1");

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    kuhn_length[i] = b_one;
    chain_monomers[i] = N_one;
    setflag[i] = 1;
    count++;
  }

  if (count == 0) error->all(FLERR, "Incorrect args for bond coefficients");
}

/* ----------------------------------------------------------------------
   return an equilibrium bond length
   For Langevin chain, this is approximately sqrt(N) * b (Gaussian limit)
------------------------------------------------------------------------- */

double BondLangevin::equilibrium_distance(int i)
{
  return sqrt(chain_monomers[i]) * kuhn_length[i];
}

/* ----------------------------------------------------------------------
   proc 0 writes out coeffs to restart file
------------------------------------------------------------------------- */

void BondLangevin::write_restart(FILE *fp)
{
  fwrite(&kuhn_length[1], sizeof(double), atom->nbondtypes, fp);
  fwrite(&chain_monomers[1], sizeof(double), atom->nbondtypes, fp);
}

/* ----------------------------------------------------------------------
   proc 0 reads coeffs from restart file, bcasts them
------------------------------------------------------------------------- */

void BondLangevin::read_restart(FILE *fp)
{
  allocate();

  if (comm->me == 0) {
    utils::sfread(FLERR, &kuhn_length[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
    utils::sfread(FLERR, &chain_monomers[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
  }
  MPI_Bcast(&kuhn_length[1], atom->nbondtypes, MPI_DOUBLE, 0, world);
  MPI_Bcast(&chain_monomers[1], atom->nbondtypes, MPI_DOUBLE, 0, world);

  for (int i = 1; i <= atom->nbondtypes; i++) setflag[i] = 1;
}

/* ----------------------------------------------------------------------
   proc 0 writes to data file
------------------------------------------------------------------------- */

void BondLangevin::write_data(FILE *fp)
{
  for (int i = 1; i <= atom->nbondtypes; i++)
    fprintf(fp, "%d %g %g\n", i, kuhn_length[i], chain_monomers[i]);
}

/* ---------------------------------------------------------------------- */

double BondLangevin::single(int type, double rsq, int /*i*/, int /*j*/, double &fforce)
{
  double r = sqrt(rsq);
  double b = kuhn_length[type];
  double N = chain_monomers[type];

  double energy = chain_energy(r, b, N);
  double fmag = chain_force(r, b, N);

  fforce = 0.0;
  if (r > 0.0) fforce = -fmag / r;

  return energy;
}
