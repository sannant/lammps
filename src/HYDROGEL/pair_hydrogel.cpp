// clang-format off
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

   Pair style for coarse-grained hydrogel simulations implementing the
   Flory-Huggins mixing free energy as an EAM-like embedding term.

   The local crosslinker density is estimated using a Lucy weight function.
   This pair style should be combined with bond_style langevin for the
   chain conformational energy.

   Reference: Sanner, Maurya, Kammer, Pastewka (2025)
------------------------------------------------------------------------- */

#include "pair_hydrogel.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

static constexpr double MY_PI = 3.14159265358979323846;

/* ---------------------------------------------------------------------- */

PairHydrogel::PairHydrogel(LAMMPS *lmp) : Pair(lmp)
{
  restartinfo = 0;
  manybody_flag = 1;
  single_enable = 0;    // No pair energy for single() - it's all embedding

  nmax = 0;
  rho = nullptr;
  fp = nullptr;

  cut = nullptr;
  chain_monomers = nullptr;
  monomer_volume = nullptr;
  flory_chi = nullptr;
  coordination = nullptr;
  w0 = nullptr;

  // Default weight function: Lucy 3D
  weight_function_type = 0;

  // Set comm size needed by this Pair (like EAM)
  comm_forward = 1;
  comm_reverse = 1;
}

/* ---------------------------------------------------------------------- */

PairHydrogel::~PairHydrogel()
{
  if (copymode) return;

  memory->destroy(rho);
  memory->destroy(fp);

  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(cut);
    memory->destroy(chain_monomers);
    memory->destroy(monomer_volume);
    memory->destroy(flory_chi);
    memory->destroy(coordination);
    memory->destroy(w0);
  }
}

/* ---------------------------------------------------------------------- */

void PairHydrogel::compute(int eflag, int vflag)
{
  int i, j, ii, jj, inum, jnum, itype, jtype;
  double xtmp, ytmp, ztmp, delx, dely, delz, fpair;
  double rsq, r, rhoip, rhojp;
  int *ilist, *jlist, *numneigh, **firstneigh;

  ev_init(eflag, vflag);

  // Grow per-atom arrays if necessary
  if (atom->nmax > nmax) {
    memory->destroy(rho);
    memory->destroy(fp);
    nmax = atom->nmax;
    memory->create(rho, nmax, "pair:rho");
    memory->create(fp, nmax, "pair:fp");
  }

  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int nall = nlocal + atom->nghost;
  int newton_pair = force->newton_pair;

  inum = list->inum;
  ilist = list->ilist;
  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  // Zero out density
  if (newton_pair) {
    for (i = 0; i < nall; i++) rho[i] = 0.0;
  } else {
    for (i = 0; i < nlocal; i++) rho[i] = 0.0;
  }

  // First loop: compute density rho at each atom
  // rho_i = sum_j W(r_ij)
  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    xtmp = x[i][0];
    ytmp = x[i][1];
    ztmp = x[i][2];
    itype = type[i];
    jlist = firstneigh[i];
    jnum = numneigh[i];

    for (jj = 0; jj < jnum; jj++) {
      j = jlist[jj];
      j &= NEIGHMASK;

      delx = xtmp - x[j][0];
      dely = ytmp - x[j][1];
      delz = ztmp - x[j][2];
      rsq = delx * delx + dely * dely + delz * delz;
      jtype = type[j];

      if (rsq < cutsq[itype][jtype]) {
        r = sqrt(rsq);
        double rc = cut[itype][jtype];
        double wij = weight_function(r, rc);

        rho[i] += wij;
        if (newton_pair || j < nlocal) {
          rho[j] += wij;
        }
      }
    }
  }

  // Communicate and sum densities
  if (newton_pair) comm->reverse_comm(this);

  // Second loop: compute embedding energy derivative fp = dF/drho
  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    itype = type[i];

    // Use type-dependent parameters (use diagonal for embedding)
    double v0 = monomer_volume[itype][itype];
    double N = chain_monomers[itype][itype];
    double chi = flory_chi[itype][itype];
    double coord = coordination[itype][itype];
    double w0_val = w0[itype][itype];

    fp[i] = embedding_derivative(rho[i], w0_val, v0, N, chi, coord);

    if (eflag) {
      double phi = embedding_energy(rho[i], w0_val, v0, N, chi, coord);
      if (eflag_global) eng_vdwl += phi;
      if (eflag_atom) eatom[i] += phi;
    }
  }

  // Communicate embedding derivative
  comm->forward_comm(this);

  // Third loop: compute forces from embedding term
  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    xtmp = x[i][0];
    ytmp = x[i][1];
    ztmp = x[i][2];
    itype = type[i];
    jlist = firstneigh[i];
    jnum = numneigh[i];

    for (jj = 0; jj < jnum; jj++) {
      j = jlist[jj];
      j &= NEIGHMASK;

      delx = xtmp - x[j][0];
      dely = ytmp - x[j][1];
      delz = ztmp - x[j][2];
      rsq = delx * delx + dely * dely + delz * delz;
      jtype = type[j];

      if (rsq < cutsq[itype][jtype]) {
        r = sqrt(rsq);
        double rc = cut[itype][jtype];
        double recip = 1.0 / r;

        // Embedding force contribution: F_i += -dF/drho * dW/dr * r_hat
        // psip = fp[i] * drho_j/dr + fp[j] * drho_i/dr
        double dwdr = weight_function_derivative(r, rc);
        rhoip = dwdr;    // d(rho at j due to i)/dr
        rhojp = dwdr;    // d(rho at i due to j)/dr

        // Force from embedding term only
        double psip = fp[i] * rhojp + fp[j] * rhoip;
        fpair = -psip * recip;

        f[i][0] += delx * fpair;
        f[i][1] += dely * fpair;
        f[i][2] += delz * fpair;
        if (newton_pair || j < nlocal) {
          f[j][0] -= delx * fpair;
          f[j][1] -= dely * fpair;
          f[j][2] -= delz * fpair;
        }

        // No pair energy - all energy is in the embedding term
        if (evflag) ev_tally(i, j, nlocal, newton_pair, 0.0, 0.0, fpair, delx, dely, delz);
      }
    }
  }

  if (vflag_fdotr) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   Lucy weight function normalized to integrate to 1 over 3D space
   W(r) = (105 / 16 pi rc^3) * (1 + 3r/rc) * (1 - r/rc)^3  for r < rc
        = 0                                                 for r >= rc
------------------------------------------------------------------------- */

double PairHydrogel::weight_function_lucy3d(double r, double rc) const
{
  if (r >= rc) return 0.0;

  double x = r / rc;
  double omx = 1.0 - x;
  double omx3 = omx * omx * omx;

  // Lucy function: 105/(16*pi*rc^3) * (1 + 3x) * (1-x)^3
  double prefactor = 105.0 / (16.0 * MY_PI * rc * rc * rc);
  return prefactor * (1.0 + 3.0 * x) * omx3;
}

/* ----------------------------------------------------------------------
   Derivative of Lucy weight function with respect to r
   dW/dr = (105 / 16 pi rc^3) * d/dr[(1 + 3r/rc)(1 - r/rc)^3]
------------------------------------------------------------------------- */

double PairHydrogel::weight_function_lucy3d_derivative(double r, double rc) const
{
  if (r >= rc) return 0.0;

  double x = r / rc;
  double omx = 1.0 - x;
  double omx2 = omx * omx;

  // d/dr[(1 + 3x)(1-x)^3] = 3/rc * (1-x)^3 + (1 + 3x) * 3 * (1-x)^2 * (-1/rc)
  //                       = (3/rc) * (1-x)^2 * [(1-x) - (1 + 3x)]
  //                       = (3/rc) * (1-x)^2 * [-4x]
  //                       = -12x/rc * (1-x)^2
  double prefactor = 105.0 / (16.0 * MY_PI * rc * rc * rc);
  return prefactor * (-12.0 * x / rc) * omx2;
}

/* ----------------------------------------------------------------------
   Lucy weight function normalized to integrate to 1 over 2D space
   W(r) = (5 / pi rc^2) * (1 + 3r/rc) * (1 - r/rc)^3  for r < rc
        = 0                                           for r >= rc
------------------------------------------------------------------------- */

double PairHydrogel::weight_function_lucy2d(double r, double rc) const
{
  if (r >= rc) return 0.0;

  double x = r / rc;
  double omx = 1.0 - x;
  double omx3 = omx * omx * omx;

  // Lucy function: 5/(pi*rc^2) * (1 + 3x) * (1-x)^3
  double prefactor = 5.0 / (MY_PI * rc * rc);
  return prefactor * (1.0 + 3.0 * x) * omx3;
}

/* ----------------------------------------------------------------------
   Derivative of Lucy weight function (2D) with respect to r
   dW/dr = (5 / pi rc^2) * d/dr[(1 + 3r/rc)(1 - r/rc)^3]
------------------------------------------------------------------------- */

double PairHydrogel::weight_function_lucy2d_derivative(double r, double rc) const
{
  if (r >= rc) return 0.0;

  double x = r / rc;
  double omx = 1.0 - x;
  double omx2 = omx * omx;

  // d/dr[(1 + 3x)(1-x)^3] = -12x/rc * (1-x)^2
  double prefactor = 5.0 / (MY_PI * rc * rc);
  return prefactor * (-12.0 * x / rc) * omx2;
}

/* ----------------------------------------------------------------------
   Flory-Huggins mixing free energy per crosslinker (embedding function)

   Parameters:
   - rho_val: local density from EAM sum (excluding self)
   - w0_val: weight function at r=0 (self contribution)
   - v0: monomer volume
   - N: monomers per chain
   - chi: Flory-Huggins parameter
   - coord: coordination number

   The total crosslink density is n = w0 + rho
   Volume fraction phi = (n * coord/2 * N * v0)
------------------------------------------------------------------------- */

double PairHydrogel::embedding_energy(double rho_val, double w0_val, double v0, double N,
                                      double chi, double coord) const
{
  // Total crosslink density including self
  double n = w0_val + rho_val;
  if (n <= 0.0) return 0.0;

  // Number of chains per unit volume
  double nu = n * coord / 2.0;

  // Volume of a chain
  double vchain = v0 * N;

  // Polymer volume fraction
  double phi = nu * vchain;

  // Clamp phi to avoid log of zero or negative
  if (phi <= 0.0) phi = 1.0e-10;
  if (phi >= 1.0) phi = 1.0 - 1.0e-10;

  // Volume per crosslinker
  double vi = 1.0 / n;

  // Flory-Huggins free energy per volume (in units of kT):
  // a_mix = (1/vchain) * phi * ln(phi) + (1/v0) * (1-phi) * ln(1-phi)
  //       + (chi/v0) * phi * (1-phi)
  double a_mix = (1.0 / vchain) * phi * log(phi)
               + (1.0 / v0) * (1.0 - phi) * log(1.0 - phi)
               + (chi / v0) * phi * (1.0 - phi);

  // Free energy per crosslinker
  return a_mix * vi;
}

/* ----------------------------------------------------------------------
   Derivative of embedding energy with respect to rho
   dF/drho where F = a_mix * vi
------------------------------------------------------------------------- */

double PairHydrogel::embedding_derivative(double rho_val, double w0_val, double v0, double N,
                                          double chi, double coord) const
{
  // Total crosslink density including self
  double n = w0_val + rho_val;
  if (n <= 0.0) return 0.0;

  // Number of chains per unit volume
  double nu = n * coord / 2.0;

  // Volume of a chain
  double vchain = v0 * N;

  // Polymer volume fraction
  double phi = nu * vchain;

  // Clamp phi to avoid log of zero or negative
  if (phi <= 0.0) phi = 1.0e-10;
  if (phi >= 1.0) phi = 1.0 - 1.0e-10;

  // Volume per crosslinker
  double vi = 1.0 / n;

  // Flory-Huggins free energy per volume (in units of kT):
  double a_mix = ((1.0 / vchain) * (log(phi) + 1 )
               - (1.0 / v0) *( log(1.0 - phi) + 1)
               + (chi / v0) * (1.0 - 2.0 * phi)) * coord / 2 * vchain;

  // Free energy per crosslinker
  return a_mix * vi;
}

/* ----------------------------------------------------------------------
   global settings
   pair_style hydrogel cutoff [lucy3d|lucy2d]
------------------------------------------------------------------------- */

void PairHydrogel::settings(int narg, char **arg)
{
  if (narg < 1) error->all(FLERR, "Illegal pair_style hydrogel command");

  cut_global = utils::numeric(FLERR, arg[0], false, lmp);

  // Optional weight function type
  weight_function_type = 0;    // Default: Lucy 3D
  if (narg > 1) {
    if (strcmp(arg[1], "lucy3d") == 0 || strcmp(arg[1], "lucy") == 0) {
      weight_function_type = 0;
    } else if (strcmp(arg[1], "lucy2d") == 0) {
      weight_function_type = 1;
    } else {
      error->all(FLERR, "Unknown weight function type for pair_style hydrogel");
    }
  }

  // Reset cutoffs if already allocated
  if (allocated) {
    for (int i = 1; i <= atom->ntypes; i++)
      for (int j = i; j <= atom->ntypes; j++)
        cut[i][j] = cut_global;
  }
}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
   pair_coeff I J chain_monomers monomer_volume flory_chi coordination [cutoff]
------------------------------------------------------------------------- */

void PairHydrogel::coeff(int narg, char **arg)
{
  if (narg < 6 || narg > 7)
    error->all(FLERR, "Incorrect args for pair coefficients");

  if (!allocated) allocate();

  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);

  double monomers_one = utils::numeric(FLERR, arg[2], false, lmp);
  double volume_one = utils::numeric(FLERR, arg[3], false, lmp);
  double chi_one = utils::numeric(FLERR, arg[4], false, lmp);
  double coord_one = utils::numeric(FLERR, arg[5], false, lmp);

  double cut_one = cut_global;
  if (narg == 7) cut_one = utils::numeric(FLERR, arg[6], false, lmp);

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo, i); j <= jhi; j++) {
      chain_monomers[i][j] = monomers_one;
      monomer_volume[i][j] = volume_one;
      flory_chi[i][j] = chi_one;
      coordination[i][j] = coord_one;
      cut[i][j] = cut_one;
      setflag[i][j] = 1;
      count++;
    }
  }

  if (count == 0) error->all(FLERR, "Incorrect args for pair coefficients");
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairHydrogel::init_style()
{
  neighbor->add_request(this, NeighConst::REQ_DEFAULT);
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairHydrogel::init_one(int i, int j)
{
  if (setflag[i][j] == 0) error->all(FLERR, "All pair coeffs are not set");

  // Mirror parameters to j,i
  chain_monomers[j][i] = chain_monomers[i][j];
  monomer_volume[j][i] = monomer_volume[i][j];
  flory_chi[j][i] = flory_chi[i][j];
  coordination[j][i] = coordination[i][j];
  cut[j][i] = cut[i][j];

  // Precompute w0 for embedding
  w0[i][j] = weight_function(0.0, cut[i][j]);
  w0[j][i] = w0[i][j];

  return cut[i][j];
}

/* ---------------------------------------------------------------------- */

void PairHydrogel::allocate()
{
  allocated = 1;
  int n = atom->ntypes + 1;

  memory->create(setflag, n, n, "pair:setflag");
  for (int i = 1; i < n; i++)
    for (int j = i; j < n; j++)
      setflag[i][j] = 0;

  memory->create(cutsq, n, n, "pair:cutsq");
  memory->create(cut, n, n, "pair:cut");
  memory->create(chain_monomers, n, n, "pair:chain_monomers");
  memory->create(monomer_volume, n, n, "pair:monomer_volume");
  memory->create(flory_chi, n, n, "pair:flory_chi");
  memory->create(coordination, n, n, "pair:coordination");
  memory->create(w0, n, n, "pair:w0");
}

/* ---------------------------------------------------------------------- */

int PairHydrogel::pack_forward_comm(int n, int *list, double *buf,
                                    int /*pbc_flag*/, int * /*pbc*/)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    buf[m++] = fp[list[i]];
  }
  return m;
}

/* ---------------------------------------------------------------------- */

void PairHydrogel::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  int last = first + n;
  for (int i = first; i < last; i++) {
    fp[i] = buf[m++];
  }
}

/* ---------------------------------------------------------------------- */

int PairHydrogel::pack_reverse_comm(int n, int first, double *buf)
{
  int m = 0;
  int last = first + n;
  for (int i = first; i < last; i++) {
    buf[m++] = rho[i];
  }
  return m;
}

/* ---------------------------------------------------------------------- */

void PairHydrogel::unpack_reverse_comm(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    rho[list[i]] += buf[m++];
  }
}

/* ----------------------------------------------------------------------
   memory usage of local atom-based arrays
------------------------------------------------------------------------- */

double PairHydrogel::memory_usage()
{
  double bytes = (double)2 * nmax * sizeof(double);
  return bytes;
}
