# Initialization for hydrogel elastic constants calculation
# Modified from LAMMPS ELASTIC example for hydrogel model

# ============== Deformation Parameters ==============

# Finite deformation size (strain)
# Try several values to verify results do not depend on it
variable up equal 1.0e-6

# Random jiggle to prevent atoms from staying on saddle points
variable atomjiggle equal 1.0e-5

# ============== Units ==============

# LJ units, elastic constants in units of kT/sigma^3
# (equivalent to pressure units in LJ)
units           lj
variable        cfac equal 1.0
variable        cunits string kT/sigma^3

# ============== Minimization Parameters ==============

variable        etol equal 0.0
variable        ftol equal 1.0e-10
variable        maxiter equal 1000
variable        maxeval equal 10000
variable        dmax equal 1.0e-2

# ============== Physical Parameters ==============

# Chain parameters
variable        kuhn equal 1.0              # Kuhn length
variable        N equal 50                  # Monomers per chain
variable        v0 equal 4.0*PI/3.0         # Monomer volume
variable        chi equal 0.5               # Flory-Huggins parameter
variable        coord equal 4               # Coordination (diamond = 4)

# Derived parameters
variable        R0 equal sqrt(${N})*${kuhn} # Equilibrium end-to-end distance

# Lattice parameter for diamond structure
# Diamond nearest neighbor distance = a*sqrt(3)/4 = R0
variable        a_diamond equal ${R0}*4.0/sqrt(3.0)

# In LJ units, the lattice command takes reduced density rho* as argument
# For diamond: rho* = 8 / a^3 where a is the desired lattice constant
variable        rho_star equal 8.0/(${a_diamond}^3)

# Cutoff for density calculation
variable        rc equal 3.0*${R0}

# ============== Create Simulation Box ==============

boundary        p p p
atom_style      bond

# Diamond lattice
# In LJ units, first argument is reduced density rho* = 8/a^3
lattice         diamond ${rho_star}

# Create box with 2x2x2 unit cells for better statistics
# Use prism to allow for shear deformations
region          box prism 0 2.0 0 2.0 0 2.0 0.0 0.0 0.0
create_box      1 box bond/types 1 extra/bond/per/atom 4
create_atoms    1 box

mass            1 1.0
