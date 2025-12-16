# Potential definition for hydrogel elastic constants calculation

# ============== Pair Style ==============

# Flory-Huggins embedding potential (density-dependent repulsion)
pair_style      hydrogel ${rc} lucy
pair_coeff      * * ${N} ${v0} ${chi} ${coord}

# ============== Bond Style ==============

# Langevin chain bond potential
bond_style      langevin
bond_coeff      1 ${kuhn} ${N}

# ============== Create Bonds ==============

special_bonds   lj 0.0 1.0 1.0
# Create bonds between nearest neighbors in diamond structure
variable        bond_lo equal 0.9*${R0}
variable        bond_hi equal 1.1*${R0}
create_bonds    many all all 1 ${bond_lo} ${bond_hi}

# ============== Special Bonds ==============

# Include bonded pairs in neighbor list for density calculation
# This is required for correct Flory-Huggins embedding energy
# NOTE: Must be set AFTER create_bonds (which requires weights = 0)
special_bonds   lj 1.0 1.0 1.0

# ============== Neighbor Settings ==============

neighbor        2.0 bin
neigh_modify    every 1 delay 0 check yes
