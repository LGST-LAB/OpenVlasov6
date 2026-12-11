# -*- coding: utf-8 -*-
"""
This file is the main file needed for OpenVlasov6. Call other functions from here.
    This file is described in the journal article "OpenVlasov6: A 3D-3V Fully Kinetic
    Multifluid Vlasov Solver" in Computer Physics Communications, by E. A. Comstock 
    & K. Poulios & A. Romero-Calvo.
To run the code under set parameters, modify the part of the code that says "Modify this part!"

@author: Eric A. Comstock

1.5.0-beta.9, Eric A. Comstock, 8-Dec-2026
1.5.0-beta.8, Eric A. Comstock, 7-Dec-2026
1.5.0-beta.7, Eric A. Comstock, 23-Nov-2026
1.5.0-beta.6, Eric A. Comstock, 5-Nov-2026
1.5.0-beta.5, Eric A. Comstock, 3-Nov-2026
1.5.0-beta.4, Eric A. Comstock, 2-Nov-2026
1.5.0-beta.3, Eric A. Comstock, 27-Oct-2026
1.5.0-beta.2, Eric A. Comstock, 23-Oct-2026
1.5.0-beta.1, Eric A. Comstock, 17-Sep-2026
1.4.2, Eric A. Comstock, 11-May-2026
1.4.1, Eric A. Comstock, 10-May-2026
1.4.0, Eric A. Comstock, 30-Apr-2026
1.4.0-rc.2, Eric A. Comstock, 23-Apr-2026
1.4.0-rc.1, Eric A. Comstock, 17-Apr-2026
1.4.0-hex.4, Eric A. Comstock, 16-Apr-2026
1.4.0-hex.3, Eric A. Comstock, 13-Apr-2026
1.4.0-hex.2, Eric A. Comstock, 12-Apr-2026
1.4.0-hex.1, Konstantinos Poulios, 9-Apr-2026
1.4.0-dev.1, Eric A. Comstock, 9-Apr-2026
1.3.5-dev.1, Eric A. Comstock, 24-Mar-2026
1.3.4, Eric A. Comstock, 19-Mar-2026
1.3.3, Eric A. Comstock, 17-Mar-2026
1.3.2, Eric A. Comstock, 15-Mar-2026
1.3.1, Eric A. Comstock, 13-Mar-2026
1.3.0, Eric A. Comstock, 10-Mar-2026
1.2.3, Eric A. Comstock, 9-Mar-2026
1.2.2, Eric A. Comstock, 23-Feb-2026
1.2.1, Eric A. Comstock, 10-Feb-2026
1.2.0, Eric A. Comstock, 3-Feb-2026
1.1.0, Eric A. Comstock, 20-Nov-2025
1.0.1, Eric A. Comstock, 14-Oct-2025
1.0.0, Eric A. Comstock, 3-Oct-2025
Pre-1.0.0, Vlasov_testing_code_6D was used as the main file.
"""

#### Import basic modules ####

import numpy as np                              # Used for vector algebra

#### Import other files ####

from functions import plotting_6D               # For plotting slices of the 6D space
from functions import params_generator          # To pre-generate sets of parameters to run for simulations
from functions import EB_calc                   # For EM field calculations, if nessesary
from functions import Vlasov_testing_code_6D    # Base of the code
from functions import utils                     # general utility functions

#### Running code with specifics - Modify this part! ####

grids  = Vlasov_testing_code_6D.make_grids_sinh(3, 3, 5, 7, 0.2, 1.5)

mag_mass_kg = 10

params = params_generator.generate_Earth_params(18e-6, [0, 0, mag_mass_kg*1e-3*1.48/7.8], [0, 1e-10 * 1000 * 8.8541878188e-12 * 0.05 / np.log(20), 0], -7.8, 0, 1e6, 1.5, grids)

fluids  = [[1, 1/1800/30], [1, -1]] # NO+ and electrons

force, stability, params, result_array_list = Vlasov_testing_code_6D.iterateEB_until_result(params, grids, fluids, True, rmserrormax=0.01)

plotting_6D.plot_species_slice_density_maps(result_array_list, params, grids)

#### Shelving all data for potential later use ####

utils.save_everything()
