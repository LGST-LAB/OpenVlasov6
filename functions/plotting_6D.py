# -*- coding: utf-8 -*-
"""
This file conducts the plotting needed for 6D Vlasov simulation, and has a whole
    bunch of modes of operation. This is
    for the journal article "OpenVlasov6: A 3D-3V Fully Kinetic
    Multifluid Vlasov Solver" in Computer Physics Communications, by E. A. Comstock 
    & K. Poulios & A. Romero-Calvo.

@author: Eric A. Comstock

1.5.0-beta.9, Eric A. Comstock, 8-Dec-2026
1.5.0-beta.7, Eric A. Comstock, 23-Nov-2026
1.5.0-beta.3, Eric A. Comstock, 27-Oct-2026
1.3.5-dev.1, Eric A. Comstock, 24-Mar-2026
1.3.4, Eric A. Comstock, 19-Mar-2026
1.3.3, Eric A. Comstock, 17-Mar-2026
1.3.2, Eric A. Comstock, 15-Mar-2026
1.1.0, Eric A. Comstock, 20-Nov-2025
1.0.1, Eric A. Comstock, 14-Oct-2025
1.0.0, Eric A. Comstock, 3-Oct-2025
1.0.0-alpha.4, Eric A. Comstock, 26-Sep-2025
1.0.0-alpha.3, Eric A. Comstock, 2-Sep-2025
1.0.0-alpha.2, Eric A. Comstock, 26-Aug-2025
1.0.0-alpha.1, Eric A. Comstock, 5-Aug-2025
1.0.0-alpha, Eric A. Comstock, 1-Aug-2024
"""

#### Import basic modules ####

import numpy as np              # Used for vector algebra and for getFEM
import matplotlib.pyplot as plt # Used for plotting if requested by the code
import matplotlib.colors as colors
import time
from . import EB_calc
from scipy.interpolate import RegularGridInterpolator

#### Define constants ####

cmap = plt.cm.plasma # Default color map

#### Define functions ####

def rescale_62(X, Y, pDX, pDY, meshfunc, custom_bounds):
    # This function rescales the axes of the plot calling it to match the nonlinear
    #   mesh functionality of OpenVlasov6.
    #
    # Inputs:
    #   stuff   is a list of datasets. Each dataset in this list i should contain
    #       two arrays or lists:
    #           i[0], which is the degrees of freedom from FEA (expressed on the x-axis) 
    #           i[1], which is relative RMS error (expressed on the y-axis)
    #   labels  is a list of strings used in the legend (one label per dataset)
    #
    # Outputs:
    #   newX    is the now-scaled array that is going to go onto the horizontal axis of the plot
    #   newY    is the now-scaled array that is going to go onto the vertical axis of the plot
    
    all_dims        = [0] * 6               # This is the list we will feed to the mesh function - it must be 6D.
    all_dims[pDX]   = X                     # Add X on its dimension
    all_dims[pDY]   = Y                     # Add Y on its dimension
    
    # Create a list of the dimension IDs that are not X or Y using poping from a list.
    dims_remaining  = [0,1,2,3,4,5]
    dims_remaining.pop(max(pDX,pDY))
    dims_remaining.pop(min(pDX,pDY))
    
    for i in dims_remaining:
        all_dims[i] = np.zeros(X.shape)     # Other than the main two, the other
                                            #   dimensions are all averaged to zero by default.
                                            
    all_dims        = np.array(all_dims)    # Convert to 3D array
    all_dims        = meshfunc(all_dims, custom_bounds) # Use the mesh function we were given
    
    # Create the new horizonal and vertical dimension meshes.
    newX            = all_dims[pDX]
    newY            = all_dims[pDY]
    return newX, newY

def plot_conv(stuff, labels):
    # This function plots the results of a convergence for arbitrarily many functions,
    #   as well as the machine error as a separate, dashed line.
    #
    # Inputs:
    #   stuff   is a list of datasets. Each dataset in this list i should contain
    #       two arrays or lists:
    #           i[0], which is the degrees of freedom from FEA (expressed on the x-axis) 
    #           i[1], which is relative RMS error (expressed on the y-axis)
    #   labels  is a list of strings used in the legend (one label per dataset)
    #
    # Outputs:
    #   Plots of the convergence, compared with machine precision
    
    # Generate figure, to add plots to later
    plt.figure(figsize  = (4, 1.8))
    
    # Initialize minimum and maximum values of the degrees of freedom, so that the
    #   minima and maxima for all datasets may be calculated.
    min_x               = 1e6
    max_x               = 1e6
    
    # Main for loop that plots each function and ensures that the minima and maxima
    #   of all datasets combined are calculated
    for i in stuff:
        # Plot the current dataset i
        ax              = plt.loglog(i[0], i[1])
        
        # Remove upper and rightmost lines to make graph simpler
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        
        # If one of the datasets goes below the global minimum dof, adjust the dof
        #   minimum to match it
        if np.min(i[0]) < min_x:
            min_x       = np.min(i[0])
        
        # If one of the datasets goes below the global maximum dof, adjust the dof
        #   maximum to match it
        if np.max(i[0]) > max_x:
            max_x       = np.max(i[0])
    
    # Plot the loglog plot of the machine precision - here defined as the square
    #   root of the machine epsilon since we are using an RMS error mechanism.
    # This is plotted from the global minimum dof to the global maximum dof
    plt.loglog([min_x, max_x], np.sqrt(np.finfo(float).eps) * np.ones((2)), 'r--')
    
    # Add labels to the axes and add a legend to the plots
    plt.xlabel('FEA DoF', labelpad=2)
    plt.ylabel('Relative error (RMS)', labelpad=2)
    plt.legend(labels + ['Machine precision'])
    
    # Save figure as a .pdf file, in such a way that it does not overwrite any others
    plt.savefig('Convergence' + time.strftime("%Y,%m,%d %H,%M,%S", time.gmtime()) + '.pdf', format='pdf', bbox_inches='tight')

def plot2D(X, Y, data, ctext, lpd, cmap = cmap, lvls = 4):
    # This function plots 1 2D filled contour graph
    #   as well as the machine error as a separate, dashed line.
    #
    # Inputs:
    #   X       is the x-coordinates, generated by np.meshgrid as a 2D array
    #   Y       is the y-coordinates, generated by np.meshgrid as a 2D array
    #   data    is the data being plotted, as a 2D array
    #   ctext   are the labels of the contours
    #   lpd     is the pading of the labels
    #   lvls    is number of levels
    #
    # Outputs:
    #   Plots of the convergence, compared with machine precision
    
    # Interpolate the data onto a finer grid for smoother contours
    
    n_interp = 200
    x = X[0, :]
    y = Y[:, 0]
    
    data = np.maximum(data, np.zeros(data.shape))
    interpolator = RegularGridInterpolator(
        (y, x), data, method='linear',
        bounds_error=False, fill_value=None
    )
    # If the data range is small, mess with the maximum density to make the data
    #   in the center of the range
    vmax                    = np.max(data) + np.abs(np.min(data))
    
    # Ensure that the data range goes down to zero
    norm                    = colors.Normalize(vmin=0, vmax=vmax)
    
    x_fine = np.linspace(x.min(), x.max(), n_interp)
    y_fine = np.linspace(y.min(), y.max(), n_interp)
    X, Y = np.meshgrid(x_fine, y_fine)
    
    points = np.stack((Y, X), axis=-1)
    data = interpolator(points)
    
    # This ensures that the colorbar is plotted correctly - a second, modified set
    #   of data is deployed underneath the real data, and the colorbar is adapted
    #   to that data, which has the highest and lowest colorbar values.
    data_modified           = data.copy() # Copy the real data without reference
    data_modified[0,0]      = 0 # ensure that the minimum values are accounted for
    data_modified[-1,-1]    = vmax # ensure that the maximum values are accounted for
    # Plot the modified data and set the colorbar to them
    cf                      = plt.contourf(X, Y, data_modified, levels = lvls, cmap = cmap, norm = norm)
    cbar                    = plt.colorbar() # Plot the colorbar for the modified data
    
    # Set the colorbar labels
    cbar.set_label(ctext, labelpad = lpd)
    
    # Actual plotting the filled contour, on top of the modified data (to cover it up, but not the colorbar)
    plt.contourf(X, Y, data, levels = lvls, cmap = cmap, norm = norm)
    
    # Ensure that the plots are tightly squeezed, to make sure they fit in the paper
    plt.locator_params(tight=True, nbins=6)

def plot6D(grid_x, grid_p, v_x, v_y, density_xy, density_xz, density_yz, density_uv, density_uw, density_vw, meshfunc):
    # This function plots six 2D representations of a 6D space, three corresponding
    #   to each triplet of dimensions. Grid is scaled with a center or near-center of each coordinate.
    #
    # Inputs:
    #   grid_x          is the position grid of the FEM calculation mesh
    #   grid_p          is the momentum grid of the FEM calculation mesh
    #   v_x             is the velocity of the plasma horizontally in km/s
    #   v_y             is the velocity of the plasma vertically in km/s
    #   density__       are the density values for the six plots, in meshgrid form.
    #
    # Outputs:
    #   Plots of the xy, xz, yz, uv, uw, and vw distributions of densities, done
    #       however this function was called
    
    # Create meshgrids for the plotting
    X1_base, X2_base      = np.meshgrid(grid_x, grid_x)
    P1_base, P2_base      = np.meshgrid(grid_p, grid_p)
    custom_bounds = [grid_x, grid_x, grid_x, grid_p, grid_p, grid_p]
    
    plt.figure(figsize  = (3.7, 5.5))# Generate the figure
    plt.subplots_adjust(left = 0.0, right = 1, top = 0.9, bottom = 0.15,
                    wspace = 0.72, hspace = 0.5)# ensure subplots are the right size
    
    # Label pads are negative to ensure that the graph is sufficiently compressed
    #   to fit in the paper
    labelpadx   = -1
    labelpady   = -3

    # Plot x vs y in position-space
    # Edit the functions
    X1, X2 = rescale_62(X1_base, X2_base, 0, 1, meshfunc, custom_bounds)
    plt.subplot(321)
    plot2D(X1, X2, np.transpose(density_xy) / 1e12, 'f ($10^{12} m^{-3}$)', 0)
    plt.xlabel('$x_1$ (m)', labelpad            = labelpadx)
    plt.ylabel('$x_2$ (m)', labelpad            = labelpady)
    
    # Plot x vs z in position-space
    X1, X2 = rescale_62(X1_base, X2_base, 0, 2, meshfunc, custom_bounds)
    plt.subplot(323)
    plot2D(X1, X2, np.transpose(density_xz) / 1e12, 'f ($10^{12} m^{-3}$)', 0)
    plt.xlabel('$x_1$ (m)', labelpad            = labelpadx)
    plt.ylabel('$x_3$ (m)', labelpad            = labelpady)
    
    # Plot y vs z in position-space
    X1, X2 = rescale_62(X1_base, X2_base, 1, 2, meshfunc, custom_bounds)
    plt.subplot(325)
    plot2D(X1, X2, np.transpose(density_yz) / 1e12, 'f ($10^{12} m^{-3}$)', 0)
    plt.xlabel('$x_2$ (m)', labelpad            = labelpadx)
    plt.ylabel('$x_3$ (m)', labelpad            = labelpady)
    
    # Plot u vs v in momentum-space
    P1, P2 = rescale_62(P1_base, P2_base, 3, 4, meshfunc, custom_bounds)
    plt.subplot(322)
    plot2D(P1 + v_x, P2 + v_y, np.transpose(density_uv) / 1e12, 'f ($10^{12} m^{-3}s^3$)', 0)
    plt.xlabel('$p_1/m_i$ (km/s)', labelpad     = labelpadx)
    plt.ylabel('  $p_2/m_i$ (km/s)', labelpad   = labelpady)
    
    # Plot u vs w in momentum-space
    P1, P2 = rescale_62(P1_base, P2_base, 3, 5, meshfunc, custom_bounds)
    plt.subplot(324)
    plot2D(P1 + v_x, P2, np.transpose(density_uw) / 1e12, 'f ($10^{12} m^{-3}s^3$)', 0)
    plt.xlabel('$p_1/m_i$ (km/s)', labelpad     = labelpadx)
    plt.ylabel('  $p_3/m_i$ (km/s)', labelpad   = labelpady)
    
    # Plot v vs w in momentum-space
    P1, P2 = rescale_62(P1_base, P2_base, 4, 5, meshfunc, custom_bounds)
    plt.subplot(326)
    plot2D(P1 + v_y, P2, np.transpose(density_vw) / 1e12, 'f ($10^{12} m^{-3}s^3$)', 0)
    plt.xlabel('$p_2/m_i$ (km/s)', labelpad     = labelpadx)
    plt.ylabel('  $p_3/m_i$ (km/s)', labelpad   = labelpady)
    
    # Save figure as a .pdf file, in such a way that it does not overwrite any others
    plt.savefig('Density_graphs' + time.strftime("%Y,%m,%d %H,%M,%S", time.gmtime()) + '.pdf', format='pdf', bbox_inches='tight')

def plot_avg_density_maps(grid_x, grid_p, density, x_inv, y_inv, z_inv, u_inv, v_inv, w_inv, v_x, v_y, meshfunc):
    # This function plots the results of a 6D FEM method applied to the Vlasov equation.
    #   It generates plots made of the total density within each segment os a 2D
    #   plane, crushing the distribution together instead of slicing it.
    #
    # Inputs:
    #   grid_x          is the position grid of the FEM calculation mesh
    #   grid_p          is the momentum grid of the FEM calculation mesh
    #   density         is the density (particles / (m_NO^3 * m^6 / ms^3)) of the
    #                       plasma generated by the FEM, as a list versus on FEM
    #                       node ID
    #   __inv           are the inverted keys for which FEM node goes to which
    #                       x, y, z, u, v, w position
    #   v_x             is the velocity of the plasma horizontally in km/s
    #   v_y             is the velocity of the plasma vertically in km/s
    #
    # Outputs:
    #   Plots of the xy, xz, yz, uv, uw, and vw distributions of densities, each
    #       integrated over the entire space.
    
    # Extract point numbers and plotting information from the grids and particle density data
    num_points = len(density) # Total number of FEM points to evaluate
    Nx         = len(grid_x) # Number of points in the position grid
    Np         = len(grid_p) # Number of points in the momentum grid
    
    # Initializing graphed outputs as zero numpy arrays for preallocation and easier storage
    density_xy = np.zeros([Nx, Nx])
    density_xz = np.zeros([Nx, Nx])
    density_yz = np.zeros([Nx, Nx])
    density_uv = np.zeros([Np, Np])
    density_uw = np.zeros([Np, Np])
    density_vw = np.zeros([Np, Np])
    
    # Iterate through every FEM point, numerically integrating their densities together
    #   for graphing purposes - here, the points at a 4D slide of 6D space are summed
    #   and then plotted in 2D space.
    for i in range(num_points):
        # Generate graphs in position space, weighting them by the cell hypervolume in the 4 dimensions being crushed together
        xi     = x_inv[i]
        yi     = y_inv[i]
        zi     = z_inv[i]
        ui     = u_inv[i]
        vi     = v_inv[i]
        wi     = w_inv[i]
        density_xy[xi][yi] += (EB_calc.find_element_size(grid_p, Np, ui) * EB_calc.find_element_size(grid_p, Np, vi) * EB_calc.find_element_size(grid_p, Np, wi) * 
                               EB_calc.find_element_size(grid_x, Nx, zi) * 
                               density[i])
        density_xz[xi][zi] += (EB_calc.find_element_size(grid_p, Np, ui) * EB_calc.find_element_size(grid_p, Np, vi) * EB_calc.find_element_size(grid_p, Np, wi) * 
                               EB_calc.find_element_size(grid_x, Nx, yi) * 
                               density[i])
        density_yz[yi][zi] += (EB_calc.find_element_size(grid_p, Np, ui) * EB_calc.find_element_size(grid_p, Np, vi) * EB_calc.find_element_size(grid_p, Np, wi) * 
                               EB_calc.find_element_size(grid_x, Nx, xi) * 
                               density[i])
        
        # Generate graphs in momentum space, weighting them by the cell hypervolume in the 4 dimensions being crushed together
        density_uv[ui][vi] += (EB_calc.find_element_size(grid_p, Np, wi) * 
                               EB_calc.find_element_size(grid_x, Nx, xi) * EB_calc.find_element_size(grid_x, Nx, yi) * EB_calc.find_element_size(grid_x, Nx, zi) * 
                               density[i])
        density_uw[ui][wi] += (EB_calc.find_element_size(grid_p, Np, vi) * 
                               EB_calc.find_element_size(grid_x, Nx, xi) * EB_calc.find_element_size(grid_x, Nx, yi) * EB_calc.find_element_size(grid_x, Nx, zi) * 
                               density[i])
        density_vw[vi][wi] += (EB_calc.find_element_size(grid_p, Np, ui) * 
                               EB_calc.find_element_size(grid_x, Nx, xi) * EB_calc.find_element_size(grid_x, Nx, yi) * EB_calc.find_element_size(grid_x, Nx, zi) * 
                               density[i])
    
    # Call function to actually plot everything
    plot6D(grid_x, grid_p, v_x, v_y, density_xy, density_xz, density_yz, density_uv, density_uw, density_vw, meshfunc)

def plot_slice_density_maps(grid_x, grid_p, density, x_inv, y_inv, z_inv, u_inv, v_inv, w_inv, v_x, v_y, meshfunc):
    # This function plots the results of a 6D FEM method applied to the Vlasov equation.
    #   It generates plots made of the total density within each segment os a 2D
    #   plane, slicing the distribution in position space and crushing it in momentum space
    #   and similarly in momentum space
    #
    # Inputs:
    #   grid_x          is the position grid of the FEM calculation mesh
    #   grid_p          is the momentum grid of the FEM calculation mesh
    #   density         is the density (particles / (m_NO^3 * m^6 / ms^3)) of the
    #                       plasma generated by the FEM, as a list versus on FEM
    #                       node ID
    #   __inv           are the inverted keys for which FEM node goes to which
    #                       x, y, z, u, v, w position
    #   v_x             is the velocity of the plasma horizontally in km/s
    #   v_y             is the velocity of the plasma vertically in km/s
    #   meshfunc        is the function applied to distort the mesh
    #
    # Outputs:
    #   Plots of the xy, xz, yz, uv, uw, and vw distributions of densities, sliced
    #       in position and velocity
    
    # Extract point numbers and plotting information from the grids and particle density data
    num_points = len(density) # Total number of FEM points to evaluate
    Nx         = len(grid_x) # Number of points in the position grid
    Np         = len(grid_p) # Number of points in the momentum grid
    
    xms        = (Nx - 1) // 2 # x-momentum slice - midway in the position coordinates
    pms        = (Np - 1) // 2 # p-momentum slice - midway in the momentum coordinates
    
    # Initializing graphed outputs as zero numpy arrays for preallocation and easier storage
    density_xy = np.zeros([Nx, Nx])
    density_xz = np.zeros([Nx, Nx])
    density_yz = np.zeros([Nx, Nx])
    density_uv = np.zeros([Np, Np])
    density_uw = np.zeros([Np, Np])
    density_vw = np.zeros([Np, Np])
    
    # Iterate through every FEM point, slicing and integrating their densities together
    #   for graphing purposes.
    for i in range(num_points):
        # Generate graphs in position space, weighting them by the cell hypervolume in the 3 dimensions being crushed together
        #   but not the one sliced through
        ui     = u_inv[i]
        vi     = v_inv[i]
        wi     = w_inv[i]
        xi     = x_inv[i]
        yi     = y_inv[i]
        zi     = z_inv[i]
        if zi == xms: density_xy[xi][yi] += (EB_calc.find_element_size(grid_p, Np, ui) * EB_calc.find_element_size(grid_p, Np, vi) * EB_calc.find_element_size(grid_p, Np, wi) * 
                                             density[i])
        if yi == xms: density_xz[xi][zi] += (EB_calc.find_element_size(grid_p, Np, ui) * EB_calc.find_element_size(grid_p, Np, vi) * EB_calc.find_element_size(grid_p, Np, wi) * 
                                             density[i])
        if xi == xms: density_yz[yi][zi] += (EB_calc.find_element_size(grid_p, Np, ui) * EB_calc.find_element_size(grid_p, Np, vi) * EB_calc.find_element_size(grid_p, Np, wi) * 
                                             density[i])
        
        # Generate graphs in momentum space, weighting them by the cell hypervolume in the 3 dimensions being crushed together
        #   but not the one sliced through
        if wi == pms: density_uv[ui][vi] += (EB_calc.find_element_size(grid_x, Nx, xi) * EB_calc.find_element_size(grid_x, Nx, yi) * EB_calc.find_element_size(grid_x, Nx, zi) * 
                                             density[i])
        if vi == pms: density_uw[ui][wi] += (EB_calc.find_element_size(grid_x, Nx, xi) * EB_calc.find_element_size(grid_x, Nx, yi) * EB_calc.find_element_size(grid_x, Nx, zi) * 
                                             density[i])
        if ui == pms: density_vw[vi][wi] += (EB_calc.find_element_size(grid_x, Nx, xi) * EB_calc.find_element_size(grid_x, Nx, yi) * EB_calc.find_element_size(grid_x, Nx, zi) * 
                                             density[i])
    
    # Call function to actually plot everything
    plot6D(grid_x, grid_p, v_x, v_y, density_xy, density_xz, density_yz, density_uv, density_uw, density_vw, meshfunc)
'''
def plots_default(result_arrays, params, grids):
    density, x, y, z, u, v, w = result_arrays
    #### Density extraction as a function of position and momentum ####
    x_uniq, x_inv   = np.unique(x, return_inverse = True)
    y_uniq, y_inv   = np.unique(y, return_inverse = True)
    z_uniq, z_inv   = np.unique(z, return_inverse = True)
    u_uniq, u_inv   = np.unique(u, return_inverse = True)
    v_uniq, v_inv   = np.unique(v, return_inverse = True)
    w_uniq, w_inv   = np.unique(w, return_inverse = True)
    #### Plotting ####
    plot_slice_density_maps(grids[0], grids[1], density, x_inv, y_inv, z_inv, u_inv, v_inv, w_inv, params['v_x'], params['v_y'], params['grid_edit_function'])
'''
def plots_default(result_arrays, params, grids):
    # This function extracts the density distribution across position and momentum
    # space and generates the default density slice plots using the provided parameters
    # and grids.
    #
    # Inputs:
    #   result_arrays   is a list containing the density, position coordinates (x, y, z),
    #                   and momentum coordinates (u, v, w) for every FEM grid point
    #   params          is a dictionary containing simulation parameters, including the
    #                   velocity components and grid editing function
    #   grids           is a tuple containing the position and momentum grids
    #
    # Outputs:
    #   None            generates density slice plots using plot_slice_density_maps

    density, x, y, z, u, v, w = result_arrays

    #### Density extraction as a function of position and momentum ####

    # Get unique coordinate values and their corresponding inverse indices
    #   for reconstructing the multidimensional density distribution
    x_uniq, x_inv   = np.unique(x, return_inverse = True)
    y_uniq, y_inv   = np.unique(y, return_inverse = True)
    z_uniq, z_inv   = np.unique(z, return_inverse = True)
    u_uniq, u_inv   = np.unique(u, return_inverse = True)
    v_uniq, v_inv   = np.unique(v, return_inverse = True)
    w_uniq, w_inv   = np.unique(w, return_inverse = True)

    #### Plotting ####

    # Generate the default density slice maps using the position and momentum grids,
    #   density distribution, coordinate indices, and user-defined plotting parameters
    plot_slice_density_maps(grids[0], grids[1], density, x_inv, y_inv, z_inv, u_inv, v_inv, w_inv, params['v_x'], params['v_y'], params['grid_edit_function'])
    
def plot_species_slice_density_maps(result_array_lists, params, grids):
    # This function plots the spatial density distributions of electrons and ions
    #   from a 6D Vlasov simulation. It generates six 2D plots, arranged in a
    #   horizontal 2x3 grid, with the electron distributions on the top row and
    #   the ion distributions on the bottom row.
    #
    # Inputs:
    #   result_array_lists  is a list containing two sets of simulation results:
    #                           result_array_lists[0] contains the electron data
    #                           result_array_lists[1] contains the ion data
    #                       Each set contains the arrays:
    #                           density, x, y, z, u, v, w
    #   grids               contains the position and momentum grids
    #   params              contains the simulation parameters, including
    #                       'grid_edit_function' for nonlinear mesh transformation
    #
    # Outputs:
    #   A figure containing the xy, xz, and yz spatial density slices for both
    #       electrons and ions, with density expressed in m^-3.

    # Extract plotting information from the grids and simulation parameters
    grid_x       = grids[0]
    grid_p       = grids[1]
    meshfunc     = params['grid_edit_function']

    # Extract point numbers and plotting information from the position grid
    Nx           = len(grid_x)  # Number of points in the position grid
    Np           = len(grid_p)  # Number of points in the momentum grid

    xms          = (Nx - 1) // 2  # Central position index for slicing

    # Create meshgrids for the plotting
    X1_base, X2_base = np.meshgrid(grid_x, grid_x)
    custom_bounds = [grid_x, grid_x, grid_x, grid_p, grid_p, grid_p]

    # Generate the figure, with three spatial projections per species
    plt.figure(figsize=(7, 3.5))
    plt.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0, wspace=0.55, hspace=0.35)

    # Label pads are negative to ensure that the graphs fit in the figure
    labelpadx = -1
    labelpady = -3

    # Iterate through electrons and ions
    for species_index, species_name in enumerate([r'$\rho_e$', r'$\rho_i$']):
        
        if species_name == r'$\rho_e$':
            cmap = 'PuBuGn'
        else:
            cmap = 'plasma_r'

        # Extract the density and coordinate arrays for the current species
        density, x, y, z, u, v, w = result_array_lists[1 - species_index]

        # Generate inverse indices for each coordinate
        x_uniq, x_inv = np.unique(x, return_inverse=True)
        y_uniq, y_inv = np.unique(y, return_inverse=True)
        z_uniq, z_inv = np.unique(z, return_inverse=True)
        u_uniq, u_inv = np.unique(u, return_inverse=True)
        v_uniq, v_inv = np.unique(v, return_inverse=True)
        w_uniq, w_inv = np.unique(w, return_inverse=True)

        # Initialize graphed outputs as zero numpy arrays for storage
        density_xy = np.zeros([Nx, Nx])
        density_xz = np.zeros([Nx, Nx])
        density_yz = np.zeros([Nx, Nx])

        # Iterate through every FEM point, integrating over momentum space
        #   while retaining a central slice in the third spatial dimension
        for i in range(len(density)):

            # Extract the inverse indices for the current FEM point
            xi = x_inv[i]
            yi = y_inv[i]
            zi = z_inv[i]
            ui = u_inv[i]
            vi = v_inv[i]
            wi = w_inv[i]

            # Integrate over momentum space to generate the xy density slice
            if zi == xms:
                density_xy[xi][yi] += (
                    EB_calc.find_element_size(grid_p, Np, ui) *
                    EB_calc.find_element_size(grid_p, Np, vi) *
                    EB_calc.find_element_size(grid_p, Np, wi) *
                    density[i]
                )

            # Integrate over momentum space to generate the xz density slice
            if yi == xms:
                density_xz[xi][zi] += (
                    EB_calc.find_element_size(grid_p, Np, ui) *
                    EB_calc.find_element_size(grid_p, Np, vi) *
                    EB_calc.find_element_size(grid_p, Np, wi) *
                    density[i]
                )

            # Integrate over momentum space to generate the yz density slice
            if xi == xms:
                density_yz[yi][zi] += (
                    EB_calc.find_element_size(grid_p, Np, ui) *
                    EB_calc.find_element_size(grid_p, Np, vi) *
                    EB_calc.find_element_size(grid_p, Np, wi) *
                    density[i]
                )

        # Rescale the plotting meshes to match the nonlinear simulation mesh
        X_xy, Y_xy = rescale_62(
            X1_base, X2_base, 0, 1, meshfunc, custom_bounds
        )
        X_xz, Z_xz = rescale_62(
            X1_base, X2_base, 0, 2, meshfunc, custom_bounds
        )
        Y_yz, Z_yz = rescale_62(
            X1_base, X2_base, 1, 2, meshfunc, custom_bounds
        )

        # Determine the subplot positions for the current species
        subplot_start = species_index * 3
        
        lvls = 8

        # Plot x vs y in position space
        plt.subplot(2, 3, subplot_start + 1)
        plot2D(X_xy, Y_xy, np.transpose(density_xy)/1e12, species_name + '($10^{12} m^{-3}$)', 0, cmap = cmap, lvls = lvls)
        plt.xlabel('$x_1$ (m)', labelpad=labelpadx)
        plt.ylabel('$x_2$ (m)', labelpad=labelpady)

        # Plot x vs z in position space
        plt.subplot(2, 3, subplot_start + 2)
        plot2D(X_xy, Y_xy, np.transpose(density_xz)/1e12, species_name + '($10^{12} m^{-3}$)', 0, cmap = cmap, lvls = lvls)
        plt.xlabel('$x_1$ (m)', labelpad=labelpadx)
        plt.ylabel('$x_3$ (m)', labelpad=labelpady)

        # Plot y vs z in position space
        plt.subplot(2, 3, subplot_start + 3)
        plot2D(X_xy, Y_xy, np.transpose(density_yz)/1e12, species_name + '($10^{12} m^{-3}$)', 0, cmap = cmap, lvls = lvls)
        plt.xlabel('$x_2$ (m)', labelpad=labelpadx)
        plt.ylabel('$x_3$ (m)', labelpad=labelpady)

    # Save figure as a PDF file, in such a way that it does not overwrite others
    plt.savefig(
        'Species_density_graphs' +
        time.strftime("%Y,%m,%d %H,%M,%S", time.gmtime()) +
        '.pdf',
        format='pdf',
        bbox_inches='tight'
    )