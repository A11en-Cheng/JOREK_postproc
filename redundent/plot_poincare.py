"""
Script for reading and plotting the output from diagnostics/poincare.f90
"""
import numpy as np
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import os
import argparse

# Read data from HDF5 file
#
# Returned fields:
# r       : R-coordinate
# z       : z-coordinate
# phi     : Toroidal angle [rad]
# psi     : Normalized psi
# iprt    : Marker ID this data point correspond to (1,...,Nmrk)
# iplane  : Poincare plane this data point correspond to (default is phi-tor plane = 1 and Rz-plane = 2 )
# mil     : Mileage, i.e., the distance [m] marker has travelled up to that point
# clength : Connection length at each point or NaN if marker was not lost
#
# To get indices of all points for marker i at plane j, use:
# idx = np.logical_and.reduce([iprt == i, iplane == j])
def read(fn):
    with h5py.File(fn, "r") as f:
        r      = f["r"][:]
        z      = f["z"][:]
        phi    = f["phi"][:]
        psi    = f["psi"][:]
        iprt   = f["iprt"][:]
        iplane = f["pncrid"][:]
        dist   = f["mileage"][:]
        mil    = f["mil"][:]

    # mileage is the connection length from the marker *initial* position whereas
    # mil stores the distance the marker had travelled up to that stored point. Therefore
    # we get the connection length at each Poincare crossing as clength = dist - mil
    prt = np.unique(iprt) - 1 # Marker indices start from 1 but python indexing from 0
    clength = np.zeros(mil.shape)
    for i in prt:
        idx = iprt == i + 1
        clength[idx] = (dist[i] - mil[idx])

        # If mil reaches mileage, then this marker was confined so set connection length to NaN
        if np.amin(clength[idx]) == 0: clength[idx] = np.nan

    return (r, z, phi, psi, iprt, iplane, mil, clength)


def plot(s1, r, z, phi, psi, iprt, iplane,bdy, clength=None, show_colorbar=True):
    s1.set_xlabel("R (m)")
    s1.set_ylabel("Z (m)")
    s1.set_aspect('equal')
#    s2.set_xlabel(r"$\psi_n$")
#    s2.set_ylabel("Toroidal angle [rad]")
#    s2.set_ylim(0,2*np.pi)

    
    if clength is not None:
        # Plot with connection length but first plot confined markers separately.
        idx = np.isnan(clength)
        plot(s1, r[idx], z[idx], phi[idx], psi[idx], iprt[idx], iplane[idx],bdy, clength=None)

        # Case where all marker are confined
        if( np.sum(idx) == clength.size ):
            print("All markers were confined. Therefore connection length is not shown.")
            return

        idx = ~idx
        r = r[idx]; z = z[idx]; phi = phi[idx]; psi = psi[idx]; iprt = iprt[idx]; iplane = iplane[idx]; clength = clength[idx];
        cmin = np.nanmin(clength)
        cmax = np.nanmax(clength)
        cmap = mpl.cm.get_cmap('Blues').copy()

        idx = iplane == 2
        h1 = s1.scatter(r[idx], z[idx], 0.1, clength[idx], norm=mpl.colors.LogNorm(vmin=cmin,vmax=cmax), cmap=cmap)
        s1.plot(bdy[:,0],bdy[:,1], linewidth=0.5, color='k')
        idx = iplane == 1
#        h2 = s2.scatter(psi[idx], phi[idx], 2, clength[idx], norm=mpl.colors.LogNorm(vmin=cmin,vmax=cmax), cmap=cmap)

        if show_colorbar:
            cax = plt.colorbar(h1, ax=s1, location='right')
            cax.set_label("Connection length (m)")
        
    else:
        # Assign each marker a color when plotting to help in separating field lines
        # from one another. These colors are cycled from a group of six colors.
        colors = mpl.cm.get_cmap('Reds')(np.linspace(0,1,6))

        prt = np.unique(iprt)
        for i in prt:
            idx = np.logical_and.reduce([iprt == i, iplane == 2])
            s1.scatter(r[idx], z[idx], 0.1, color=colors[np.mod(i,6),:])
            s1.plot(bdy[:,0],bdy[:,1], linewidth=0.5, color='k')
#        for i in prt:
#            idx = np.logical_and.reduce([iprt == i, iplane == 1])
#            s2.scatter(psi[idx], phi[idx], 1, color=colors[np.mod(i,6),:])
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot Poincare data from HDF5 files')
    parser.add_argument('-s', '--source-dir', type=str, default='.',
                        help='Source directory containing poincare.h5 and poincare1.h5')
    parser.add_argument('-o', '--output-dir', type=str, default='.',
                        help='Output directory for saving plots')
    parser.add_argument('-b', '--boundary-file', type=str, default='wallcontour_updated.dat',
                        help='Path to boundary contour file')
    parser.add_argument('-n', '--iplane-name', type=str, default='poincare',
                        help='Name for output file and title')
    args = parser.parse_args()
    
    source_name = args.source_dir
    if not source_name.endswith(os.sep):
        source_name = source_name + os.sep
    destname = args.output_dir
    if not destname.endswith(os.sep):
        destname = destname + os.sep
    
    # Create output directory if it doesn't exist
    os.makedirs(destname, exist_ok=True)
    
    fn = source_name + "poincare.h5"
    fn1 = source_name + "poincare1.h5"
    
    try:
        bdy_contour = np.loadtxt(args.boundary_file)
    except FileNotFoundError:
        print(f"Error: Boundary file '{args.boundary_file}' not found")
        exit(1)

    cm = 1/2.54
    params = {'legend.fontsize': 12,
          'axes.labelsize':  12,
          'axes.titlesize':  12,
          'xtick.labelsize': 12,
          'ytick.labelsize': 12,
          'font.size' : 12,
          'text.usetex' : False}
    plt.rcParams.update(params)

    fig = plt.figure(figsize=(5,8),dpi=100)

    s1 = fig.add_subplot(1,1,1)

    r, z, phi, psi, iprt, iplane, mil, clength = read(fn)
    r1,z1,phi1,psi1,iprt1,iplane1,mil1,clength1= read(fn1)
    plot(s1, r, z, phi, psi, iprt, iplane, bdy_contour, clength=clength, show_colorbar=True)
    plot(s1, r1, z1, phi1, psi1, iprt1, iplane1, bdy_contour, clength=clength1, show_colorbar=False)
    plt.title(f'{args.iplane_name}')
    plt.tight_layout()

    output_file = os.path.join(destname, f'{args.iplane_name}_pitch1.png')
    fig.savefig(output_file, format="png", dpi=300)
    print(f"Plot saved to {output_file}")
    plt.close() 

