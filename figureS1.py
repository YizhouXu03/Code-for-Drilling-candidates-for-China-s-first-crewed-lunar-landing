"""Compare the surface magnetic field and calculate orbital prediction RMSE."""

from gravitydata import read_numeric, write_table

from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import h5py
from scipy.io import loadmat
from magneticmodel import load_mat, six_components, local_basis
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


def read_grids(data):
    path = data / "bpc_xyzrb.mat"
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            x = np.asarray(f["bpc_xyzrb"]).T
    else:
        x = loadmat(path)["bpc_xyzrb"]
    lon=x[:,0].copy(); lat=x[:,1].copy()
    lon=np.where(lon<10,lon+360,lon)
    bx,by,bz=x[:,2],x[:,3],x[:,4]
    lam=np.deg2rad(lon); phi=np.deg2rad(lat)
    br=bx*np.cos(phi)*np.cos(lam)+by*np.cos(phi)*np.sin(lam)+bz*np.sin(phi)
    bt=bx*np.sin(phi)*np.cos(lam)+by*np.sin(phi)*np.sin(lam)-bz*np.cos(phi)
    bp=-bx*np.sin(lam)+by*np.cos(lam)
    model=np.column_stack((br,bt,bp))
    ref=[read_numeric(data/name) for name in ("r20_0kmrbl.xls","t15_0kmrbl.xls")]
    lx=np.unique(np.round(lon,8)); ly=np.unique(np.round(lat,8))
    order=np.lexsort((lon,lat))
    fields=[]
    for q in (model,*ref):
        total=np.linalg.norm(q,axis=1)
        fields.append(np.stack([v[order].reshape(len(ly),len(lx)) for v in (*q.T,total)]))
    return lx,ly,np.stack(fields)


def make_figure(data):
    lon,lat,field=read_grids(data) # model,row,latitude,longitude
    fig=plt.figure(figsize=(10.7,13.0),facecolor="white")
    gs=fig.add_gridspec(4,4,width_ratios=[1,1,1,.060],left=.075,right=.935,
                        bottom=.060,top=.985,wspace=.075,hspace=.10)
    letters="abcdefghijkl"
    names=["Bᵣ","Bθ","Bφ","|B|"]
    signed=TwoSlopeNorm(vmin=-20,vcenter=0,vmax=20)
    positive=Normalize(0,30)
    positive_cmap=LinearSegmentedColormap.from_list(
        "RdBu_positive",plt.get_cmap("RdBu_r")(np.linspace(.5,1,256)))
    for row in range(4):
        for col in range(3):
            ax=fig.add_subplot(gs[row,col])
            f=field[col,row]
            im=ax.imshow(f,extent=(lon[0]-360,lon[-1]-360,lat[0],lat[-1]),
                         origin="lower",cmap="RdBu_r" if row<3 else positive_cmap,
                         norm=signed if row<3 else positive,interpolation="bilinear")
            ax.set(xlim=(-10,5),ylim=(5,20),xticks=[-10,-5,0,5],yticks=[5,10,15,20])
            if row==3:
                ax.set_xticklabels(["350","355","0","5"])
                ax.set_xlabel("Longitude (°E)",fontsize=10.5,labelpad=4)
            else: ax.set_xticklabels([])
            if col==0: ax.set_ylabel("Latitude (°N)",fontsize=10.5,labelpad=4)
            else: ax.set_yticklabels([])
            ax.set_aspect(1/np.cos(np.deg2rad(12.5)))
            ax.tick_params(labelsize=9.4,length=2.5,pad=3)
            ax.text(.025,.97,letters[row*3+col],transform=ax.transAxes,
                    ha="left",va="top",size=11,weight="bold",
                    bbox=dict(fc="white",ec="none",alpha=.85,pad=1.2))
        cax=fig.add_subplot(gs[row,3])
        cb=fig.colorbar(im,cax=cax,ticks=[-20,-10,0,10,20] if row<3 else [0,10,20,30])
        cb.ax.tick_params(labelsize=9.4,length=2.5,pad=3)
        cb.set_label(names[row]+" (nT)",fontsize=10.5,labelpad=5)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = args.data_dir
    out = args.output_dir
    validation=load_mat(data/'test_lpka50rbde.mat','test_lpka50rbde')
    observed=six_components(validation[:,3:6], validation[:,0], validation[:,1])
    regional=read_numeric(data/'regional_holdout.xls')[:,3:]
    basis=local_basis(validation[:,0], validation[:,1])
    measurements={'observed':observed,'regional':regional}
    for name,filename in [('r20','testrbr20.xls'),('t15','testrbt15.xls')]:
        spherical=read_numeric(data/filename)
        xyz=np.einsum('ni,nji->nj',np.column_stack((spherical[:,2],-spherical[:,1],spherical[:,0])),basis)
        measurements[name]=np.column_stack((xyz,spherical))
    rows = [dict(component=component, model=model, rmse_nT=error)
            for model in ('regional', 'r20', 't15')
            for component,error in zip(('Bx','By','Bz','Br','Btheta','Bphi'),
                     np.sqrt(np.mean((measurements[model]-observed)**2,axis=0)))]
    write_table(out / "regional_holdout_rmse.xlsx", rows)
    figure = make_figure(data)
    figure.savefig(out / "figureS1.png", dpi=400, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()

