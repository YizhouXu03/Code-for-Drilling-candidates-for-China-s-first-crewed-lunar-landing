"""Synthesize the regional GRGM1200L Bouguer field (degrees 60 to 660)."""

import struct
import os
from pathlib import Path
import numpy as np

def public_file(url, digest, count=None):
    """Cache verified PDS products outside the project."""
    from urllib.request import urlopen
    from hashlib import sha256
    from shutil import copyfileobj
    cache = Path(os.environ.get("RIMA_CACHE", Path.home()/".cache"/"rima_bode"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (url.split("/")[-1] + (".l660" if count else ""))
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.part")
        with urlopen(url, timeout=180) as src, tmp.open("wb") as dst:
            if count: dst.write(src.read(count))
            else: copyfileobj(src, dst)
        if sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError("Incomplete or changed PDS download: "+url)
        tmp.replace(path)
    return path

def read_coefficients():
    """Read fully normalized GRGM1200L Bouguer coefficients through degree 660."""
    path = public_file("https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/gggrx_1200l_bouguer_sha.tab",
                       "1916e4c51b48a2724f6710e42eb8ac506e1ddd23e572f2405b258862af5fe153", 26692624)
    with path.open() as f:
        radius, gm = map(float, next(f).split(",")[:2])
        l,m,c,s = np.loadtxt(f, delimiter=",", usecols=(0,1,2,3), max_rows=660*663//2, unpack=True)
    a = np.zeros((2,661,661))
    a[:,l.astype(int),m.astype(int)] = [c,s]
    return a, gm*1e9, radius*1000

def read_xls(path):
    """Read the BIFF8 numeric and text records used in the supplied XLS tables."""
    import pythoncom
    storage = pythoncom.StgOpenStorage(str(Path(path).resolve()), None, 32)
    stream = storage.OpenStream("Workbook", None, 16)
    b = stream.Read(Path(path).stat().st_size)
    def records(i):
        while i+4<=len(b):
            code,n = struct.unpack_from("<HH",b,i)
            i += 4
            if code==10: break
            yield code,b[i:i+n]
            i += n
    def text_at(raw,i,n):
        wide = raw[i] & 1
        end = i+1+n*(1+wide)
        return raw[i+1:end].decode("utf-16le" if wide else "latin1"),end
    def rk(v):
        number = (v>>2) if v&2 else struct.unpack("<d",struct.pack("<Ii",0,v&~3))[0]
        return number/100 if v&1 else number
    sheets,strings = {},[]
    for code,r in records(0):
        if code==0x85:
            sheets[text_at(r,7,r[6])[0]]=int.from_bytes(r[:4],"little")
        elif code==0xfc:
            pos=8
            for _ in range(int.from_bytes(r[4:8],"little")):
                n=struct.unpack_from("<H",r,pos)[0]
                val,pos=text_at(r,pos+2,n)
                strings.append(val)
    tables={}
    for name,start in sheets.items():
        for code,r in records(start):
            if code==0x200:
                nr,nc=struct.unpack_from("<IxxH",r,4)
                rows=[[""]*nc for _ in range(nr)]
            elif code in (0x203,0x27e,0xbd,0xfd,0x205):
                i,j=struct.unpack_from("<HH",r)
                if code==0x203: rows[i][j]=struct.unpack_from("<d",r,6)[0]
                elif code==0xfd: rows[i][j]=strings[struct.unpack_from("<I",r,6)[0]]
                elif code==0x205: rows[i][j]=bool(r[6])
                else:
                    for k in range(6,len(r)-3,6):
                        rows[i][j]=rk(struct.unpack_from("<i",r,k)[0])
                        j+=1
        tables[name]=rows
    return tables

def read_rows(path, sheet="data"):
    rows=read_xls(path)[sheet]
    return [dict(zip(rows[0],row)) for row in rows[1:]]

def read_numeric(path, sheet=None):
    return np.vstack([np.asarray(rows[1:],float) for name,rows in read_xls(path).items()
                      if (name==sheet if sheet else name=="data" or name.startswith("data_"))])

def write_numeric_table(path, header, values):
    from openpyxl import Workbook
    book=Workbook(write_only=True)
    sheet=book.create_sheet("data")
    sheet.append(list(header))
    for row in values:
        sheet.append([v.item() if isinstance(v,np.generic) else v for v in row])
    book.save(Path(path).with_suffix(".xlsx"))

def write_table(path, rows, fieldnames=None):
    keys=list(fieldnames or rows[0])
    write_numeric_table(path, keys, ([row.get(k,"") for k in keys] for row in rows))

def write_grid(path, lon, lat, **fields):
    x,y=np.meshgrid(lon,lat)
    write_numeric_table(path,["longitude_deg_E","latitude_deg_N",*fields],
                        zip(x.flat,y.flat,*(a.flat for a in fields.values())))

def terrain_grid():
    path=public_file("https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_16.img",
                     "a511e40d7a3ea3275945b4da2a1df377133264fab0be94b7434b1cf8907254cb")
    z=np.roll(np.fromfile(path,dtype="<i2").reshape(2880,5760),2880,axis=1)[::-1]
    return (np.arange(5760)+.5)/16-180,(np.arange(2880)+.5)/16-90,z


from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from scipy.interpolate import RegularGridInterpolator


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"


def bandpass_weights(degree_max=660):
    degree = np.arange(degree_max + 1)
    rolloff = np.clip((degree - 550) / 110, 0, 1)
    return np.where(degree < 60, 0., .5 * (1 + np.cos(np.pi * rolloff)))


def synthesize(lon, lat, coefficients, gm, radius):
    degree_max = coefficients.shape[1] - 1
    degree = np.arange(degree_max + 1)
    weight = bandpass_weights(degree_max)
    weighted = coefficients * ((degree + 1) * weight)[None, :, None]

    # Evaluate just the needed part of the original extended, sampling-2 DH grid.
    nlat = 2 * (degree_max + 1)
    source_lon = np.arange(-2*nlat, 2*nlat + 1) * (180 / nlat)
    source_lat = 90 - np.arange(nlat + 1) * (180 / nlat)
    source_lon = source_lon[(source_lon >= lon.min() - 1) & (source_lon <= lon.max() + 1)]
    source_lat = np.sort(source_lat[(source_lat >= lat.min() - 1) & (source_lat <= lat.max() + 1)])
    phase = np.deg2rad(source_lon[:, None]) * degree
    cosine, sine = np.cos(phase), np.sin(phase)
    z = np.sin(np.deg2rad(source_lat))[:, None]
    s = np.cos(np.deg2rad(source_lat))
    # Fully normalized real associated Legendre functions, without CS phase.
    older = np.zeros((len(source_lat), len(degree)))
    previous = older.copy()
    previous[:, 0] = 1
    cosine_weights = previous * weighted[0, 0]
    sine_weights = previous * weighted[1, 0]
    for l in degree[1:]:
        row = np.zeros_like(previous)
        row[:, l] = previous[:, l-1] * s * np.sqrt(3. if l == 1 else (2*l+1)/(2*l))
        row[:, l-1] = previous[:, l-1] * z[:, 0] * np.sqrt(2*l+1)
        m = degree[:l-1]
        scale = (2*l+1) / ((l-m)*(l+m))
        a = np.sqrt(scale*(2*l-1))
        b = np.sqrt(scale*((l-m-1)*(l+m-1))/(2*l-3))
        row[:, :l-1] = a*z*previous[:, :l-1] - b*older[:, :l-1]
        cosine_weights += row * weighted[0, l]
        sine_weights += row * weighted[1, l]
        older, previous = previous, row
    source = (1e5*gm/radius**2) * (cosine_weights@cosine.T + sine_weights@sine.T)
    x, y = np.meshgrid(lon, lat)
    interpolate = RegularGridInterpolator((source_lat, source_lon), np.asarray(source))
    return interpolate((y, x))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = args.data_dir
    out = args.output_dir
    cilm, gm, radius = read_coefficients()
    lon = np.linspace(-10., 5., 301)
    lat = np.linspace(5., 20., 301)
    gravity = synthesize(lon, lat, cilm, gm, radius)
    write_grid(out / "bouguer_60_660_recomputed.xlsx", lon, lat, gravity_60_660_mgal=gravity)


if __name__ == "__main__":
    main()
