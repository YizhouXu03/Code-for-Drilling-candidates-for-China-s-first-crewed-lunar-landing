"""Recalculate Supplementary Table S1 from the four archived validation files."""
from argparse import ArgumentParser
from pathlib import Path
import struct

import h5py
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ("Bx", "By", "Bz", "Br", "Btheta", "Bphi")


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


def matrix(path, columns):
    rows = read_xls(path)["data"]
    indices = [rows[0].index(key) for key in columns]
    return np.asarray(rows[1:], dtype=float)[:, indices]


def calculate(data):
    with h5py.File(data / "test_lpka50rbde.mat", "r") as file:
        validation = file["test_lpka50rbde"][:].T.astype(float)
    lon, lat = np.deg2rad(validation[:, :2].T)
    xyz = validation[:, 3:6]
    # Rows of the rotation matrix point outwards, southwards and eastwards.
    cl, sl = np.cos(lon), np.sin(lon)
    cp, sp = np.cos(lat), np.sin(lat)
    rotation = np.array([[cp*cl, cp*sl, sp], [sp*cl, sp*sl, -cp],
                         [-sl, cl, np.zeros_like(lon)]]).transpose(2, 0, 1)
    observed = np.column_stack((xyz, np.einsum("nij,nj->ni", rotation, xyz)))

    columns = ["lon_E", "lat_N", "height_km"] + [f"regional_{k}_nT" for k in COMPONENTS]
    regional = matrix(data / "regional_holdout.xls", columns)
    # The continuous survey grid extends past 360 degrees east.
    positions = validation[:, :3].copy()
    positions[:, 0] %= 360.0
    np.testing.assert_allclose(regional[:, :3], positions, atol=1e-8, rtol=0,
                               err_msg="Regional coordinates differ from the validation file.")
    predictions = [regional[:, 3:]]
    # The global tables have no position columns and follow validation row order.
    for name in ("testrbr20.xls", "testrbt15.xls"):
        spherical = matrix(data / name, ["Br_nT", "Btheta_nT", "Bphi_nT"])
        if spherical.shape != xyz.shape:
            raise ValueError(f"{name} must have one row per validation vector.")
        cartesian = np.einsum("nij,ni->nj", rotation, spherical)
        predictions.append(np.column_stack((cartesian, spherical)))
    errors = np.stack(predictions) - observed
    return np.sqrt(np.mean(errors**2, axis=1)).T, len(validation)


def export(values, count, path):
    book = Workbook()
    sheet = book.active
    sheet.title = "Table S1"
    sheet.sheet_view.showGridLines = False
    sheet.merge_cells("A1:D1")
    sheet["A1"] = "Supplementary Table S1 | Prediction RMSE at validation locations (nT)"
    sheet.append(["Component", "Our model", "R20", "T15"])
    for label, row in zip(("Bx", "By", "Bz", "Br", "Bθ", "Bφ"), values):
        sheet.append([label, *row.tolist()])
    for col in "ABCD":
        sheet.column_dimensions[col].width = 22
    thin = Side(style="thin", color="000000")
    for cells in sheet.iter_rows(min_row=2, max_row=8):
        for cell in cells:
            cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.font = Font(name="Calibri", size=11, bold=cell.row == 2)
            if cell.row == 2:
                cell.fill = PatternFill("solid", fgColor="E5EDF6")
            elif cell.column > 1:
                cell.number_format = "0.0000"
    for i, note in enumerate((f"N = {count:,} withheld vectors at their original observation altitudes.",
                              "R20 = Ravat et al. (2020).   T15 = Tsunakawa et al. (2015).",
                              "Br, Bθ and Bφ point radially outwards, southwards and eastwards."), 10):
        sheet.merge_cells(start_row=i, end_row=i, start_column=1, end_column=4)
        sheet.cell(i, 1, note).font = Font(name="Calibri", size=10)
    sheet["A1"].font = Font(name="Calibri", bold=True, size=12)
    for i in range(1, 13):
        sheet.row_dimensions[i].height = 26 if i == 1 else 21
    sheet.print_area = "A1:D12"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
    book.save(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    values, count = calculate(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "TableS1.xlsx"
    export(values, count, path)
    print(f"Table S1 (nT), N = {count}")
    print("Component   Our model       R20       T15")
    for label, row in zip(COMPONENTS, values):
        print(f"{label:11}" + "".join(f"{x:10.4f}" for x in row))
    print(path)


if __name__ == "__main__":
    main()

