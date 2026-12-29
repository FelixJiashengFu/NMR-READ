"""Compare the compiled NMR-READ CLI with nmrglue 0.12.

The default synthetic checks have no network dependency. Pass --acquired DIR
to verify the files listed in docs/VALIDATION.md. No experimental reference
purity or vendor processing equivalence is assumed.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import nmrglue as ng
import numpy as np

FILES = {
    "bruker/acqus": "d0a15a6eaa91038b3f6e8239ad836a28c74f7d7239b1ce1cebc8c60088ba599e",
    "bruker/fid": "8ca7945038a9c2e0cec34976bbc24cdf2748f9b97e1bed6289fe6a8331f35f21",
    "bruker/pdata/1/procs": "202b7886a93f6b9cb457407e5939c137c287942cde5549b104a2a76b499d3686",
    "bruker/pdata/1/1r": "097ef6422873a10fe654f265e6a4069ac060ee79f90d6b799f46c7d5f1f28ef9",
    "bruker/pdata/1/1i": "b860d29f1498b87b2c75be560a62d83baec0ff93e09e3e7e83fe8418f1d73c31",
    "varian.fid/procpar": "458e0230178a7642effa116ff32f005edda092f698899998300a4620096ca370",
    "varian.fid/fid": "ffdb15ed7ec30d3e01d86a8a743958ea6e165c618f791a728956bee43a06ce81",
}


def run(cli, *args):
    return subprocess.run([str(cli), *map(str, args)], capture_output=True, text=True,
                          check=True, timeout=60).stdout


def read_csv(path):
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    return table[:, 0], table[:, 1] + 1j * table[:, 2]


def check_acquired(cli, root, tmp):
    for name, digest in FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected fixture content for {name}")
    for name in ["bruker", "varian.fid", "bruker/pdata/1"]:
        source = root / name
        if name == "bruker":
            hdr, ref = ng.bruker.read(str(source), read_pulseprogram=False)
            x = np.arange(ref.size) / hdr["acqus"]["SW_h"]
        elif name == "varian.fid":
            hdr, ref = ng.varian.read(str(source))
            x = np.arange(ref.size) / float(hdr["procpar"]["sw"]["values"][0])
        else:
            hdr, (real, imag) = ng.bruker.read_pdata(str(source), all_components=True)
            ref = real + 1j * imag
            p = hdr["procs"]
            x = p["OFFSET"] - np.arange(ref.size) * p["SW_p"] / (p["SF"] * p["SI"])
        out = tmp / "vendor.csv"
        run(cli, "convert", source, "--to", "csv", "-o", out)
        samples_x, samples = read_csv(out)
        np.testing.assert_array_equal(samples, ref.ravel())
        np.testing.assert_allclose(samples_x, x, rtol=0, atol=2e-12)
        print(f"{name} · {samples.size} complex samples exactly equal · max axis error {max(abs(samples_x-x)):.2e}")


def check_pipe_and_processing(cli, tmp):
    # NMR-READ convention: exp(+2πift) for positive offsets, high ppm at left.
    n, size, sw, obs, car = 8192, 32768, 4000.0, 400.0, 5.0
    t = np.arange(n) / sw
    fid = sum(amp * np.exp(-np.pi * 2.0 * t + 2j * np.pi * (ppm - car) * obs * t)
              for ppm, amp in [(3.0, 1.0), (7.0, 2.0)]).astype(np.complex64)
    udic = ng.fileiobase.create_blank_udic(1)
    udic[0].update(size=n, sw=sw, obs=obs, car=car*obs, label="1H",
                   complex=True, time=True, freq=False)
    source = tmp / "original.fid"
    ng.pipe.write(str(source), ng.pipe.create_dic(udic), fid)
    copy = tmp / "copy.fid"
    run(cli, "convert", source, "--to", "pipe", "-o", copy)
    h, data = ng.pipe.read(str(copy))
    np.testing.assert_array_equal(data, fid)
    for key, expected in {"FDF2TDSIZE": n, "FDF2CENTER": n//2+1, "FDF2FTFLAG": 0,
                          "FDF2OBS": obs, "FDF2SW": sw, "FDF2CAR": car, "FDREALSIZE": n}.items():
        np.testing.assert_equal(h[key], expected, err_msg=key)
    out = tmp / "spectrum.csv"
    run(cli, "process", copy, "--fft", "--no-dc", "--lb-hz", 1.0,
        "--zf-target", size, "--out-csv", out)
    ppm, spectrum = read_csv(out)
    reference = ng.proc_base.em(fid.astype(np.complex128), lb=1.0/sw)
    reference[0] *= 0.5
    reference = ng.proc_base.zf_size(reference, size)
    reference = ng.proc_base.fft_positive(reference) / np.sqrt(size)
    reference_axis = ng.fileiobase.unit_conversion(size, False, sw, obs, car*obs).ppm_scale()
    np.testing.assert_allclose(ppm, reference_axis, rtol=0, atol=2e-12)
    np.testing.assert_allclose(spectrum, reference, rtol=1e-10, atol=1e-11)
    print(f"NMRPipe · {n} points · apodized FFT {size} bins · max complex error {max(abs(reference-spectrum)):.3e}")
    # Emit a calibrated spectrum to check reverse interoperability as well.
    tagged = tmp / "axis.csv"
    processed = tmp / "spectrum.ft1"
    run(cli, "process", source, "--no-dc", "--fft", "--lb-hz", 1.0, "--axis-csv",
        "--zf-target", size, "--out-csv", tagged)
    run(cli, "convert", tagged, "--to", "pipe", "-o", processed)
    h, stored = ng.pipe.read(str(processed))
    np.testing.assert_equal(h["FDF2FTSIZE"], size)
    np.testing.assert_equal(h["FDF2CENTER"], size//2+1)
    np.testing.assert_allclose(ng.pipe.make_uc(h, stored).ppm_scale(), ppm, rtol=0, atol=1e-6)
    np.testing.assert_allclose(stored, spectrum, rtol=1e-6, atol=1e-9)
    # Independent endpoint interpolation, without snapping ppm limits to bins.
    def area(lo, hi):
        axis = ppm[::-1]
        inside = axis[(axis > lo) & (axis < hi)]
        knots = np.r_[lo, inside, hi]
        return np.trapezoid(np.interp(knots, axis, reference.real[::-1]), x=knots)

    ratio = area(6.7, 7.3) / area(2.7, 3.3)
    result = json.loads(run(cli, "qnmr", tagged, "--std-from", 3.3, "--std-to", 2.7,
                            "--std-mw", 100, "--std-mass", 10, "--std-h", 1, "--std-purity", 1,
                            "--analyte-region", "7.3:6.7", "--analyte-mw", 100,
                            "--analyte-h", 1, "--analyte-volume", 1, "--json"))
    np.testing.assert_allclose(result["molar_ratio"], ratio, rtol=1e-11)
    np.testing.assert_allclose(result["concentration_mm"], ratio*100, rtol=1e-11)
    np.testing.assert_allclose(ratio, 2.0, atol=0.001)
    print(f"Signed off-grid integration · qNMR ratio {ratio:.8f} · deviation {abs(ratio-result['molar_ratio']):.3e}")


def check_planes(cli, tmp):
    """Verify both axes with a reader independent of the Rust serialization."""
    source = tmp / "plane.ft2"
    for rows, cols in [(20, 84), (19, 87)]:
        for is_complex in (False, True):
            udic = ng.fileiobase.create_blank_udic(2)
            udic[0].update(size=rows, complex=False, encoding="direct", sw=5000.0,
                           obs=125.0, car=5000.0, freq=True, time=False, label="13C")
            udic[1].update(size=cols, complex=is_complex, sw=4000.0, obs=400.0,
                           car=2000.0, freq=True, time=False, label="1H")
            h = ng.pipe.create_dic(udic)
            h["FDQUADFLAG"] = float(not is_complex)
            data = (np.arange(rows*cols, dtype=np.float32)-100).reshape(rows,cols)
            if is_complex:
                data = (data - 1j * (data+7)).astype(np.complex64)
            ng.pipe.write(str(source), h, data, overwrite=True)
            for fmt, reader, expected in [("pipe2d",ng.pipe,data), ("ucsf",ng.sparky,data.real)]:
                path = tmp / ("out.ucsf" if fmt == "ucsf" else "out.ft2")
                run(cli,"convert",source,"--to",fmt,"-o",path)
                with warnings.catch_warnings():
                    warnings.simplefilter("error",UserWarning)
                    hdr, matrix = reader.read(str(path))
                np.testing.assert_array_equal(matrix, expected)
                for dim in (0,1):
                    target = ng.pipe.make_uc(h, data, dim=dim).ppm_scale()
                    actual = reader.make_uc(hdr, matrix, dim=dim).ppm_scale()
                    np.testing.assert_allclose(actual,target,rtol=0,atol=5e-6)
                if fmt == "ucsf":
                    # Exercise the reverse direction through the Rust UCSF loader.
                    restored = tmp / "restored.ft2"
                    run(cli,"convert",path,"--to","pipe2d","-o",restored)
                    back, real_plane = ng.pipe.read(str(restored))
                    np.testing.assert_array_equal(real_plane, data.real)
                    for dim in (0,1):
                        target = ng.pipe.make_uc(h, data, dim=dim).ppm_scale()
                        readback = ng.pipe.make_uc(back, real_plane, dim=dim).ppm_scale()
                        np.testing.assert_allclose(readback,target,rtol=0,atol=1e-5)
            print(f"NMRPipe and real UCSF · {rows} x {cols} · complex F2 {is_complex} · both ppm axes OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--acquired", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        check_pipe_and_processing(args.cli.resolve(), Path(d))
        check_planes(args.cli.resolve(), Path(d))
        if args.acquired:
            check_acquired(args.cli.resolve(), args.acquired, Path(d))


if __name__ == "__main__":
    main()
