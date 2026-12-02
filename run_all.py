"""Run all five stages in a new isolated directory and archive the full output tree."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import shutil
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, default=Path(__file__).resolve().parent / 'settings.json')
    parser.add_argument('--solver-length-unit', choices=['m', 'cm', 'mm'], default='cm')
    parser.add_argument('--runs-dir', type=Path, help='Default: runs/ beside the supplied settings')
    args = parser.parse_args()
    source = args.settings.resolve()
    cfg = json.loads(source.read_text())
    inputs = {}
    for key in ('inlet_file', 'wall_file', 'flow_file'):
        path = (source.parent / cfg[key]).resolve()
        if not path.is_file():
            parser.error(f'Missing {key}: {path}')
        inputs[key] = path
    runs = args.runs_dir.resolve() if args.runs_dir else source.parent / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run = Path(tempfile.mkdtemp(prefix=f'run_{stamp}_', dir=runs))
    for key, path in inputs.items():
        dest = run / 'input' / key / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        cfg[key] = dest.relative_to(run).as_posix()
    settings = run / 'settings.json'
    settings.write_text(json.dumps(cfg, indent=2) + '\n')
    print(f'Run folder: {run}', flush=True)
    # Imports are delayed so --help works without the numerical dependencies.
    from functions.step1_geometry import prepare_inlet_mesh
    from functions.step2_waveform import prepare_waveform
    from functions.step3_profiles import solve_profiles
    from functions.step4_velocity import generate_velocity
    from functions.step5_export import export_boundary
    stages = [prepare_inlet_mesh, prepare_waveform, solve_profiles, generate_velocity]
    try:
        for index, stage in enumerate(stages, 1):
            print(f'[{index}/5] {stage.__name__}', flush=True)
            print(stage(settings), flush=True)
        print('[5/5] export_boundary', flush=True)
        print(export_boundary(settings, solver_length_unit=args.solver_length_unit), flush=True)
        (run / 'RUN_COMPLETE.txt').write_text('All five stages completed. Exported velocities: ' + args.solver_length_unit + '/s.\n')
        archive = run.with_suffix('.zip')
        # Exclusive creation prevents overwriting an existing archive.
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(run.rglob('*')):
                if path.is_file():
                    z.write(path, path.relative_to(run).as_posix())
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise RuntimeError(f'ZIP verification failed: {bad}')
        print(f'ZIP saved and verified: {archive}', flush=True)
        print('Run folder also retained; previous outputs are unchanged.', flush=True)
    except Exception:
        print(f'Run did not finish. Inputs and partial results retained at: {run}', flush=True)
        raise


if __name__ == '__main__':
    main()
