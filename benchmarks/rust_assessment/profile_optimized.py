"""Re-profile an explicitly selected backend after each partial replacement."""
import argparse
import json
from pathlib import Path

from baseline import CASES, inputs, profile, function_time, solve_time_from
import machupX as MX
from runtime_patch import install_backend, MODES


def run(case, backend, airfoil):
    if airfoil == 'cached':
        from assessment_airfoil_cache import install_cache
        install_cache()
    install_backend(backend)
    scene = MX.Scene(inputs(case))
    scene.solve_forces(initial_guess='linear')
    output = Path(__file__).resolve().parent / 'results' / 'optimized_profiles'
    output.mkdir(parents=True, exist_ok=True)
    prefix = f'{case}__{backend}__{airfoil}'
    elapsed, top, stats = profile(lambda: scene.solve_forces(initial_guess='linear'), output / (prefix+'.prof'))
    linear = function_time(stats, '_solve_linear')
    flow = function_time(stats, '_calc_invariant_flow_properties')
    nonlinear = function_time(stats, '_solve_nonlinear')
    residual = function_time(stats, '_lifting_line_residual')
    linear_lu = solve_time_from(stats, '_solve_linear')
    nonlinear_lu = solve_time_from(stats, '_solve_nonlinear')
    jac = function_time(stats, 'rust_jacobian')
    trail = function_time(stats, 'rust_trailing')
    phases = {
        'rust_jacobian_ms': jac, 'rust_trailing_ms': trail,
        'linear_lu_ms': linear_lu, 'nonlinear_lu_ms': nonlinear_lu,
        'residual_ms': residual, 'flow_other_ms': flow-trail,
        'linear_assembly_and_other_ms': linear-flow-linear_lu,
        'nonlinear_other_including_unported_assembly_ms': nonlinear-residual-nonlinear_lu-jac,
        'integration_ms': function_time(stats, '_integrate_forces_and_moments'),
    }
    result = {'case':case, 'backend':backend, 'airfoil_backend':airfoil,
              'N_total':scene._N, 'profile_elapsed_ms':elapsed, 'phases':phases,
              'airfoil_queries_cumulative_ms':function_time(stats, '_get_control_point_coef'),
              'top_functions':top[:25]}
    (output/(prefix+'.json')).write_text(json.dumps(result,indent=2))
    print(case,backend,airfoil,'profile ms',round(elapsed,3))
    for key,value in phases.items():
        print(key,round(value,3),'ms',round(value/elapsed*100,1),'%')
    print('nested airfoil queries',round(result['airfoil_queries_cumulative_ms'],3),'ms')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=CASES,default='single_N800')
    parser.add_argument('--backend',choices=MODES,default='rust_both')
    parser.add_argument('--airfoil-backend',choices=['original','cached'],default='original')
    args=parser.parse_args()
    run(args.case,args.backend,args.airfoil_backend)
