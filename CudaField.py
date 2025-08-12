import numpy as np
import sympy as smp
from numba import cuda, float64
import math
from scipy.integrate import quad
import re
import cupy

def get_field_function(geometry):
    t_sym = smp.symbols('t')
    x_sym, y_sym, z_sym = smp.symbols('x y z')
    
    lx, ly, lz = geometry
    l = smp.Matrix([lx, ly, lz])
    r = smp.Matrix([x_sym, y_sym, z_sym])
    sep = r - l

    integrand = smp.diff(l, t_sym).cross(sep) / sep.norm()**3

    def make_cuda_func(expr):
        c_code = smp.ccode(expr)
        
        # First handle special cases and constants
        c_code = c_code.replace('M_PI', 'math.pi')
        
        # Then replace math functions (without creating math.math)
        math_funcs = ['pow', 'sqrt', 'sin', 'cos', 'exp', 'fabs', 
                     'log', 'atan2', 'asin', 'acos', 'tan', 'floor', 'ceil']
        
        for func in math_funcs:
            c_code = re.sub(rf'\b{func}\b', f'math.{func}', c_code)
        
        # Handle power operations that might have been converted to pow
        c_code = re.sub(r'math.pow\(([^,]+),([^,]+)\)', r'math.pow(\1,\2)', c_code)
        
        func_str = f"""
@cuda.jit(device=True)
def func(t, x, y, z):
    return {c_code}
"""
        namespace = {'math': math, 'cuda': cuda}
        exec(func_str, namespace, namespace)
        return namespace['func']

    dBxdt = make_cuda_func(integrand[0])
    dBydt = make_cuda_func(integrand[1])
    dBzdt = make_cuda_func(integrand[2])

    # Rest of the implementation remains the same...
    @cuda.jit(device=True)
    def integrate_component(func, x, y, z):
        n_steps = 1000 #hardcode it, idgaf anymore. (10k, 10000k?). These are number of line segments, runtime is directly proportional to inverse of this.
        dt = 1.0 / n_steps
        integral = 0.0
        for i in range(n_steps):
            t = i * dt
            integral += func(t, x, y, z) * dt
        return integral
        #actually can I also gpu accelerate this part?
        
    @cuda.jit
    def compute_H_kernel(I, points, result):
        idx = cuda.grid(1)
        if idx < points.shape[0]:
            x, y, z = points[idx, 0], points[idx, 1], points[idx, 2]
            
            bx = integrate_component(dBxdt, x, y, z)
            by = integrate_component(dBydt, x, y, z)
            bz = integrate_component(dBzdt, x, y, z)
            
            factor = I / (4 * math.pi) 
            result[idx, 0] = factor * bx
            result[idx, 1] = factor * by
            result[idx, 2] = factor * bz

    def H(I, points):
        points_array = np.asarray(points, dtype=np.float64)
        d_points = cuda.to_device(points_array)
        d_result = cuda.device_array((points_array.shape[0], 3), dtype=np.float64)
        
        threads_per_block = 256
        blocks_per_grid = (points_array.shape[0] + threads_per_block - 1) // threads_per_block
        
        compute_H_kernel[blocks_per_grid, threads_per_block](float64(I), d_points, d_result)
        
        return d_result.copy_to_host()

    return H
    
"""
https://chat.deepseek.com/a/chat/s/f6887772-d597-441a-a3ba-0e8bb5914d25
"""