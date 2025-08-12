import numpy as np
import matplotlib.pyplot as plt

import sympy as smp
from sympy.vector import cross
import time


from matplotlib import pyplot as plt
from CudaField import get_field_function


import numpy as np



def get_centroid(p1,p2,p3): #approximation of the center of a triangle
    return 1/3*(p1+p2+p3) #approximate average of vertices, meh, close enough for now, refine later
def generate_coil_surfaces(radius, turns, length, points_per_turn=16, n_line_points=16,reverse = False): #Approximation of a surface enclosed by a coil
    # Generate coil points

    total_points = int(turns * points_per_turn)
    theta = np.linspace(0, 2 * np.pi * turns, total_points)
    if not reverse:
        z = np.linspace(-length / 2, length / 2, total_points)
    else:
        z = np.linspace(length / 2, -length / 2, total_points)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    
    # Create line segments from coil to axis
    surfaces = []
    
    for i in range(total_points - 1):
        # Current point on coil
        p0 = np.array([x[i], y[i], z[i]])
        p1 = np.array([x[i+1], y[i+1], z[i+1]])
        
        # Corresponding points on axis
        a0 = np.array([0, 0, z[i]])
        a1 = np.array([0, 0, z[i+1]])
        
        # Generate n points along each line
        line0_points = np.linspace(p0, a0, n_line_points)
        line1_points = np.linspace(p1, a1, n_line_points)
        
        # Create surfaces between adjacent line segments
        for j in range(n_line_points - 1):
            # Get four corners of the surface
            p1 = line0_points[j]
            p2 = line0_points[j+1]
            p3 = line1_points[j+1]
            p4 = line1_points[j]
            
            
            v1 = p4 - p1 #tangential vector cross inwards radial vector matches rhr for flux
            v2 = p3 - p1
            v3 = p2 - p1
            
            upper_triangle_cross = np.cross(v1,v2)
            upper_triangle_area = np.linalg.norm(upper_triangle_cross)/2
            upper_triangle_orientation = upper_triangle_cross/(2*upper_triangle_area)
            
            lower_triangle_cross = np.cross(v2,v3)
            lower_triangle_area = np.linalg.norm(lower_triangle_cross)/2
            lower_triangle_orientation = lower_triangle_cross/(2*lower_triangle_area)
            
            upper_triangle_centroid = get_centroid(p1,p3,p4)
            lower_triangle_centroid = get_centroid(p1,p3,p2)
            
            surfaces += [(upper_triangle_centroid,upper_triangle_orientation,upper_triangle_area)]
            surfaces += [(lower_triangle_centroid,lower_triangle_orientation,lower_triangle_area)]
            #((center, normal, area))
    
    # Return only the relevant information (center, normal, area)
    return [(surface[0], surface[1], surface[2]) for surface in surfaces]
def generate_coil_equation(radius,turns,length,symbol, reverse = False): #generation of equations tracing a coil's path through space
    if not reverse:
        theta = 2*smp.pi*turns*symbol #symbol -> (0,1)
        x = radius*smp.cos(theta)
        y = radius*smp.sin(theta)
        z = -length/2 + symbol*length
        return (x,y,z)
    else: #goes backwards
        #print("theta",theta)
        #print("smp.pi",smp.pi)
        #print("turns:",turns)
        #print("symbol:",symbol)
        theta = 2*smp.pi*turns*symbol #symbol -> (0,1)
        x = radius*smp.cos(theta)
        y = radius*smp.sin(theta)
        z = length/2 - symbol*length
        return (x,y,z)
def get_flux_air_core(I,coil_meshes,coil_field):
    def get_flux_vectors(I,coil_meshes,coil_field): #return H field vectors at meshes
        surface_centers = np.array([surface[0] for surface in coil_meshes])
        H_fields = coil_field(I,surface_centers)
        return H_fields
    flux_vectors = get_flux_vectors(I,coil_meshes,coil_field)
    total_flux = 0
    surface_index = 0
    for surface in coil_meshes: 
        x,y,z = surface[0]
        surface_normal = surface[1]
        area = surface[2]
        H_field = flux_vectors[surface_index]
        if area < 0:
            print("negative area!")
            sys.exit()

        polygon_flux = np.dot(H_field/795774.7,surface_normal)*area 
        total_flux += polygon_flux
        surface_index += 1
    return total_flux

radius = 1.00
turns = 30
length = 1.00

t = smp.symbols('t')
coil_geometry = generate_coil_equation(radius,turns,length,t)
coil_field = get_field_function(coil_geometry)
coil_mesh = generate_coil_surfaces(radius,turns,length)
coil_inductance = get_flux_air_core(1,coil_mesh,coil_field)


print("coil inductance:",coil_inductance)


