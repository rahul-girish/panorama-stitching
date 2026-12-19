import numpy as np 
from homog import build_A

def solve(coord1,coord2):
    A=build_A(coord1,coord2) # form the 2 outputs per coord matrix
    U , s , Vt = np.linalg.svd(A, full_matrices=len(A)<9) # the U submission V matrix we check <9 to lessen svd load if its a 1000*1000 or a 1000*9 vt is the same in both and thats all we use 
    h= Vt[-1] # last row of Vt is h
    H = h.reshape(3,3) #reshape 
    return H/H[2,2]
