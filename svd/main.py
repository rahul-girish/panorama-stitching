import numpy as np 
from homog import apply_h, build_A
from svd_solve import solve
from svd_manual import solve_manual
H_ans= np.array([[2,0,1],
                [0,2,1],
                [1,0,1]], dtype=float)

coord1= np.array([[0,0],[1,0],[0,1],[1,1]],dtype=float)
coord2= apply_h(H_ans,coord1)
print(coord2)

A= build_A(coord1,coord2) # build a 
print(A.shape) # get row*column get 8*9 cuz for each input coord we shld get 2 outputs and 4 are enuf cuz degree of freedom type (ik it in my head)
print(A[2:4]) # can print all no issues lets do it 
print(A) # so u,v pairs for each input expressed as Ah=0

h_vector= H_ans.flatten() # just get the h vector from thisand represent it as single col vector
print(np.allclose(A @ h_vector,0)) #check if all values are 0 to see if it is in the null space can be used later to minimize if the condition that its not in nullspace is true 
H_calc= solve(coord1,coord2)
print(np.round(H_calc,4))
print(np.allclose(H_calc,H_ans))

H_manual= solve_manual(coord1,coord2) # same thing but with our own svd (eigen of ATA and AAT)
print(np.round(H_manual,4))
print(np.allclose(H_manual,H_ans)) # shld match the true H
print(np.allclose(H_manual,H_calc)) # and match numpy's svd answer
