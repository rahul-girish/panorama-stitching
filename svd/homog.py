import numpy as np 

def apply_h(H,pts):
    one = np.ones((len(pts),1)) # the col vector with 1s
    coords= np.hstack([pts,one])# transforming x,y to x,y,1
    t_coords= coords@ H.T 
    # H tranpose cuz our points are row vectors 
    return t_coords[:, :2]/t_coords[:, 2:] #divide by the last column to transform u,v,1 to u,v
    

def build_A(coord1,coord2): 
    #solve for H by using a vector h and solving for Ah=0
    rows=[]
    for(x,y),(u,v) in zip(coord1,coord2):
        #we know that if we do (x,y) @ H we get u,v 
        # u and v can be represented with coeffecients h1 h2 so on h1u1+ so on = 0 
        # represent as row dot h =0 implies null space
        rows.append([x,y,1,0,0,0,-u*x,-u*y,-u])
        rows.append([0,0,0,x,y,1,-v*x,-v*y,-v])

    return np.array(rows,dtype=float)
