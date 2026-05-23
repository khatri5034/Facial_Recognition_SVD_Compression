
import os
import numpy as np
from skimage import  io
from skimage.transform import resize
from matplotlib import pyplot as plt

def get_faces(path,m,n):
    # Traverse the directory and get one image per subdirectory
    faces = []
    for (dirpath, dirnames, filenames) in os.walk(path):


        for fname in filenames:
            if fname[-3:]=="jpg":    # Only get jpg images
            # Load the image, convert it to grayscale
            # and flatten it into a vector

                faces.append(np.ravel(resize(io.imread(dirpath+"/"+fname, as_gray=True),(m,n))))
                break
    # Put all the faces vectors column-wise into a matrix
    return np.transpose(faces)

def sample_faces(num_faces,path,m,n):
    # Traverse the directory and get one image per subdirectory
    files = []
    for (dirpath, dirnames, filenames) in os.walk(path):
        for fname in filenames:
            if (fname[-3:]=="jpg") :  # Only get jpg images
                files.append(dirpath+"/"+fname)
     
    test_files = np.random.choice(files, num_faces, replace=False)
    for fname in test_files:
        yield np.ravel(resize(io.imread(fname, as_gray=True),(m,n)))

def rsvd(A,r,p,q):   ## randomized SVD
# step 1: Sample column space of A with P matrix
    m = A.shape[1]  # number of rows of matrix A
    P = np.random.randn(m,r+p) # Gaussian random matrix
    Z = A@P  # Sketch (sampling column space of A )
    
    # Power iterations
    for k in range(1,q+1):
        Z = A@(A.T@Z)
        
    #QR factorization to get Q
    Q,R = np.linalg.qr(Z)
    
# step 2: Compute svd on projection:  B = Q'*A
    B = Q.T@A
    ub, s , vt = np.linalg.svd(B,full_matrices=False)
    return Q@ub, s, vt

def displayimg(img,m,n):
    plt.imshow(np.reshape(img,(m,n)),cmap="gray")
    plt.axis("off")
    
class FacialRec:  # Facial Rec needs to be called everytime 
    def __init__(self,path,m,n,r,p,q,randomized):
        self.f    = get_faces(path,m,n)
        print(self.f.shape)
        self.mu   = np.reshape(self.f.mean(1),(len(self.f),1)) #turn mean row vector to column vector
        print(self.mu.shape)
        self.fbar = self.f - self.mu  # compute fbar
        print(self.fbar.shape)
        if randomized:
            self.U,_,_ = rsvd(self.fbar,r,p,q)
        else:
            self.U,_,_    = np.linalg.svd(self.fbar, full_matrices=False)  # compute the left singular vector
        self.s        = 0
        self.Fhat     = []
                
    def lowrankrep(self,s,f): # Project f on a s-dimensional subspace of Col U spanned

        return (self.U[:,0:s]).T@f # by the first s columns of U
    
    def reconstructFace(self,s,f):  # reconstruct image f from a low-rank appx
        
        return self.U[:,0:s]@self.lowrankrep(s,f) +  self.mu
    
    def detectFace(self,g,s):
        if self.s != s:
            self.s = s
            self.Fhat = self.lowrankrep(s, self.fbar)
            print(g.shape)
        # project unknown image onto low dimensional space
        ghat = self.lowrankrep(s,np.reshape(g,(len(g),1))-self.mu)
        print(ghat.shape)
        print(self.Fhat.shape)
        
        # find the index of the image in our database F closest 
        # to the unknown image g
        return np.argmin(np.linalg.norm(self.Fhat-ghat,axis=0))
        
        