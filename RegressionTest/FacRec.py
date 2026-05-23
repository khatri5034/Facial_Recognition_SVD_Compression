
from matplotlib import pyplot as plt
from SVDCompression.FacRec_module import displayimg, FacialRec, sample_faces
from numpy import random
 

m,n = 200, 180
r,p,q, randomized = 100, 5, 1, False

#images = FacialRec("../../../faces94/",m,n,r,p,q,randomized)
images = FacialRec("faces94/",m,n,r,p,q,randomized)

plt.figure()
plt.subplot(1,3,1)
displayimg(images.mu,m,n)
plt.title("The mean faces")

k=random.randint(0,153,1)
plt.subplot(1,3,2)
displayimg(images.f[:,k],m,n)
plt.title("An original face")


plt.subplot(1,3,3)
displayimg(images.fbar[:,k],m,n)
plt.title("A mean-shifted face")


plt.figure()
plt.subplot(1,3,1)
displayimg(images.U[:,0],m,n)
plt.title("1st Eigenface")

plt.subplot(1,3,2)
displayimg(images.U[:,49],m,n)
plt.title("50th Eigenface")

plt.subplot(1,3,3)
displayimg(images.U[:,99],m,n)
plt.title("100th Eigenface")

plt.figure()
s=5
plt.subplot(2,2,1)
displayimg(images.reconstructFace(s,images.fbar[:,k]),m,n)
plt.title(f"Reconstruction: s = {s}")

s=19
plt.subplot(2,2,2)
displayimg(images.reconstructFace(s,images.fbar[:,k]),m,n)
plt.title(f"Reconstruction: s = {s}")

s=38
plt.subplot(2,2,3)
displayimg(images.reconstructFace(s,images.fbar[:,k]),m,n)
plt.title(f"Reconstruction: s = {s}")

s=75
plt.subplot(2,2,4)
displayimg(images.reconstructFace(s,images.fbar[:,k]),m,n)
plt.title(f"Reconstruction: s = {s}")

# Facial recognition (face detection)
s=38
for test_image in sample_faces(5,"../../../faces94/",m,n):
    plt.figure()
    plt.subplot(1,2,1)
    displayimg(test_image,m,n)
    plt.title(f"Unknown face, s ={s}")
    
    plt.subplot(1,2,2)
    ik=images.detectFace(test_image, s)
    displayimg(images.f[:,ik],m,n)
    plt.title(f"predicted face, s={s}")



