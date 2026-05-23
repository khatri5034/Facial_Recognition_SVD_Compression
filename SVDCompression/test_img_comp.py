
from skimage import  io
from image_compression import imgComp
from matplotlib import pyplot as plt
import numpy as np


img = io.imread('stellar_jewel_box.jpeg')

#img = io.imread('hubbleg.jpg')
r = 40
p = 5
q = 1

icomp = imgComp(img,r,p,q)

# Grayscale compression
oimg, cimg = icomp.graycomp()
print("Hello")
print(oimg.shape)
print(cimg.shape)
rcimg = icomp.rgraycomp()

fig, ax = plt.subplots(1,3)
#plt.figure()
plt.subplot(1,3,1)
plt.imshow(oimg,cmap="gray")
plt.axis("off")
plt.title("Original image")

plt.subplot(1,3,2)
plt.imshow(cimg,cmap="gray")
plt.axis("off")
plt.title(f"Rank {r} appx")

plt.subplot(1,3,3)
plt.imshow(rcimg,cmap="gray")
plt.axis("off")
plt.title(f"Randomized rank {r} appx")

fig.tight_layout()

plt.figure()
plt.imshow(cimg,cmap="gray")
plt.axis("off")
filename=f"sjbg{r}.jpg"
plt.savefig(filename)


# Color compression
oimg, cimg = icomp.colorcomp()
rcimg = icomp.rcolorcomp()

cimg = cimg.astype(np.uint8)
rcimg = cimg.astype(np.uint8)

fig, ax=plt.subplots(1,3)
#plt.figure()
plt.subplot(1,3,1)
plt.imshow(oimg)
plt.axis("off")
plt.title("Original image")

plt.subplot(1,3,2)
plt.imshow(cimg)
plt.axis("off")
plt.title(f"Rank {r} appx")

plt.subplot(1,3,3)
plt.imshow(rcimg)
plt.axis("off")
plt.title(f"Randomized rank {r} appx")

fig.tight_layout()

plt.figure()
plt.imshow(cimg)
plt.axis("off")
filename=f"sjbc{r}.jpg"
plt.savefig(filename)

plt.figure()
plt.imshow(rcimg)
plt.axis("off")
filename=f"rsjbc{r}.jpg"
plt.savefig(filename)

