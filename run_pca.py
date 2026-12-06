import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pca

here = os.path.dirname(os.path.abspath(__file__))
dataMat = pca.loadDataSet(os.path.join(here, 'testSet.txt'))
lowD, recon = pca.pca(dataMat, 1)
print('原始数据维度:', dataMat.shape, ' 降维后:', lowD.shape)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
orig = dataMat.A
rec = recon.A
axes[0].scatter(orig[:, 0], orig[:, 1], marker='^', s=90, label='original')
axes[0].set_title('Original data')
axes[1].scatter(orig[:, 0], orig[:, 1], marker='^', s=90, label='original')
axes[1].scatter(rec[:, 0], rec[:, 1], marker='o', s=50, c='red', label='PCA reconstructed (1 PC)')
axes[1].set_title('Original vs PCA reconstruction')
axes[1].legend()
plt.tight_layout()
os.makedirs(os.path.join(here, 'images'), exist_ok=True)
out = os.path.join(here, 'images', 'pca_testSet.png')
plt.savefig(out, dpi=120)
print('saved', out)
