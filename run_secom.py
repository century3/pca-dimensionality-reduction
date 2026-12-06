import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pca

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)

dataMat = pca.replaceNanWithMean()
meanRemoved = dataMat - np.mean(dataMat, axis=0)
covMat = np.cov(meanRemoved, rowvar=0)
eigVals = np.sort(np.linalg.eigvalsh(covMat))[::-1]

percent = eigVals / eigVals.sum() * 100
print('特征数:', len(eigVals))
print('前20个主成分方差百分比:')
print(np.round(percent[:20], 2))
print('前6个累计: %.2f%%' % percent[:6].sum())
print('前20个累计: %.2f%%' % percent[:20].sum())

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, 21), percent[:20], marker='^')
ax.set_xlabel('Principal Component Number')
ax.set_ylabel('Percentage of Variance (%)')
ax.set_title('SECOM: variance percentage of top 20 principal components')
plt.tight_layout()
os.makedirs(os.path.join(here, 'images'), exist_ok=True)
out = os.path.join(here, 'images', 'pca_secom.png')
plt.savefig(out, dpi=120)
print('saved', out)
