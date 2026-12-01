"""Published local matrix and constants for the optional numerical search."""
from pathlib import Path
import json, time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
N=96
DEN=80331904  # 2048 times the physical norm budget 627593/16
TAB=np.load(ROOT/'elliott/weights96.npy')
row=np.r_[95, np.arange(95,0,-1)]
ii,jj=np.triu_indices(N,1)
W=np.zeros((N,N)); W[ii,jj]=TAB[jj-ii,row[ii],row[jj]]/DEN; W-=W.T.copy()
