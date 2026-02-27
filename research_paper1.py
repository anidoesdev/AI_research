# import numpy as np
# import scipy.sparse as sp

# # A = np.array([[0,1,0],[1,0,1],[0,1,0]])
# # A = np.array([100],[100])
# A = sp.random(100,100,density=0.1,format='csr')
# H = np.random.randn(100,16)
# I = sp.eye(100,format='csr')
# # print(H)
# A_ = A + I
# print(A_)
# sum_A = A_.sum(axis=1).A1
# print(sum_A)

# D_root = sp.diags(1.0/np.sqrt(sum_A),format='csr')
# print(D_root.shape)
# A_hat = D_root @ A_ @ D_root
# print(A_hat)
# class GCN_layer:
#     def __init__(self,in_features,out_features):
#         self.W = np.random.randn(in_features,out_features) * 0.1
    
#     def forward_pass(self,A_hat,H):
#         out_mat = A_hat @ H @ self.W
#         res_mat = self.relu_func(out_mat)
#         return res_mat
#     def relu_func(self,x):
#         X = np.maximum(0,x)
#         return X


# model = GCN_layer(16,8)
# print(model.forward_pass(A_hat,H))


import scipy.sparse as sp
import numpy as np

A = sp.csr_matrix()
       