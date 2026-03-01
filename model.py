import numpy as np

# np.random.seed(67)

# x = np.random.randn(3, 4)
# wx = np.random.rand(4, 3)
# print(x, wx, x@wx)

class RNN_Cell:
     def __init__(self, m, n): # m, n, p: arbitrary layer names
          self.wx = np.random.randn(n, n) # linear layer n x m
          self.wa = np.random.rand(n, n) # linear layer n x m
          self.wy = np.random.rand(n, m)
          self.ba = np.random.rand(m, 1) # bias layer m x 1
          self.by = np.random.rand(m, 1) # bias layer m x 1
     
     def softmax(self, x): ### Important: remember why softmax is on axis = 1
          max = np.max(x, axis=1, keepdims=True) 
          exp = np.exp(x - max)
          sum = np.sum(exp, axis=1, keepdims=True)
          y = exp/sum
          return y

     # x, a_prev: m x n 
     # outputs a_next: m x n, y: m x m 
     def forward(self, x, a_prev):
          self.x = x
          self.a_prev = a_prev
          self.a_next = np.tanh(x@self.wx + a_prev@self.wa + self.ba)
          y = self.softmax(self.a_next@self.wy + self.by)
          return y
     
     ### In Progress
     # d_a_next: m, n
     def backwards(self, d_a_next): 
          self.d_tanh = 1 - (np.tanh(self.a_next))**2
          d_wx = d_a_next @ (self.x.T @ self.d_tanh)
          d_wa = d_a_next @ (self.a_prev.T @ self.d_tanh)
          d_ba = np.sum(self.d_tanh, axis=0) ### how to implement backprop for biases
          d_x = d_a_next @ (self.wx.T @ self.d_tanh)
          d_a_prev = d_a_next @ (self.wa.T @ self.d_tanh)
          
          return d_a_prev 
          
rnn = RNN_Cell(2, 3)

x = np.random.randn(2, 3)
a_prev = np.random.randn(2, 3)
d_a_next = np.random.rand(2, 3)

y = rnn.forward(x, a_prev)
out = rnn.backwards(d_a_next)
print(y, rnn.a_next, out, 2 ** 2)

