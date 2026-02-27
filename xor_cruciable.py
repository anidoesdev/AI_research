import numpy as np

W1 = np.random.randn(4,2)
W2 = np.random.randn(1,4)
B1 = np.zeros((4,1))
B2 = np.zeros((1,1))
X = np.array([[0, 0, 1, 1],[0, 1, 0, 1]])
Y = np.array([[0, 1, 1, 0]])


class mlp:
    def __init__(self,W1,W2,B1,B2,X,Y):
        self.W1,self.W2,self.B1,self.B2,self.X,self.Y = W1,W2,B1,B2,X,Y
        self.learning_rate = 1.0
        self.hidden_layer = np.zeros((4,1))
        self.relu_output = np.zeros((4,1))
        self.y_pred = np.zeros((1,1))
    
    def forward_pass(self):
        self.hidden_layer = np.dot(self.W1,self.X) + self.B1 
        self.relu_output = self.relu_max(self.hidden_layer)
        output_layer = np.dot(self.W2,self.relu_output) + self.B2
        self.y_pred = self.sigmoid_func(output_layer)
    
    def backward_pass(self):
        m = self.X.shape[1]
        output_err = self.y_pred - self.Y
        output_delta = 1/m*np.dot(output_err,self.relu_output.T)
        output_delta_B2 = 1/m*np.sum(output_err,axis=1,keepdims=True)
        
        hidden_error = np.dot(self.W2.T,output_err) * (self.hidden_layer > 0).astype(float) #preactivation layer
        hidden_delta = 1/m*np.dot(hidden_error,self.X.T)
        hidden_delta_B1 = 1/m*np.sum(hidden_error,axis=1,keepdims=True)
        
        self.W2 = self.W2 - self.learning_rate*output_delta
        self.B2 = self.B2 - self.learning_rate*output_delta_B2
        
        self.W1 = self.W1 - self.learning_rate*hidden_delta
        self.B1 = self.B1 - self.learning_rate*hidden_delta_B1

    
    def sigmoid_derivative(self,x):
        return x*(1-x)
    def relu_max(self,x):
        return np.maximum(0,x)
    def sigmoid_func(self,x):
        return 1/(1+np.exp(-x))
    def loss_function(self,y_true,y_out):
        epsilon = 1e-8
        loss = -(y_true*np.log(y_out+epsilon)+(1-y_true)*np.log(1-y_out+epsilon))
        return np.mean(loss)
    
    
model = mlp(W1,W2,B1,B2,X,Y)
for i in range(50000):
    model.forward_pass()
    
    loss = model.loss_function(model.Y,model.y_pred)
    
    model.backward_pass()
    
    if(i%1000==0):
        print(f"this is loss: {loss}")

print(model.y_pred)