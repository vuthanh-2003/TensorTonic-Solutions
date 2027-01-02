import numpy as np

def activation_functions(x: float, activation: str) -> list:
    """
    Returns the activation value and analytical derivative.
    """
    def sigmoid(z):
        return 1/(1+np.exp(-z))
    def tanh(z):
        return (np.exp(z) - np.exp(-z))/(np.exp(z) + np.exp(-z))

    if activation == 'relu':
        f = max(0,x)
        df = 1 if x > 0 else 0
    elif activation == 'leaky_relu':
        f =  x if x >= 0 else 0.01*x
        df = 1 if x >0 else 0.01
    elif activation == 'sigmoid':
        f =  sigmoid(x)
        df = f*(1-f)
    elif activation == 'tanh':
        f =  tanh(x)
        df = 1-f**2
    elif activation == 'gelu':
        u = np.sqrt(2/np.pi)*(x+0.044715*x**3)
        t = tanh(u)
        f = 0.5*x*(1+tanh(u))
        df = 0.5*(1+t) + 0.5*x*(1-t**2)*np.sqrt(2/np.pi)*(1+3*0.044715*x**2)
    else:
        f =  x*sigmoid(x)
        df = sigmoid(x) + x*sigmoid(x)*(1-sigmoid(x))
    return [f,df]
    
