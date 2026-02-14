from layers import *

class Encoder_shareWNet(nn.Module):
    def __init__(self, layers, dims):
        super(Encoder_shareWNet, self).__init__()
        self.layers1 = nn.Linear(dims[0], dims[1])

    def forward(self, x1, x2):
        out1 = self.layers1(x1)
        out2 = self.layers1(x2)

        W = self.layers1.weight

        out1 = F.normalize(out1, dim=1, p=2)
        out2 = F.normalize(out2, dim=1, p=2)

        return out1, out2, W
