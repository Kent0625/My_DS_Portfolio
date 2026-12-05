"""Inference graph for the saved Part 3 Keras SimpleCNN-MLP. No custom layer deserialization."""
import io
import json
import zipfile
import h5py
import torch
from torch import nn

class Fusion(nn.Module):
    def __init__(self, path):
        super().__init__()
        with zipfile.ZipFile(path) as archive:
            config = json.loads(archive.read("config.json"))["config"]["layers"]
            self.scale, self.offset = [config[-1]["config"][key] for key in ("scale", "offset")]
            with h5py.File(io.BytesIO(archive.read("model.weights.h5"))) as file:
                layers = file["layers"]
                enc = layers["time_distributed/layer/layers"]
                def weights(group, key, i):
                    suffix = f"_{i}" if i else ""
                    return [torch.from_numpy(v[()]) for v in group[key+suffix+"/vars"].values()]
                def bn(group, i, spatial=False):
                    gamma,beta,mu,var = weights(group,"batch_normalization",i)
                    mod = (nn.BatchNorm2d if spatial else nn.BatchNorm1d)(len(mu),eps=.001)
                    for dest, src in zip([mod.weight,mod.bias,mod.running_mean,mod.running_var],[gamma,beta,mu,var]):
                        dest.data.copy_(src)
                    return mod
                def dense(i):
                    vals = weights(layers,"dense",i)
                    a,b = vals[0].shape
                    mod = nn.Linear(a,b,bias=len(vals)>1)
                    mod.weight.data.copy_(vals[0].T)
                    if len(vals)>1: mod.bias.data.copy_(vals[1])
                    return mod
                blocks = []
                for i in range(4):
                    weight = weights(enc,"conv2d",i)[0].permute(3,2,0,1)
                    conv = nn.Conv2d(weight.shape[1],weight.shape[0],3,padding=1,bias=False)
                    conv.weight.data.copy_(weight)
                    blocks.extend([conv,bn(enc,i,True),nn.ReLU(),nn.MaxPool2d(2)])
                self.encoder = nn.Sequential(*blocks)
                self.image = nn.Sequential(dense(1),bn(layers,1),nn.ReLU())
                self.tab = nn.Sequential(dense(0),bn(layers,0),nn.ReLU(),dense(2),nn.ReLU())
                self.fuse = nn.Sequential(dense(3),bn(layers,2),nn.ReLU(),dense(4),bn(layers,3),nn.ReLU())
                self.output = dense(5)
        self.eval()

    def embedding(self, images, features):
        n,t,h,w = images.shape
        frames = images.reshape(-1,1,h,w).contiguous(memory_format=torch.channels_last)
        encoded = self.encoder(frames).mean((2,3)).reshape(n,t,-1).mean(1)
        return self.fuse(torch.cat([self.image(encoded),self.tab(features)],1))

    def forward(self, images, features):
        return self.output(self.embedding(images,features)).flatten()*self.scale+self.offset
